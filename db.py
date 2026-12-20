"""
Dual-mode Chat History & Per-User Daily Quota Layer (Firestore Native + MySQL Local Fallback).

- In Google Cloud Run (`DB_BACKEND=firestore` or `DB_BACKEND=auto` with `K_SERVICE`),
  uses Google Cloud Firestore via IAM Application Default Credentials ($0/mo free tier).
- Stores messages in `chat_sessions/{session_id}/messages/{message_id}` with automatic
  30-day `expires_at` TTL retention.
- Tracks per-email daily Velocity AI usage atomically in `usage_quotas/{YYYY-MM-DD}_{email_hash}`
  with a 7-day `expires_at` TTL so per-user cost caps persist across Cloud Run cold starts.
"""

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("f1.db")

_RAW_BACKEND = os.getenv("DB_BACKEND", "auto").strip().lower()
if _RAW_BACKEND == "auto":
    ACTIVE_BACKEND = "firestore" if os.getenv("K_SERVICE") else "mysql"
else:
    ACTIVE_BACKEND = _RAW_BACKEND

CHAT_RETENTION_DAYS = int(os.getenv("CHAT_RETENTION_DAYS", "30"))

MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "f1_chatbot")

_firestore_client = None
_firestore_lock = threading.Lock()

# Thread-safe local dev fallback quota & session history tracker
_local_quota_lock = threading.Lock()
_local_quota_counts: Dict[str, int] = {}
_local_sessions_mem: Dict[str, List[Dict[str, Any]]] = {}
_local_profiles_mem: Dict[str, Dict[str, Any]] = {}


def _get_firestore_client():
    global _firestore_client
    if _firestore_client is not None:
        return _firestore_client
    with _firestore_lock:
        if _firestore_client is None:
            from google.cloud import firestore

            project_id = os.getenv("GCP_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT") or None
            database_id = os.getenv("FIRESTORE_DATABASE", "(default)")
            _firestore_client = firestore.Client(project=project_id, database=database_id)
            logger.info("Initialized Cloud Firestore client (database=%s)", database_id)
    return _firestore_client


def _get_mysql_connection(db_name: str = MYSQL_DATABASE):
    import pymysql
    import pymysql.cursors

    return pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=db_name,
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=2,
        read_timeout=3,
        write_timeout=3,
    )


def _quota_doc_key(email: str) -> Tuple[str, str]:
    day_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    email_hash = hashlib.sha256(str(email or "anon").strip().lower().encode("utf-8")).hexdigest()[:24]
    return day_str, f"{day_str}_{email_hash}"


def get_daily_chat_usage(email: str) -> int:
    """Read how many Velocity AI queries `email` has consumed today (UTC)."""
    _, doc_id = _quota_doc_key(email)
    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            snap = client.collection("usage_quotas").document(doc_id).get()
            if snap.exists:
                return int((snap.to_dict() or {}).get("chat_count", 0))
            return 0
        except Exception as exc:
            logger.warning("Failed to read daily quota from Firestore: %s", exc)

    with _local_quota_lock:
        return int(_local_quota_counts.get(doc_id, 0))


def consume_daily_chat_quota(email: str, daily_limit: int) -> Tuple[bool, int]:
    """
    Atomically check and increment today's Velocity AI query count for `email`.
    Returns `(allowed, count_after)`.
    """
    if daily_limit <= 0:
        return False, 0

    day_str, doc_id = _quota_doc_key(email)

    if ACTIVE_BACKEND == "firestore":
        try:
            from google.cloud import firestore

            client = _get_firestore_client()
            doc_ref = client.collection("usage_quotas").document(doc_id)
            now_utc = datetime.now(timezone.utc)
            expires_utc = now_utc + timedelta(days=7)

            @firestore.transactional
            def _txn_consume(transaction):
                snap = doc_ref.get(transaction=transaction)
                current = int((snap.to_dict() or {}).get("chat_count", 0)) if snap.exists else 0
                if current >= daily_limit:
                    return False, current
                new_count = current + 1
                transaction.set(
                    doc_ref,
                    {
                        "day": day_str,
                        "chat_count": new_count,
                        "daily_limit": daily_limit,
                        "updated_at": now_utc,
                        "expires_at": expires_utc,
                    },
                    merge=True,
                )
                return True, new_count

            return _txn_consume(client.transaction())
        except Exception as exc:
            logger.warning("Firestore quota transaction warning (falling back to memory): %s", exc)

    with _local_quota_lock:
        if len(_local_quota_counts) > 2048:
            _local_quota_counts.clear()
        current = int(_local_quota_counts.get(doc_id, 0))
        if current >= daily_limit:
            return False, current
        new_count = current + 1
        _local_quota_counts[doc_id] = new_count
        return True, new_count


def _dt_to_epoch_ms(val: Any) -> int:
    if val is None:
        return int(datetime.now(timezone.utc).timestamp() * 1000)
    if hasattr(val, "timestamp"):
        return int(val.timestamp() * 1000)
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _format_turns_to_thread(session_id: str, turn_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = [
        {
            "id": f"welcome_{session_id[:8]}",
            "role": "assistant",
            "text": "Velocity Strategy & Telemetry Intelligence online. Select an executive briefing below or query tyre degradation, pit windows, sector deltas, or full-season championship analytics.",
        }
    ]
    first_q = ""
    first_ms = _dt_to_epoch_ms(turn_rows[0].get("created_at")) if turn_rows else _dt_to_epoch_ms(None)
    last_ms = first_ms

    for idx, r in enumerate(turn_rows):
        q_txt = str(r.get("question") or "").strip()
        a_txt = str(r.get("response") or "").strip()
        if not first_q and q_txt:
            first_q = q_txt
        ts_ms = _dt_to_epoch_ms(r.get("created_at"))
        last_ms = max(last_ms, ts_ms)

        visual_obj = None
        raw_vis = r.get("visual_data_json") or r.get("visual_data")
        if isinstance(raw_vis, dict):
            visual_obj = raw_vis
        elif isinstance(raw_vis, str) and raw_vis.strip():
            try:
                visual_obj = json.loads(raw_vis)
            except Exception:
                visual_obj = None

        actions_obj = []
        raw_act = r.get("actions_json") or r.get("actions")
        if isinstance(raw_act, list):
            actions_obj = raw_act
        elif isinstance(raw_act, str) and raw_act.strip():
            try:
                actions_obj = json.loads(raw_act)
            except Exception:
                actions_obj = []

        raw_cites = r.get("citations")
        if isinstance(raw_cites, str):
            try:
                cites = json.loads(raw_cites)
            except Exception:
                cites = [raw_cites] if raw_cites else []
        elif isinstance(raw_cites, list):
            cites = raw_cites
        else:
            cites = []

        msg_id = str(r.get("message_id") or f"{session_id}_{idx}")
        if q_txt:
            messages.append({"id": f"u_{msg_id}", "role": "user", "text": q_txt})
        if a_txt:
            messages.append(
                {
                    "id": msg_id,
                    "role": "assistant",
                    "text": a_txt,
                    "citations": cites,
                    "visual_data": visual_obj,
                    "actions": actions_obj,
                    "isStreaming": False,
                }
            )

    clean_title = first_q.replace("#", "").replace("*", "").replace("`", "").strip()
    if not clean_title:
        clean_title = "Velocity Session"
    elif len(clean_title) > 38:
        clean_title = clean_title[:38] + "…"

    return {
        "session_id": str(session_id),
        "title": clean_title,
        "created_at": first_ms,
        "updated_at": last_ms,
        "messages": messages,
    }


def save_message(
    subquery_id: str,
    session_id: str,
    message_id: str,
    user: str,
    question: str,
    agent_question: str,
    response: str,
    citations: Optional[List[str]] = None,
    agents_used: Optional[List[str]] = None,
    visual_data: Optional[Dict[str, Any]] = None,
    actions: Optional[List[Dict[str, Any]]] = None,
    needs_clarification: bool = False,
    user_email: str = "",
) -> None:
    """Persist a conversation turn to Firestore (cloud) or MySQL/memory (local)."""
    if ACTIVE_BACKEND == "none":
        return

    norm_email = str(user_email or "").strip().lower()[:120]
    now_utc = datetime.now(timezone.utc)

    # Keep lightweight bounded local memory mirror so local dev without MySQL still lists sessions
    with _local_quota_lock:
        if len(_local_sessions_mem) > 60 and session_id not in _local_sessions_mem:
            oldest_k = next(iter(_local_sessions_mem))
            _local_sessions_mem.pop(oldest_k, None)
        _local_sessions_mem.setdefault(str(session_id), []).append(
            {
                "message_id": str(message_id),
                "user": str(user or "Guest")[:40],
                "user_email": norm_email,
                "question": str(question)[:1000],
                "response": str(response)[:15000],
                "citations": citations or [],
                "visual_data": visual_data,
                "actions": actions or [],
                "created_at": now_utc,
            }
        )

    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            expires_utc = now_utc + timedelta(days=CHAT_RETENTION_DAYS)

            session_meta: Dict[str, Any] = {
                "user": str(user or "Guest")[:40],
                "updated_at": now_utc,
                "expires_at": expires_utc,
            }
            if norm_email:
                session_meta["user_email"] = norm_email

            session_ref = client.collection("chat_sessions").document(str(session_id))
            session_ref.set(session_meta, merge=True)

            msg_ref = session_ref.collection("messages").document(str(message_id))
            msg_ref.set(
                {
                    "subquery_id": str(subquery_id),
                    "session_id": str(session_id),
                    "message_id": str(message_id),
                    "user": str(user or "Guest")[:40],
                    "user_email": norm_email,
                    "question": str(question)[:1000],
                    "agent_question": str(agent_question)[:1000],
                    "response": str(response)[:15000],
                    "citations": citations or [],
                    "agents_used": agents_used or [],
                    "visual_data_json": json.dumps(visual_data) if visual_data else None,
                    "actions_json": json.dumps(actions) if actions else None,
                    "needs_clarification": bool(needs_clarification),
                    "created_at": now_utc,
                    "expires_at": expires_utc,
                }
            )
        except Exception as exc:
            logger.warning("Failed to save chat message to Firestore: %s", exc)
        return

    try:
        conn = _get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """INSERT INTO ai_assistant_messages
                   (subquery_id, session_id, message_id, user, question, agent_question, response, citations, agents_used, visual_data, needs_clarification)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    subquery_id,
                    session_id,
                    message_id,
                    user,
                    question,
                    agent_question,
                    response,
                    json.dumps(citations) if citations else None,
                    json.dumps(agents_used) if agents_used else None,
                    json.dumps(visual_data) if visual_data else None,
                    needs_clarification,
                ),
            )
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Failed to save chat message to MySQL: %s", exc)


def get_history(session_id: str, limit: int = 3) -> List[Dict[str, str]]:
    """Return the last N user-assistant message pairs for `session_id`."""
    if not session_id or ACTIVE_BACKEND == "none":
        return []

    safe_limit = max(1, min(10, int(limit)))

    if ACTIVE_BACKEND == "firestore":
        try:
            from google.cloud import firestore

            client = _get_firestore_client()
            docs = (
                client.collection("chat_sessions")
                .document(str(session_id))
                .collection("messages")
                .order_by("created_at", direction=firestore.Query.DESCENDING)
                .limit(safe_limit)
                .stream()
            )
            rows = [d.to_dict() for d in docs]
            rows.reverse()
            return [
                {
                    "user": str(r.get("question", "")),
                    "assistant": str(r.get("response", "")),
                }
                for r in rows
            ]
        except Exception as exc:
            logger.warning("Failed to fetch chat history from Firestore: %s", exc)
            return []

    try:
        conn = _get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """SELECT question, response FROM ai_assistant_messages
                   WHERE session_id = %s
                   ORDER BY created_at DESC
                   LIMIT %s""",
                (session_id, safe_limit),
            )
            rows = list(cursor.fetchall())
        conn.close()
        rows.reverse()
        return [{"user": row["question"], "assistant": row["response"]} for row in rows]
    except Exception as exc:
        logger.warning("Failed to fetch chat history from MySQL: %s", exc)
        with _local_quota_lock:
            mem_rows = _local_sessions_mem.get(str(session_id), [])[-safe_limit:]
            return [
                {"user": str(r.get("question", "")), "assistant": str(r.get("response", ""))}
                for r in mem_rows
            ]


def list_user_sessions(
    user_email: str = "",
    user_name: str = "",
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """
    List persisted Velocity chat sessions belonging to the authenticated user,
    including legacy Firestore sessions recorded prior to `user_email` tagging.
    """
    if ACTIVE_BACKEND == "none":
        return []

    norm_email = str(user_email or "").strip().lower()
    norm_name = str(user_name or "").strip().lower()
    safe_limit = max(1, min(40, int(limit)))

    if ACTIVE_BACKEND == "firestore":
        try:
            from google.cloud import firestore

            client = _get_firestore_client()
            session_snaps = list(
                client.collection("chat_sessions")
                .order_by("updated_at", direction=firestore.Query.DESCENDING)
                .limit(safe_limit * 2)
                .stream()
            )

            threads: List[Dict[str, Any]] = []
            for s_snap in session_snaps:
                if len(threads) >= safe_limit:
                    break
                s_data = s_snap.to_dict() or {}
                s_email = str(s_data.get("user_email") or "").strip().lower()

                # Reject immediately if explicitly owned by a different email
                if s_email and norm_email and s_email != norm_email:
                    continue

                msg_docs = list(
                    s_snap.reference.collection("messages")
                    .order_by("created_at", direction=firestore.Query.ASCENDING)
                    .limit(100)
                    .stream()
                )
                if not msg_docs:
                    continue

                turn_rows = [m.to_dict() or {} for m in msg_docs]

                # Verify ownership on messages (supporting legacy rows saved under user display name)
                if not s_email and norm_email:
                    msg_emails = {
                        str(r.get("user_email") or "").strip().lower()
                        for r in turn_rows
                        if r.get("user_email")
                    }
                    if msg_emails:
                        if norm_email not in msg_emails:
                            continue
                    else:
                        msg_names = {
                            str(r.get("user") or "").strip().lower()
                            for r in turn_rows
                            if r.get("user")
                        }
                        email_prefix = norm_email.split("@")[0]
                        if (
                            norm_name not in msg_names
                            and email_prefix not in msg_names
                            and "guest" not in msg_names
                        ):
                            continue
                    # Backfill user_email onto parent session doc for fast O(1) future filtering
                    try:
                        s_snap.reference.set({"user_email": norm_email}, merge=True)
                    except Exception:
                        pass

                threads.append(_format_turns_to_thread(s_snap.id, turn_rows))

            threads.sort(key=lambda t: t.get("updated_at", 0), reverse=True)
            return threads
        except Exception as exc:
            logger.warning("Failed to list chat sessions from Firestore: %s", exc)
            return []

    # MySQL local backend
    try:
        conn = _get_mysql_connection()
        with conn.cursor() as cursor:
            if norm_name:
                cursor.execute(
                    """SELECT session_id, message_id, user, question, response, citations, visual_data, created_at
                       FROM ai_assistant_messages
                       WHERE LOWER(user) = %s
                       ORDER BY created_at ASC
                       LIMIT 400""",
                    (norm_name,),
                )
            else:
                cursor.execute(
                    """SELECT session_id, message_id, user, question, response, citations, visual_data, created_at
                       FROM ai_assistant_messages
                       ORDER BY created_at ASC
                       LIMIT 400"""
                )
            rows = list(cursor.fetchall())
        conn.close()

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            sid = str(r.get("session_id") or "")
            if sid:
                grouped.setdefault(sid, []).append(r)

        threads = [_format_turns_to_thread(sid, trs) for sid, trs in grouped.items() if trs]
        threads.sort(key=lambda t: t.get("updated_at", 0), reverse=True)
        return threads[:safe_limit]
    except Exception:
        with _local_quota_lock:
            threads = []
            for sid, trs in _local_sessions_mem.items():
                if not trs:
                    continue
                if norm_email and any(
                    r.get("user_email") and r.get("user_email") != norm_email for r in trs
                ):
                    continue
                threads.append(_format_turns_to_thread(sid, trs))
            threads.sort(key=lambda t: t.get("updated_at", 0), reverse=True)
            return threads[:safe_limit]


def delete_session(session_id: str, user_email: str = "") -> int:
    """Permanently purge all messages for `session_id` (enforcing user ownership when set)."""
    if not session_id or ACTIVE_BACKEND == "none":
        return 0

    norm_email = str(user_email or "").strip().lower()
    with _local_quota_lock:
        _local_sessions_mem.pop(str(session_id), None)

    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            session_ref = client.collection("chat_sessions").document(str(session_id))
            snap = session_ref.get()
            if snap.exists and norm_email:
                owner_email = str((snap.to_dict() or {}).get("user_email") or "").strip().lower()
                if owner_email and owner_email != norm_email:
                    logger.warning("Blocked cross-user delete attempt on session %s", session_id[:8])
                    return 0
            msgs = list(session_ref.collection("messages").limit(200).stream())
            deleted = 0
            if msgs:
                batch = client.batch()
                for doc in msgs:
                    batch.delete(doc.reference)
                    deleted += 1
                batch.commit()
            session_ref.delete()
            return deleted
        except Exception as exc:
            logger.warning("Failed to delete chat session from Firestore: %s", exc)
            return 0

    try:
        conn = _get_mysql_connection()
        with conn.cursor() as cursor:
            deleted = cursor.execute(
                "DELETE FROM ai_assistant_messages WHERE session_id = %s",
                (session_id,),
            )
        conn.commit()
        conn.close()
        return int(deleted or 0)
    except Exception as exc:
        logger.warning("Failed to delete chat session from MySQL: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Persistent User Profile Storage (`user_profiles/{email_hash}`)
# ---------------------------------------------------------------------------


def _profile_doc_id(email: str) -> str:
    norm = str(email or "anon").strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


def _default_username_from_email(email: str) -> str:
    prefix = str(email or "driver").split("@")[0]
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix).strip("._-")
    if len(cleaned) < 2:
        cleaned = "f1_driver"
    return cleaned[:32]


def _local_profiles_file_path() -> str:
    default_dir = (
        os.path.join(tempfile.gettempdir(), "f1_data") if os.getenv("K_SERVICE") else "data"
    )
    data_dir = os.getenv("DATA_DIR", default_dir)
    os.makedirs(data_dir, mode=0o700, exist_ok=True)
    return os.path.join(data_dir, "user_profiles.json")


def _read_local_profiles_disk() -> Dict[str, Dict[str, Any]]:
    fpath = _local_profiles_file_path()
    if not os.path.isfile(fpath):
        return {}
    try:
        with open(fpath, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
            return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_local_profiles_disk(all_profiles: Dict[str, Dict[str, Any]]) -> None:
    fpath = _local_profiles_file_path()
    try:
        with open(fpath, "w", encoding="utf-8") as fh:
            json.dump(all_profiles, fh, ensure_ascii=False)
    except Exception as exc:
        logger.warning("Could not write local profile cache: %s", exc)


def get_user_profile(
    email: str,
    fallback_name: str = "",
    fallback_picture: str = "",
) -> Dict[str, Any]:
    """
    Retrieve saved user profile from Cloud Firestore (or local disk/memory fallback).
    `email` is always enforced as the immutable primary identity.
    """
    norm_email = str(email or "local-dev@localhost").strip().lower()
    doc_id = _profile_doc_id(norm_email)

    default_avatar = (
        {"type": "google", "id": "google"}
        if fallback_picture
        else {"type": "initials", "id": "initials"}
    )
    base_profile: Dict[str, Any] = {
        "email": norm_email,
        "full_name": (fallback_name or norm_email.split("@")[0] or "F1 Driver").strip()[:60],
        "username": _default_username_from_email(norm_email),
        "date_of_birth": "",
        "country": "",
        "favorite_driver": "",
        "followed_drivers": [],
        "avatar": default_avatar,
    }

    stored: Optional[Dict[str, Any]] = None
    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            snap = client.collection("user_profiles").document(doc_id).get()
            if snap.exists:
                stored = snap.to_dict() or {}
        except Exception as exc:
            logger.warning("Failed to read user profile from Firestore: %s", exc)

    if stored is None:
        with _local_quota_lock:
            if not _local_profiles_mem:
                _local_profiles_mem.update(_read_local_profiles_disk())
            stored = _local_profiles_mem.get(doc_id)

    if stored:
        base_profile["full_name"] = str(stored.get("full_name") or base_profile["full_name"])[:60]
        base_profile["username"] = str(stored.get("username") or base_profile["username"])[:32]
        base_profile["date_of_birth"] = str(stored.get("date_of_birth") or "")[:10]
        base_profile["country"] = str(stored.get("country") or "")[:56]
        base_profile["favorite_driver"] = str(stored.get("favorite_driver") or "")[:4]
        raw_followed = stored.get("followed_drivers")
        base_profile["followed_drivers"] = (
            [str(c).upper() for c in raw_followed[:12] if c]
            if isinstance(raw_followed, list)
            else []
        )
        raw_avatar = stored.get("avatar")
        if isinstance(raw_avatar, dict) and raw_avatar.get("type"):
            base_profile["avatar"] = raw_avatar

    # Immutable email enforcement
    base_profile["email"] = norm_email
    return base_profile


def upsert_user_profile(
    email: str,
    profile_payload: Dict[str, Any],
    fallback_picture: str = "",
) -> Dict[str, Any]:
    """
    Persist user profile permanently in Cloud Firestore (no TTL expiration!) + local mirror.
    `email` is cryptographically pinned from the verified token and cannot be altered.
    """
    norm_email = str(email or "local-dev@localhost").strip().lower()
    doc_id = _profile_doc_id(norm_email)
    now_utc = datetime.now(timezone.utc)

    record: Dict[str, Any] = {
        "email": norm_email,
        "full_name": str(profile_payload.get("full_name") or "").strip()[:60],
        "username": str(profile_payload.get("username") or _default_username_from_email(norm_email)).strip()[:32],
        "date_of_birth": str(profile_payload.get("date_of_birth") or "").strip()[:10],
        "country": str(profile_payload.get("country") or "").strip()[:56],
        "favorite_driver": str(profile_payload.get("favorite_driver") or "").strip().upper()[:4],
        "followed_drivers": list(profile_payload.get("followed_drivers") or [])[:12],
        "avatar": profile_payload.get("avatar")
        or ({"type": "google", "id": "google"} if fallback_picture else {"type": "initials", "id": "initials"}),
        "updated_at_iso": now_utc.isoformat(),
    }

    with _local_quota_lock:
        if not _local_profiles_mem:
            _local_profiles_mem.update(_read_local_profiles_disk())
        _local_profiles_mem[doc_id] = record
        if ACTIVE_BACKEND != "firestore":
            _write_local_profiles_disk(_local_profiles_mem)

    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            fs_doc = dict(record)
            fs_doc["updated_at"] = now_utc
            client.collection("user_profiles").document(doc_id).set(fs_doc, merge=True)
        except Exception as exc:
            logger.warning("Failed to save user profile to Firestore: %s", exc)

    return {k: v for k, v in record.items() if k != "updated_at_iso"}
