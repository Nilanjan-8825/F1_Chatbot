"""
Dual-mode Chat History Persistence Layer (Firestore Native + MySQL Local Fallback).

- In Google Cloud Run (`DB_BACKEND=firestore` or `DB_BACKEND=auto` with `K_SERVICE`),
  uses Google Cloud Firestore via IAM Application Default Credentials (zero DB passwords,
  $0/mo free tier, scales to zero).
- Stores messages in `chat_sessions/{session_id}/messages/{message_id}` with an automatic
  `expires_at` timestamp (default 30 days) for native Firestore TTL retention compliance
  and single-field indexing (zero manual composite indexes required).
- Locally (`DB_BACKEND=mysql` or `auto` outside Cloud Run), preserves parameterized MySQL
  storage for seamless local development.
"""

import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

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


def _get_firestore_client():
    global _firestore_client
    if _firestore_client is not None:
        return _firestore_client
    with _firestore_lock:
        if _firestore_client is None:
            from google.cloud import firestore  # Lazy import so local dev works without GCP SDK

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
    needs_clarification: bool = False,
) -> None:
    """Persist a conversation turn to Firestore (cloud) or MySQL (local)."""
    if ACTIVE_BACKEND == "none":
        return

    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            now_utc = datetime.now(timezone.utc)
            expires_utc = now_utc + timedelta(days=CHAT_RETENTION_DAYS)

            session_ref = client.collection("chat_sessions").document(str(session_id))
            session_ref.set(
                {
                    "updated_at": now_utc,
                    "expires_at": expires_utc,
                },
                merge=True,
            )

            msg_ref = session_ref.collection("messages").document(str(message_id))
            msg_ref.set(
                {
                    "subquery_id": str(subquery_id),
                    "session_id": str(session_id),
                    "message_id": str(message_id),
                    "user": str(user or "Guest")[:40],
                    "question": str(question)[:1000],
                    "agent_question": str(agent_question)[:1000],
                    "response": str(response)[:15000],
                    "citations": citations or [],
                    "agents_used": agents_used or [],
                    "visual_data_json": json.dumps(visual_data) if visual_data else None,
                    "needs_clarification": bool(needs_clarification),
                    "created_at": now_utc,
                    "expires_at": expires_utc,
                }
            )
        except Exception as exc:
            logger.warning("Failed to save chat message to Firestore: %s", exc)
        return

    # Local MySQL fallback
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
        return []


def delete_session(session_id: str) -> int:
    """Permanently purge all messages for `session_id` (GDPR / DPDP right-to-erasure)."""
    if not session_id or ACTIVE_BACKEND == "none":
        return 0

    if ACTIVE_BACKEND == "firestore":
        try:
            client = _get_firestore_client()
            session_ref = client.collection("chat_sessions").document(str(session_id))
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
