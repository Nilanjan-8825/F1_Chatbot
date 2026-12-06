<#
.SYNOPSIS
    One-time Hardened Google Cloud Bootstrap for F1 Data Hub
    (Project: gen-lang-client-0191681049 | Cloud Run + Firestore + Firebase + Keyless GitHub OIDC).

.DESCRIPTION
    - Auto-detects freshly installed Google Cloud SDK on Windows (even before PATH refresh)
    - Prompts for browser sign-in (`gcloud auth login`) if not yet authenticated
    - Enables required Cloud Run, Firestore, Secret Manager, Artifact Registry, IAM & Firebase APIs
    - Creates Firestore Native DB ($0 Free Tier) + 30-day automatic TTL retention policy
    - Creates Artifact Registry 'f1-repo' + 3-image cleanup policy (<0.5 GB Free Tier)
    - Creates least-privilege Runtime & GitHub OIDC Deployer service accounts
    - Stores GEMINI_API_KEY in Secret Manager with zero trailing CRLF/BOM
    - Configures Keyless GitHub Actions OIDC locked to your `main` branch

.EXAMPLE
    .\scripts\setup_gcp_security.ps1
#>

param(
    [string]$ProjectId = "gen-lang-client-0191681049",
    [string]$GitHubOwner = "Nilanjan-8825",
    [string]$BackendRepo = "F1_Chatbot",
    [string]$FrontendRepo = "F1_Project_UI",
    [string]$Region = "asia-south1"
)

# Keep Continue for native stderr streams in Windows PowerShell 5.1 (gcloud writes progress to stderr)
$ErrorActionPreference = "Continue"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

# 0. Locate gcloud CLI even if terminal PATH has not been refreshed after winget install
if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    $candidateBins = @(
        "$env:LOCALAPPDATA\Google\Cloud SDK\google-cloud-sdk\bin",
        "C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin",
        "C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin"
    )
    foreach ($binDir in $candidateBins) {
        if (Test-Path (Join-Path $binDir "gcloud.cmd")) {
            $env:PATH = "$binDir;$env:PATH"
            Write-Host "Found Google Cloud SDK at: $binDir" -ForegroundColor DarkGray
            break
        }
    }
}

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    Write-Error "gcloud CLI not found. Please open a new PowerShell window or install Google.CloudSDK."
    exit 1
}

function Invoke-GcloudChecked {
    param([string]$StepLabel, [scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Error "$StepLabel failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
}

function Test-GcloudResource {
    param([string]$CmdArgs)
    cmd /c "gcloud $CmdArgs >nul 2>nul"
    return ($LASTEXITCODE -eq 0)
}

Write-Host "==> [0/8] Checking Google Cloud CLI authentication..." -ForegroundColor Cyan
$activeAccount = (gcloud auth list --filter="status:ACTIVE" --format="value(account)" --quiet 2>$null | Out-String).Trim()
if ([string]::IsNullOrWhiteSpace($activeAccount)) {
    Write-Host "    No active gcloud session found. Opening Google sign-in in your browser..." -ForegroundColor Yellow
    Invoke-GcloudChecked "Google Cloud Login" { gcloud auth login }
    $activeAccount = (gcloud auth list --filter="status:ACTIVE" --format="value(account)" --quiet 2>$null | Out-String).Trim()
}
Write-Host "    Authenticated as: $activeAccount" -ForegroundColor Green

Write-Host "==> [1/8] Verifying GCP project: $ProjectId" -ForegroundColor Cyan
Invoke-GcloudChecked "Set active project" { gcloud config set core/project $ProjectId --quiet }
$ProjectNumber = (gcloud projects describe $ProjectId --format="value(projectNumber)" --quiet | Out-String).Trim()
if ([string]::IsNullOrWhiteSpace($ProjectNumber)) {
    Write-Error "Could not access project '$ProjectId'. Ensure '$activeAccount' has Owner/Editor access on this project."
    exit 1
}
Write-Host "    Project Number: $ProjectNumber" -ForegroundColor Green

Write-Host "==> [2/8] Enabling required Google Cloud & Firebase APIs..." -ForegroundColor Cyan
Invoke-GcloudChecked "Enable GCP APIs" {
    gcloud services enable `
        run.googleapis.com `
        artifactregistry.googleapis.com `
        secretmanager.googleapis.com `
        firestore.googleapis.com `
        iam.googleapis.com `
        iamcredentials.googleapis.com `
        sts.googleapis.com `
        firebase.googleapis.com `
        firebasehosting.googleapis.com `
        --project=$ProjectId `
        --quiet
}

Write-Host "==> [3/8] Configuring Firestore Native DB ($0 Free Tier) + 30-Day Auto-TTL Policy..." -ForegroundColor Cyan
$existingDbs = (gcloud firestore databases list --project=$ProjectId --format="value(name)" --quiet 2>$null | Out-String)
if ($existingDbs -notmatch "\(default\)") {
    # After a database is deleted, GCP reserves the '(default)' ID for a few minutes. Auto-retry.
    $dbCreated = $false
    for ($attempt = 1; $attempt -le 8; $attempt++) {
        $createOut = (gcloud firestore databases create `
            --location=$Region `
            --type=firestore-native `
            --project=$ProjectId `
            --quiet 2>&1 | Out-String)
        if ($LASTEXITCODE -eq 0) {
            $dbCreated = $true
            Write-Host "    Firestore (default) database created in $Region." -ForegroundColor Green
            break
        }
        if ($createOut -match "not available|retry in") {
            Write-Host "    Database ID still reserved after recent deletion (attempt $attempt/8). Waiting 60s..." -ForegroundColor Yellow
            Start-Sleep -Seconds 60
            continue
        }
        Write-Host $createOut
        break
    }
    if (-not $dbCreated) {
        Write-Error "Create Firestore Native database failed. Re-run this script in a few minutes."
        exit 1
    }
} else {
    Write-Host "    Firestore (default) database already exists."
}

# Enable automatic TTL deletion on `messages.expires_at` (30d) and `usage_quotas.expires_at` (7d)
gcloud firestore fields ttls update expires_at `
    --collection-group=messages `
    --enable-ttl `
    --async `
    --project=$ProjectId `
    --quiet

gcloud firestore fields ttls update expires_at `
    --collection-group=usage_quotas `
    --enable-ttl `
    --async `
    --project=$ProjectId `
    --quiet

Write-Host "==> [4/8] Configuring Artifact Registry 'f1-repo' + Free-Tier Cleanup Policy..." -ForegroundColor Cyan
if (-not (Test-GcloudResource "artifacts repositories describe f1-repo --location=$Region --project=$ProjectId --quiet")) {
    Invoke-GcloudChecked "Create Artifact Registry f1-repo" {
        gcloud artifacts repositories create f1-repo `
            --repository-format=docker `
            --location=$Region `
            --description="Hardened F1 Backend Containers" `
            --labels="app=f1-data-hub,env=prod" `
            --project=$ProjectId `
            --quiet
    }
} else {
    Write-Host "    Artifact Registry 'f1-repo' already exists."
}

$cleanupPolicyJson = @'
[
  {
    "name": "keep-latest-3",
    "action": {"type": "Keep"},
    "mostRecentVersions": {"keepCount": 3}
  },
  {
    "name": "delete-older-digests",
    "action": {"type": "Delete"},
    "condition": {"olderThan": "86400s"}
  }
]
'@
$tmpPolicyFile = Join-Path $env:TEMP "ar_cleanup_policy_$([guid]::NewGuid().ToString('N')).json"
[System.IO.File]::WriteAllText($tmpPolicyFile, $cleanupPolicyJson, $Utf8NoBom)
try {
    gcloud artifacts repositories set-cleanup-policies f1-repo `
        --location=$Region `
        --policy=$tmpPolicyFile `
        --no-dry-run `
        --project=$ProjectId `
        --quiet
} finally {
    Remove-Item $tmpPolicyFile -Force -ErrorAction SilentlyContinue
}

Write-Host "==> [5/8] Creating Least-Privilege Service Accounts (Runtime vs CI/CD Deployer)..." -ForegroundColor Cyan
$RuntimeSaName = "f1-backend-runtime-sa"
$RuntimeSaEmail = "$RuntimeSaName@$ProjectId.iam.gserviceaccount.com"
$DeployerSaName = "f1-github-deployer-sa"
$DeployerSaEmail = "$DeployerSaName@$ProjectId.iam.gserviceaccount.com"

if (-not (Test-GcloudResource "iam service-accounts describe $RuntimeSaEmail --project=$ProjectId --quiet")) {
    Invoke-GcloudChecked "Create Runtime Service Account" {
        gcloud iam service-accounts create $RuntimeSaName `
            --display-name="F1 Cloud Run Runtime Service Account (Least Privilege)" `
            --project=$ProjectId `
            --quiet
    }
}

if (-not (Test-GcloudResource "iam service-accounts describe $DeployerSaEmail --project=$ProjectId --quiet")) {
    Invoke-GcloudChecked "Create Deployer Service Account" {
        gcloud iam service-accounts create $DeployerSaName `
            --display-name="F1 GitHub Actions Keyless OIDC Deployer" `
            --project=$ProjectId `
            --quiet
    }
}

Invoke-GcloudChecked "Grant Firestore role to Runtime SA" {
    gcloud projects add-iam-policy-binding $ProjectId `
        --member="serviceAccount:$RuntimeSaEmail" `
        --role="roles/datastore.user" `
        --condition=None `
        --quiet | Out-Null
}

foreach ($role in @(
    "roles/artifactregistry.writer",
    "roles/run.admin",
    "roles/firebasehosting.admin",
    "roles/serviceusage.serviceUsageConsumer"
)) {
    Invoke-GcloudChecked "Grant $role to Deployer SA" {
        gcloud projects add-iam-policy-binding $ProjectId `
            --member="serviceAccount:$DeployerSaEmail" `
            --role=$role `
            --condition=None `
            --quiet | Out-Null
    }
}

Invoke-GcloudChecked "Allow Deployer SA to attach Runtime SA" {
    gcloud iam service-accounts add-iam-policy-binding $RuntimeSaEmail `
        --member="serviceAccount:$DeployerSaEmail" `
        --role="roles/iam.serviceAccountUser" `
        --project=$ProjectId `
        --quiet | Out-Null
}

Write-Host "==> [6/8] Storing GEMINI_API_KEY in Google Secret Manager (Masked & CRLF-Free)..." -ForegroundColor Cyan
if (-not (Test-GcloudResource "secrets describe GEMINI_API_KEY --project=$ProjectId --quiet")) {
    Invoke-GcloudChecked "Create GEMINI_API_KEY secret" {
        gcloud secrets create GEMINI_API_KEY `
            --replication-policy="automatic" `
            --labels="app=f1-data-hub,env=prod" `
            --project=$ProjectId `
            --quiet
    }
}

$secKey = Read-Host "Paste your production GEMINI_API_KEY (press Enter to skip if already added)" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secKey)
$tmpSecretFile = Join-Path $env:TEMP "f1_sec_$([guid]::NewGuid().ToString('N')).tmp"
try {
    $plainKey = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
    if (-not [string]::IsNullOrWhiteSpace($plainKey)) {
        # Write exact UTF-8 bytes without BOM or trailing CRLF so HTTP headers never fail
        $rawBytes = $Utf8NoBom.GetBytes($plainKey.Trim())
        [System.IO.File]::WriteAllBytes($tmpSecretFile, $rawBytes)
        Invoke-GcloudChecked "Add GEMINI_API_KEY secret version" {
            gcloud secrets versions add GEMINI_API_KEY `
                --data-file=$tmpSecretFile `
                --project=$ProjectId `
                --quiet
        }
    }
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    $plainKey = $null
    if (Test-Path $tmpSecretFile) {
        [System.IO.File]::WriteAllBytes($tmpSecretFile, [byte[]]::new(64))
        Remove-Item $tmpSecretFile -Force -ErrorAction SilentlyContinue
    }
}

Invoke-GcloudChecked "Grant Runtime SA access to GEMINI_API_KEY" {
    gcloud secrets add-iam-policy-binding GEMINI_API_KEY `
        --member="serviceAccount:$RuntimeSaEmail" `
        --role="roles/secretmanager.secretAccessor" `
        --project=$ProjectId `
        --quiet | Out-Null
}

Write-Host "==> [7/8] Configuring Keyless GitHub OIDC Workload Identity Federation..." -ForegroundColor Cyan
$PoolId = "github-pool"
$ProviderId = "github-provider"

if (-not (Test-GcloudResource "iam workload-identity-pools describe $PoolId --location=global --project=$ProjectId --quiet")) {
    Invoke-GcloudChecked "Create Workload Identity Pool" {
        gcloud iam workload-identity-pools create $PoolId `
            --location="global" `
            --display-name="GitHub Actions Pool" `
            --project=$ProjectId `
            --quiet
    }
}

$OidcCondition = "(assertion.repository == '$GitHubOwner/$BackendRepo' || assertion.repository == '$GitHubOwner/$FrontendRepo') && assertion.ref == 'refs/heads/main'"

if (-not (Test-GcloudResource "iam workload-identity-pools providers describe $ProviderId --workload-identity-pool=$PoolId --location=global --project=$ProjectId --quiet")) {
    Invoke-GcloudChecked "Create GitHub OIDC Provider" {
        gcloud iam workload-identity-pools providers create-oidc $ProviderId `
            --workload-identity-pool=$PoolId `
            --location="global" `
            --issuer-uri="https://token.actions.githubusercontent.com" `
            --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" `
            --attribute-condition=$OidcCondition `
            --project=$ProjectId `
            --quiet
    }
} else {
    Invoke-GcloudChecked "Update GitHub OIDC Provider condition" {
        gcloud iam workload-identity-pools providers update-oidc $ProviderId `
            --workload-identity-pool=$PoolId `
            --location="global" `
            --attribute-condition=$OidcCondition `
            --project=$ProjectId `
            --quiet
    }
}

foreach ($repo in @("$GitHubOwner/$BackendRepo", "$GitHubOwner/$FrontendRepo")) {
    Invoke-GcloudChecked "Bind OIDC Workload Identity for $repo" {
        gcloud iam service-accounts add-iam-policy-binding $DeployerSaEmail `
            --project=$ProjectId `
            --role="roles/iam.workloadIdentityUser" `
            --member="principalSet://iam.googleapis.com/projects/$ProjectNumber/locations/global/workloadIdentityPools/$PoolId/attribute.repository/$repo" `
            --quiet | Out-Null
    }
}

$WifProviderFull = "projects/$ProjectNumber/locations/global/workloadIdentityPools/$PoolId/providers/$ProviderId"
$DefaultHostingOrigins = "https://$ProjectId.web.app,https://$ProjectId.firebaseapp.com"

Write-Host ""
Write-Host "=========================================================================" -ForegroundColor Green
Write-Host "  [8/8] GCP BOOTSTRAP COMPLETE FOR $ProjectId!" -ForegroundColor Green
Write-Host "=========================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "1) Add these 6 Variables in GitHub Repo '$GitHubOwner/$BackendRepo'" -ForegroundColor Yellow
Write-Host "   (Settings -> Secrets and variables -> Actions -> Variables tab -> New repository variable):" -ForegroundColor Yellow
Write-Host "   GCP_PROJECT_ID          = $ProjectId"
Write-Host "   GCP_REGION              = $Region"
Write-Host "   WIF_PROVIDER            = $WifProviderFull"
Write-Host "   WIF_SERVICE_ACCOUNT     = $DeployerSaEmail"
Write-Host "   RUNTIME_SERVICE_ACCOUNT = $RuntimeSaEmail"
Write-Host "   ALLOWED_ORIGINS         = $DefaultHostingOrigins"
Write-Host ""
Write-Host "2) Push F1_project to 'main', copy the deployed Cloud Run URL from GitHub Actions," -ForegroundColor Yellow
Write-Host "   then add these 4 Variables in '$GitHubOwner/$FrontendRepo' (Actions -> Variables):" -ForegroundColor Yellow
Write-Host "   GCP_PROJECT_ID          = $ProjectId"
Write-Host "   WIF_PROVIDER            = $WifProviderFull"
Write-Host "   WIF_SERVICE_ACCOUNT     = $DeployerSaEmail"
Write-Host "   VITE_API_BASE_URL       = https://<YOUR-CLOUD-RUN-URL>/api"
Write-Host ""
