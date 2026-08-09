<#
.SYNOPSIS
  One-shot project setup for Transaction Agent on Windows (PowerShell).

.DESCRIPTION
  Automates PROJECT setup only -- it does not and cannot install PostgreSQL
  itself (that's an external system dependency, see README.md). What it does:
    1. Creates/reuses a Python virtual environment (.venv)
    2. Installs Python dependencies (requirements.txt, +requirements-gpu.txt
       if .env asks for local CUDA Qwen inference)
    3. Creates .env from .env.example if missing (then stops so you can
       fill it in -- never overwrites an existing .env)
    4. Checks PostgreSQL (psql) is installed and reachable
    5. Creates the project database if it doesn't exist
    6. Applies db/schema.sql if the tables don't exist yet
    7. Loads the repo's sample data via db/load_data.py if the tables are
       still empty
    8. Builds the RAG intent index via `python -m rag.build_index` if it
       doesn't exist yet

  Safe to re-run: every step checks whether it already happened before
  doing it again. Stops immediately (non-zero exit) on any real failure --
  it does not paper over a missing/unreachable PostgreSQL or a failed step.

.USAGE
  From the repo root:
    .\setup\setup_windows.ps1
#>

$ErrorActionPreference = "Stop"

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "    OK: $msg" -ForegroundColor Green }
function Write-Skip($msg) { Write-Host "    skip: $msg" -ForegroundColor DarkGray }
function Write-Fail($msg) {
    Write-Host "`nFAILED: $msg" -ForegroundColor Red
    exit 1
}

# Repo root = parent of this script's directory, regardless of where it's
# invoked from.
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

# --- 1. Python -----------------------------------------------------------
Write-Step "Checking Python 3.11"
$PythonCmd = $null
foreach ($candidate in @("py -3.11", "python3.11", "python", "py")) {
    $parts = $candidate.Split(" ")
    $exe = $parts[0]
    $extraArgs = $parts[1..($parts.Length - 1)]
    if (Get-Command $exe -ErrorAction SilentlyContinue) {
        try {
            $verOut = & $exe @extraArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        } catch { $verOut = $null }
        if ($verOut -and $verOut.Trim() -eq "3.11") {
            $PythonCmd = $candidate
            break
        }
    }
}
if (-not $PythonCmd) {
    $found = "none found"
    if (Get-Command python -ErrorAction SilentlyContinue) { $found = (& python --version) }
    Write-Fail "Python 3.11 is required (this project's dependencies don't support 3.12+/3.14). Found: $found. Install it from https://www.python.org/downloads/ (check 'Add python.exe to PATH'), then re-run this script. If you already have it, try 'py -3.11 --version' to confirm the launcher sees it."
}
$PyParts = $PythonCmd.Split(" ")
$PyExe = $PyParts[0]
$PyArgs = $PyParts[1..($PyParts.Length - 1)]
Write-Ok "$PythonCmd ($(& $PyExe @PyArgs --version))"

# --- 2. Virtual environment ------------------------------------------------
Write-Step "Python virtual environment (.venv)"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $venvVer = & $VenvPython -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($venvVer.Trim() -ne "3.11") {
        Write-Host "    .venv exists but was created with Python $($venvVer.Trim()), not 3.11." -ForegroundColor Yellow
        Remove-Item -Recurse -Force (Join-Path $RepoRoot ".venv")
        & $PyExe @PyArgs -m venv .venv
        if ($LASTEXITCODE -ne 0) { Write-Fail "python -m venv .venv failed" }
        Write-Ok "recreated .venv with Python 3.11"
    } else {
        Write-Skip ".venv already exists (Python 3.11), reusing it"
    }
} else {
    & $PyExe @PyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Fail "python -m venv .venv failed" }
    Write-Ok "created .venv"
}

# --- 3. Dependencies ---------------------------------------------------
Write-Step "Installing Python dependencies (this can take a few minutes)"
& $VenvPython -m pip install --upgrade pip --quiet
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Fail "pip install -r requirements.txt failed" }
Write-Ok "requirements.txt installed"

# --- 4. .env ---------------------------------------------------------------
Write-Step "Checking .env"
$EnvPath = Join-Path $RepoRoot ".env"
$EnvExamplePath = Join-Path $RepoRoot ".env.example"
if (-not (Test-Path $EnvPath)) {
    Copy-Item $EnvExamplePath $EnvPath
    Write-Host "    Created .env from .env.example." -ForegroundColor Yellow
    Write-Host "    Open .env now and set at least DATABASE_URL and your chosen" -ForegroundColor Yellow
    Write-Host "    MODEL_BACKEND's key (gemini/sarvam need one; qwen needs none)." -ForegroundColor Yellow
    Write-Fail "then re-run this script to continue setup."
}
Write-Ok ".env exists"

# Parse DATABASE_URL directly out of .env (this script runs outside the venv's
# python-dotenv, so we read the file ourselves -- last non-comment
# DATABASE_URL= line wins, same as dotenv's own behavior).
$DatabaseUrl = $null
foreach ($line in Get-Content $EnvPath) {
    if ($line -match '^\s*DATABASE_URL\s*=\s*(.+)\s*$') {
        $DatabaseUrl = $Matches[1].Trim()
    }
}
if (-not $DatabaseUrl) {
    Write-Fail "DATABASE_URL is not set in .env. Set it (see .env.example), then re-run."
}

# Optional CUDA extra, only if .env actually asks for it.
$QwenMode = $null
$UseCuda = $null
foreach ($line in Get-Content $EnvPath) {
    if ($line -match '^\s*QWEN_MODE\s*=\s*(.+)\s*$') { $QwenMode = $Matches[1].Trim().ToLower() }
    if ($line -match '^\s*USE_CUDA\s*=\s*(.+)\s*$')  { $UseCuda  = $Matches[1].Trim().ToLower() }
}
if ($QwenMode -eq "local" -and $UseCuda -eq "true") {
    Write-Step "USE_CUDA=true detected -- installing requirements-gpu.txt"
    & $VenvPython -m pip install -r requirements-gpu.txt
    if ($LASTEXITCODE -ne 0) { Write-Fail "pip install -r requirements-gpu.txt failed (needs a CUDA-capable torch build -- see that file's comments)" }
    Write-Ok "requirements-gpu.txt installed"
}

# --- 5. PostgreSQL client tools -------------------------------------------
Write-Step "Checking PostgreSQL client tools"

$PsqlPath = $null

# First try PATH
$PsqlCommand = Get-Command psql -ErrorAction SilentlyContinue

if ($PsqlCommand) {
    $PsqlPath = $PsqlCommand.Source
}
else {
    # PostgreSQL Windows installer commonly places psql here.
    # Search installed versions so PATH configuration is not required.
    $PsqlCandidates = Get-ChildItem `
        "C:\Program Files\PostgreSQL\*\bin\psql.exe" `
        -ErrorAction SilentlyContinue |
        Sort-Object {
            try {
                [version]($_.Directory.Parent.Name)
            }
            catch {
                [version]"0.0"
            }
        } -Descending

    if ($PsqlCandidates.Count -gt 0) {
        $PsqlPath = $PsqlCandidates[0].FullName
    }
}

if (-not $PsqlPath) {
    Write-Host @"
    PostgreSQL was not found.

    Please install PostgreSQL for Windows from:
    https://www.postgresql.org/download/windows/

    You do NOT need to configure PATH manually.
"@ -ForegroundColor Yellow

    Write-Fail "PostgreSQL client tools (psql.exe) not found"
}

Write-Ok "psql found at $PsqlPath"
Write-Ok "$(& $PsqlPath --version)"

# --- 6. Database reachable / created ---------------------------------------
Write-Step "Checking PostgreSQL server is reachable"
# Derive the target db name and a maintenance-db URL (same connection,
# pointed at the always-present 'postgres' database) from DATABASE_URL, e.g.
# postgresql://user@localhost/hdfc_transaction_agent
$lastSlash = $DatabaseUrl.LastIndexOf("/")
if ($lastSlash -lt 0) { Write-Fail "DATABASE_URL doesn't look like a postgresql:// URL: $DatabaseUrl" }
$DbName = $DatabaseUrl.Substring($lastSlash + 1)
$MaintUrl = $DatabaseUrl.Substring(0, $lastSlash) + "/postgres"

$probe = & $PsqlPath $MaintUrl -tAc "SELECT 1" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "    psql could not connect using DATABASE_URL from .env:" -ForegroundColor Yellow
    Write-Host "    $DatabaseUrl" -ForegroundColor Yellow
    Write-Host "    $probe" -ForegroundColor Yellow
    Write-Host @"
    This usually means either:
      - the PostgreSQL server isn't running (check: Get-Service -Name postgresql*,
        start it with: Start-Service postgresql-x64-<version>), or
      - the username/password/host/port in DATABASE_URL don't match your
        PostgreSQL setup. The DATABASE_URL format is:
          postgresql://<username>:<password>@<host>:<port>/<dbname>
        <username>/<password> must be a real PostgreSQL role -- e.g. the
        'postgres' superuser and the password you set during install, or
        another role you created with: psql -U postgres -c "CREATE ROLE myuser WITH LOGIN PASSWORD 'mypass';"
"@ -ForegroundColor Yellow
    Write-Fail "cannot reach PostgreSQL"
}
Write-Ok "PostgreSQL server reachable"

Write-Step "Checking database '$DbName'"
$dbExists = & $PsqlPath $MaintUrl -tAc "SELECT 1 FROM pg_database WHERE datname='$DbName'"
if ($dbExists.Trim() -eq "1") {
    Write-Skip "database '$DbName' already exists"
} else {
    & $PsqlPath $MaintUrl -c "CREATE DATABASE `"$DbName`""
    if ($LASTEXITCODE -ne 0) { Write-Fail "CREATE DATABASE $DbName failed" }
    Write-Ok "created database '$DbName'"
}

# --- 7. Schema ---------------------------------------------------------
Write-Step "Checking schema"
$tableExists = & $PsqlPath $DatabaseUrl -tAc "SELECT to_regclass('public.successful_transactions')"
if ($tableExists.Trim() -match "successful_transactions") {
    Write-Skip "schema already applied (successful_transactions table exists)"
} else {
    & $PsqlPath $DatabaseUrl -f (Join-Path $RepoRoot "db\schema.sql")
    if ($LASTEXITCODE -ne 0) { Write-Fail "applying db\schema.sql failed" }
    Write-Ok "schema applied"
}

# --- 8. Sample data ------------------------------------------------------
Write-Step "Checking sample data"
$rowCount = & $PsqlPath $DatabaseUrl -tAc "SELECT COUNT(*) FROM successful_transactions"
if ([int]($rowCount.Trim()) -gt 0) {
    Write-Skip "sample data already loaded ($($rowCount.Trim()) rows in successful_transactions) -- db/load_data.py appends rather than upserts, so it's deliberately NOT re-run here to avoid duplicate rows"
} else {
    & $VenvPython db\load_data.py
    if ($LASTEXITCODE -ne 0) { Write-Fail "python db\load_data.py failed" }
    Write-Ok "sample data loaded"
}

# --- 9. RAG index --------------------------------------------------------
Write-Step "Checking RAG index"
$bm25Path = Join-Path $RepoRoot "rag\indexes\bm25.pkl"
$chromaPath = Join-Path $RepoRoot "rag\indexes\chroma"
if ((Test-Path $bm25Path) -and (Test-Path $chromaPath)) {
    Write-Skip "rag\indexes already built"
} else {
    & $VenvPython -m rag.build_index
    if ($LASTEXITCODE -ne 0) { Write-Fail "python -m rag.build_index failed" }
    Write-Ok "RAG index built"
}

# --- Done ------------------------------------------------------------------
Write-Host "`nTransaction Agent setup complete." -ForegroundColor Green
Write-Host @"

Next time, you don't need to run this script again -- just:
  .venv\Scripts\Activate.ps1
  python main.py                                # CLI
  uvicorn api:app --reload --port 8000           # API + web frontend
  streamlit run trace_app.py                     # trace / debug UI
  python -m pytest tests/ -q                     # tests
"@

while ($true) {
    Write-Host @"

Run something now?
  1) Interactive CLI
  2) API + web frontend (http://localhost:8000)
  3) Trace / debug UI (Streamlit)
  4) Tests
  5) Exit
"@
    $choice = Read-Host ">"
    switch ($choice) {
        "1" { & $VenvPython main.py }
        "2" { & $VenvPython -m uvicorn api:app --reload --port 8000 }
        "3" { & $VenvPython -m streamlit run trace_app.py }
        "4" { & $VenvPython -m pytest tests/ -q }
        "5" { break }
        default { Write-Host "Enter a number 1-5." }
    }
}