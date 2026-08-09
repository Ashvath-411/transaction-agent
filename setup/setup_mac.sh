#!/usr/bin/env bash
#
# One-shot project setup for Transaction Agent on macOS/Linux.
#
# Automates PROJECT setup only -- it does not and cannot install PostgreSQL
# itself (that's an external system dependency, see README.md). What it does:
#   1. Creates/reuses a Python virtual environment (.venv)
#   2. Installs Python dependencies (requirements.txt, +requirements-gpu.txt
#      if .env asks for local CUDA Qwen inference -- unusual on a Mac, but
#      supported if you're running this on Linux with an NVIDIA GPU)
#   3. Creates .env from .env.example if missing (then stops so you can fill
#      it in -- never overwrites an existing .env)
#   4. Checks PostgreSQL (psql) is installed and reachable
#   5. Creates the project database if it doesn't exist
#   6. Applies db/schema.sql if the tables don't exist yet
#   7. Loads the repo's sample data via db/load_data.py if the tables are
#      still empty
#   8. Builds the RAG intent index via `python -m rag.build_index` if it
#      doesn't exist yet
#
# Safe to re-run: every step checks whether it already happened before doing
# it again. Stops immediately (non-zero exit) on any real failure -- it does
# not paper over a missing/unreachable PostgreSQL or a failed step.
#
# Usage (from the repo root):
#   bash setup/setup_mac.sh

set -euo pipefail

BLUE='\033[0;36m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; GRAY='\033[0;90m'; NC='\033[0m'

step() { printf "\n${BLUE}==> %s${NC}\n" "$1"; }
ok()   { printf "    ${GREEN}OK: %s${NC}\n" "$1"; }
skip() { printf "    ${GRAY}skip: %s${NC}\n" "$1"; }
fail() { printf "\n${RED}FAILED: %s${NC}\n" "$1"; exit 1; }
warn() { printf "${YELLOW}%s${NC}\n" "$1"; }

# Repo root = parent of this script's directory, regardless of where it's
# invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

# --- 1. Python ---------------------------------------------------------
step "Checking Python 3.11"
PYTHON_CMD=""
for candidate in python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
        ver="$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
        if [ "$ver" = "3.11" ]; then
            PYTHON_CMD="$candidate"
            break
        fi
    fi
done
if [ -z "$PYTHON_CMD" ]; then
    found="$(command -v python3 >/dev/null 2>&1 && python3 --version 2>&1 || echo "none found")"
    fail "Python 3.11 is required (this project's dependencies don't support 3.12+/3.14). Found: $found. Install it with 'brew install python@3.11' (macOS) or from https://www.python.org/downloads/, then re-run this script."
fi
ok "$PYTHON_CMD ($($PYTHON_CMD --version))"

# --- 2. Virtual environment ------------------------------------------------
step "Python virtual environment (.venv)"
VENV_PYTHON="$REPO_ROOT/.venv/bin/python"
if [ -x "$VENV_PYTHON" ]; then
    venv_ver="$("$VENV_PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
    if [ "$venv_ver" != "3.11" ]; then
        warn "    .venv exists but was created with Python $venv_ver, not 3.11."
        rm -rf "$REPO_ROOT/.venv"
        "$PYTHON_CMD" -m venv .venv || fail "python -m venv .venv failed"
        ok "recreated .venv with Python 3.11"
    else
        skip ".venv already exists (Python 3.11), reusing it"
    fi
else
    "$PYTHON_CMD" -m venv .venv || fail "python -m venv .venv failed"
    ok "created .venv"
fi

# --- 3. Dependencies ---------------------------------------------------
step "Installing Python dependencies (this can take a few minutes)"
"$VENV_PYTHON" -m pip install --upgrade pip --quiet
"$VENV_PYTHON" -m pip install -r requirements.txt || fail "pip install -r requirements.txt failed"
ok "requirements.txt installed"

# --- 4. .env -------------------------------------------------------------
step "Checking .env"
ENV_PATH="$REPO_ROOT/.env"
ENV_EXAMPLE_PATH="$REPO_ROOT/.env.example"
if [ ! -f "$ENV_PATH" ]; then
    cp "$ENV_EXAMPLE_PATH" "$ENV_PATH"
    warn "    Created .env from .env.example."
    warn "    Open .env now and set at least DATABASE_URL and your chosen"
    warn "    MODEL_BACKEND's key (gemini/sarvam need one; qwen needs none)."
    fail "then re-run this script to continue setup."
fi
ok ".env exists"

# Parse DATABASE_URL directly out of .env (this script runs outside the
# venv's python-dotenv, so we read the file ourselves -- last non-comment
# DATABASE_URL= line wins, same as dotenv's own behavior).
DATABASE_URL="$(grep -E '^[[:space:]]*DATABASE_URL[[:space:]]*=' "$ENV_PATH" | tail -n1 | sed -E 's/^[[:space:]]*DATABASE_URL[[:space:]]*=[[:space:]]*//')"
if [ -z "$DATABASE_URL" ]; then
    fail "DATABASE_URL is not set in .env. Set it (see .env.example), then re-run."
fi

# Optional CUDA extra, only if .env actually asks for it (Linux + NVIDIA GPU;
# not applicable on Mac hardware, but the check is platform-agnostic).
QWEN_MODE="$(grep -E '^[[:space:]]*QWEN_MODE[[:space:]]*=' "$ENV_PATH" | tail -n1 | sed -E 's/^[[:space:]]*QWEN_MODE[[:space:]]*=[[:space:]]*//' | tr '[:upper:]' '[:lower:]')"
USE_CUDA="$(grep -E '^[[:space:]]*USE_CUDA[[:space:]]*=' "$ENV_PATH" | tail -n1 | sed -E 's/^[[:space:]]*USE_CUDA[[:space:]]*=[[:space:]]*//' | tr '[:upper:]' '[:lower:]')"

if [ "$QWEN_MODE" = "local" ] && [ "$USE_CUDA" = "true" ]; then
    step "USE_CUDA=true detected -- installing requirements-gpu.txt"
    "$VENV_PYTHON" -m pip install -r requirements-gpu.txt || fail "pip install -r requirements-gpu.txt failed (needs a CUDA-capable torch build -- see that file's comments; not applicable on Mac hardware)"
    ok "requirements-gpu.txt installed"
fi

# --- 5. PostgreSQL client tools -------------------------------------------
step "Checking PostgreSQL client tools (psql)"
if ! command -v psql >/dev/null 2>&1; then
    warn "    psql was not found on PATH. PostgreSQL itself is a separate system"
    warn "    dependency -- installing this project's Python packages does NOT install"
    warn "    it (psycopg2-binary in requirements.txt is only the Python driver)."
    warn ""
    warn "    Install PostgreSQL on macOS (Homebrew is the most straightforward route):"
    warn "      1. brew install postgresql@16"
    warn "      2. brew services start postgresql@16"
    warn "      3. Make sure Homebrew's bin directory is on PATH (brew usually sets"
    warn "         this up itself); open a NEW terminal and confirm: psql --version"
    warn "      4. By default this creates a database role matching your macOS"
    warn "         username with no password (local trust auth) -- DATABASE_URL can"
    warn "         then be: postgresql://<your-username>@localhost/hdfc_transaction_agent"
    warn ""
    warn "    No Homebrew? See https://www.postgresql.org/download/macosx/ or, on"
    warn "    Linux: sudo apt install postgresql (Debian/Ubuntu) or your distro's package."
    warn ""
    fail "psql not found"
fi
ok "psql found ($(psql --version))"

# --- 6. Database reachable / created ---------------------------------------
step "Checking PostgreSQL server is reachable"
# Derive the target db name and a maintenance-db URL (same connection,
# pointed at the always-present 'postgres' database) from DATABASE_URL, e.g.
# postgresql://user@localhost/hdfc_transaction_agent
DB_NAME="${DATABASE_URL##*/}"
MAINT_URL="${DATABASE_URL%/*}/postgres"
if [ "$DB_NAME" = "$DATABASE_URL" ]; then
    fail "DATABASE_URL doesn't look like a postgresql:// URL: $DATABASE_URL"
fi

if ! psql "$MAINT_URL" -tAc "SELECT 1" >/dev/null 2>&1; then
    warn "    psql could not connect using DATABASE_URL from .env:"
    warn "    $DATABASE_URL"
    warn "    This usually means either:"
    warn "      - the PostgreSQL server isn't running (macOS/Homebrew: brew services"
    warn "        start postgresql@16; Linux: sudo systemctl start postgresql), or"
    warn "      - the username/password/host/port in DATABASE_URL don't match your"
    warn "        PostgreSQL setup. The DATABASE_URL format is:"
    warn "          postgresql://<username>:<password>@<host>:<port>/<dbname>"
    fail "cannot reach PostgreSQL"
fi
ok "PostgreSQL server reachable"

step "Checking database '$DB_NAME'"
DB_EXISTS="$(psql "$MAINT_URL" -tAc "SELECT 1 FROM pg_database WHERE datname='$DB_NAME'" | tr -d '[:space:]')"
if [ "$DB_EXISTS" = "1" ]; then
    skip "database '$DB_NAME' already exists"
else
    psql "$MAINT_URL" -c "CREATE DATABASE \"$DB_NAME\"" || fail "CREATE DATABASE $DB_NAME failed"
    ok "created database '$DB_NAME'"
fi

# --- 7. Schema -----------------------------------------------------------
step "Checking schema"
TABLE_EXISTS="$(psql "$DATABASE_URL" -tAc "SELECT to_regclass('public.successful_transactions')" | tr -d '[:space:]')"
if [ "$TABLE_EXISTS" = "successful_transactions" ]; then
    skip "schema already applied (successful_transactions table exists)"
else
    psql "$DATABASE_URL" -f "$REPO_ROOT/db/schema.sql" || fail "applying db/schema.sql failed"
    ok "schema applied"
fi

# --- 8. Sample data ------------------------------------------------------
step "Checking sample data"
ROW_COUNT="$(psql "$DATABASE_URL" -tAc "SELECT COUNT(*) FROM successful_transactions" | tr -d '[:space:]')"
if [ "${ROW_COUNT:-0}" -gt 0 ] 2>/dev/null; then
    skip "sample data already loaded ($ROW_COUNT rows in successful_transactions) -- db/load_data.py appends rather than upserts, so it's deliberately NOT re-run here to avoid duplicate rows"
else
    "$VENV_PYTHON" db/load_data.py || fail "python db/load_data.py failed"
    ok "sample data loaded"
fi

# --- 9. RAG index ----------------------------------------------------------
step "Checking RAG index"
if [ -f "$REPO_ROOT/rag/indexes/bm25.pkl" ] && [ -d "$REPO_ROOT/rag/indexes/chroma" ]; then
    skip "rag/indexes already built"
else
    "$VENV_PYTHON" -m rag.build_index || fail "python -m rag.build_index failed"
    ok "RAG index built"
fi

# --- Done ------------------------------------------------------------------
printf "\n${GREEN}Transaction Agent setup complete.${NC}\n"

cat <<'EOF'

Next time, you don't need to run this script again -- just:
  source .venv/bin/activate
  python main.py                                # CLI
  uvicorn api:app --reload --port 8000           # API + web frontend
  streamlit run trace_app.py                     # trace / debug UI
  python -m pytest tests/ -q                     # tests
EOF

while true; do
    cat <<'EOF'

Run something now?
  1) Interactive CLI
  2) API + web frontend (http://localhost:8000)
  3) Trace / debug UI (Streamlit)
  4) Tests
  5) Exit
EOF
    read -rp "> " choice
    case "$choice" in
        1) "$VENV_PYTHON" main.py ;;
        2) "$VENV_PYTHON" -m uvicorn api:app --reload --port 8000 ;;
        3) "$VENV_PYTHON" -m streamlit run trace_app.py ;;
        4) "$VENV_PYTHON" -m pytest tests/ -q ;;
        5) break ;;
        *) echo "Enter a number 1-5." ;;
    esac
done