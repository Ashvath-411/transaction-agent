# Transaction Agent

An agentic RAG system for credit card transactions: natural-language
queries, decline analysis, and dispute triage over HDFC Bank's card data.
No dashboards, no digging through statements — ask "why was my Amazon
payment declined" and get an answer grounded in the underlying transaction
data.

## Architecture (high level)

An agentic pipeline combines RAG-based intent classification with
deterministic parameter extraction and conversational reference resolution.
The resolved request is then passed to a model-driven tool-selection step,
which selects the appropriate transaction, decline, or dispute tool and its
arguments. The selected tool queries the underlying transaction data, and
responses are rendered deterministically wherever possible. For the full
internal design, see [architecture.md](architecture.md).

## Supported backends

The Transaction Agent can run on three different language-model backends,
selected with one setting:

```env
MODEL_BACKEND=sarvam|gemini|qwen
```

| Backend | What it is | What it needs |
|---|---|---|
| `gemini` (default) | Google Gemini, hosted API | `GEMINI_API_KEY` — create one at [Google AI Studio](https://aistudio.google.com/app/apikey) (has a free tier) |
| `sarvam` | Sarvam-105B, hosted API | `SARVAM_API_KEY` — create one at the [Sarvam AI Dashboard](https://dashboard.sarvam.ai/) (new accounts get ₹100 free credit) |
| `qwen` | A fine-tuned Qwen2.5-3B model, **included with this repo** | Nothing extra — see below |

`qwen` ships fully assembled: the fine-tuned adapter lives at
`data/models/checkpoint-1008/` in this repo (fetched automatically via
git-lfs when you clone). There is nothing to train, fine-tune, or download
separately. At runtime it can serve two ways:

```env
QWEN_MODE=local|remote
```

- `local` (default) — runs the model directly on your machine. Runs on CPU
  out of the box, but inference is noticeably slower than the hosted
  backends; set `USE_CUDA=true` for GPU inference if you have an NVIDIA GPU
  (not available on Mac).
- `remote` — calls a separately-hosted Qwen server over HTTP instead of
  running it locally. Purely a runtime choice, not a setup requirement.

## Quick Start

### 1. Clone

```bash
git clone https://github.com/Ashvath-411/transaction-agent.git
cd transaction-agent
```

### 2. Install Python 3.11

**This project requires Python 3.11 — not 3.12+ and not 3.14.** Some
dependencies (e.g. `litellm`) don't yet support newer Python releases, and
`pip install` will fail partway through if you use one.

**Windows:** install from https://www.python.org/downloads/ (check "Add
python.exe to PATH"), then confirm the launcher sees it:
```powershell
py -3.11 --version
```

**macOS:**
```bash
brew install python@3.11
python3.11 --version
```

### 3. Install PostgreSQL

PostgreSQL is a separate **system** dependency — it is not something `pip
install` provides. (`psycopg2-binary` in `requirements.txt` is only the
Python *driver* that talks to an already-running PostgreSQL server; it does
not install or run the server itself.)

**Windows:**
1. Download the installer from
   https://www.postgresql.org/download/windows/ (or, if you have winget:
   `winget install -e --id PostgreSQL.PostgreSQL`).
2. Run it — remember the password you set for the `postgres` superuser.
3. Check "Add PostgreSQL bin directory to PATH" in the installer, or add it
   yourself afterward (typically
   `C:\Program Files\PostgreSQL\<version>\bin`).
4. Open a **new** PowerShell window (PATH changes need a fresh shell) and
   confirm: `psql --version`.
5. The installer starts the PostgreSQL service automatically. To check:
   `Get-Service -Name postgresql*`.

**PATH note:** if `psql` isn't recognized, that doesn't mean PostgreSQL
isn't installed or running — it just means the `psql` command-line client
isn't on PATH. The server runs independently of that. You can still use it
by calling the full path instead:
```powershell
& "C:\Program Files\PostgreSQL\<version>\bin\psql.exe" --version
```

**macOS (Homebrew — the most straightforward route):**
```bash
brew install postgresql@16
brew services start postgresql@16
psql --version   # confirm it's on PATH
```
By default this creates a database role matching your macOS username with
no password (local trust auth), so `DATABASE_URL` can be as simple as
`postgresql://<your-username>@localhost/hdfc_transaction_agent`. No
Homebrew? See https://www.postgresql.org/download/macosx/.

PostgreSQL **16+ recommended** — no need to match a specific minor version
unless you hit a migration issue.

Either way, the PostgreSQL **username/password** you end up with are what
go into `DATABASE_URL` in the next step — `DATABASE_URL` is just
`postgresql://<username>:<password>@<host>:<port>/<dbname>`.

### 4. Create the Python environment and install dependencies

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python --version
pip install -r requirements.txt
```

**macOS / Linux (bash/zsh):**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
pip install -r requirements.txt
```
Confirm `python --version` prints `3.11.x` before continuing — installing
against the wrong Python is the most common setup failure.

### 5. Configure `.env`

```bash
cp .env.example .env
```

Open `.env` and set:
- `DATABASE_URL` — using the PostgreSQL role from step 3.
- `MODEL_BACKEND` — `sarvam`, `gemini`, or `qwen` (see the table above),
  plus that backend's API key. `qwen` needs no key at all.

### 6. Initialize Transaction Agent

This one-time step creates the database, applies the schema
(`db/schema.sql`), loads the repo's sample transaction data
(`db/load_data.py`, reading the CSVs in `data/`), and builds the RAG intent
index (`python -m rag.build_index`).

Use the setup script for your platform — it does all of the above, checks
PostgreSQL is actually reachable first, and is safe to re-run (it skips
steps that are already done rather than redoing them):

**Windows (PowerShell):**
```powershell
.\setup\setup_windows.ps1
```

**macOS / Linux:**
```bash
bash setup/setup_mac.sh
```

If you'd rather run each piece yourself instead of the script, it's just:
```bash
createdb hdfc_transaction_agent            # or your DATABASE_URL's db name
psql -d hdfc_transaction_agent -f db/schema.sql
python db/load_data.py                     # loads the sample data in data/
python -m rag.build_index                  # builds the RAG intent index
```
Note `db/load_data.py` appends rows rather than upserting — don't run it
twice against the same database, or the sample data will be duplicated (the
setup scripts guard against this automatically).

The setup script also ends with a small interactive menu — pick a number to
launch the CLI, API, trace UI, or tests right away without typing the
command yourself.

### 7. Run

**CLI:**
```bash
python main.py
```

**API + web frontend:**
```bash
uvicorn api:app --reload --port 8000
```
Then open `http://localhost:8000`.

### 8. Trace / debug UI

A Streamlit app that runs one query through the real pipeline and shows
every stage — cache hits, intent scoring, parameter extraction, the exact
tool-selection prompt and token counts, response formatting, per-stage
latency — for whichever backend is set in `.env`:

```bash
streamlit run trace_app.py
```

### 9. Test

```bash
python -m pytest tests/ -q
```

### Everyday use

After the first setup you don't need to repeat any of the above — the
setup script is one-time. Each time you come back:

**Windows:**
```powershell
.venv\Scripts\Activate.ps1
python main.py
```

**macOS / Linux:**
```bash
source .venv/bin/activate
python main.py
```

### Troubleshooting

**`pip install` fails on `litellm` or similar** — you're probably on
Python 3.12+ or 3.14. Check with `python --version`; it must say `3.11.x`.
Recreate the venv with `python3.11 -m venv .venv` (macOS/Linux) or
`py -3.11 -m venv .venv` (Windows).

**`psql` not recognized (Windows)** — doesn't mean PostgreSQL isn't
installed. Use the full path:
`& "C:\Program Files\PostgreSQL\<version>\bin\psql.exe" --version`, or add
that folder to PATH and open a new shell.

**`python` / `python3.11` not found** — install Python 3.11 (see step 2
above), then confirm with `py -3.11 --version` (Windows) or
`python3.11 --version` (macOS/Linux) before retrying.

---

**Setup script vs. manual setup vs. runtime, in short:** the setup script
(step 6) is a one-time project *initialization* — database, schema, sample
data, RAG index. It's separate from installing PostgreSQL itself (step 3,
a system dependency you install once, outside this repo) and separate from
actually *running* the agent (steps 7–9, which you'll do repeatedly during
normal use and which assume step 6 has already succeeded).

## Environment configuration

`.env` (copied from `.env.example`) controls everything:

- `DATABASE_URL` — your PostgreSQL connection string (required).
- `REDIS_URL` — optional; the app runs fine without Redis, just without
  caching.
- `MODEL_BACKEND` — `sarvam`, `gemini`, or `qwen` (see the table above).
- `GEMINI_API_KEY` — required only if `MODEL_BACKEND=gemini`.
- `SARVAM_API_KEY` — required only if `MODEL_BACKEND=sarvam`.
- `QWEN_MODE` / `USE_CUDA` — only relevant if `MODEL_BACKEND=qwen`:
  - `QWEN_MODE=local` (default) — runs the shipped adapter in-process.
    `USE_CUDA=false` (default) uses the CPU, no extra install needed.
    `USE_CUDA=true` uses an NVIDIA GPU and needs `requirements-gpu.txt`
    (the setup scripts install it automatically when this is set).
  - `QWEN_MODE=remote` — calls a separately-hosted Qwen server instead;
    needs `QWEN_REMOTE_URL` / `QWEN_REMOTE_API_KEY`.

## GPU notes (Qwen only)

These only matter if `MODEL_BACKEND=qwen`. `gemini` and `sarvam` never need
a GPU.

| Setting | Needs a GPU? |
|---|---|
| `QWEN_MODE=local`, `USE_CUDA=false` (default) | No — runs on CPU, works on any machine including Mac, just slower |
| `QWEN_MODE=local`, `USE_CUDA=true` | Yes — an NVIDIA GPU (not available on Mac); needs `requirements-gpu.txt` |
| `QWEN_MODE=remote` | No — inference happens on whatever server `QWEN_REMOTE_URL` points to |

## More detail

- [architecture.md](architecture.md) — system design and internals
- [DECISIONS.md](DECISIONS.md) — build history and rationale
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md) — open gaps
