# PR Sentinel

Autonomous GitHub Pull Request reviewer and test-fixing agent.

PR Sentinel listens to GitHub pull request webhooks, boots an isolated Docker sandbox per PR, runs the repository's native test suite, diagnoses and fixes failing tests with an LLM agent, and pushes verified fixes back to the PR branch with a summary comment—without ever pushing broken code.

---

## What Problem It Solves

- **Slow PR feedback loops:** Developers push changes, wait for CI, inspect tracebacks, and push small test/lint fixes manually.
- **Unsafe naive automation:** Running untrusted PR code directly on a host or giving an LLM raw git credentials risks secret leaks, host compromise, or broken commits pushed onto active branches.
- **No visibility or state:** Ad-hoc scripts lack execution traces, guardrail enforcement, and state persistence across agent steps.

PR Sentinel solves this by separating **trusted host orchestration** (webhook verification, git clone/commit/push, PR commenting, secrets) from an **untrusted sandboxed agent** (code inspection, test execution, source edits) inside a hardened Linux container.

---

## How It Works

```mermaid
flowchart LR
    GH["GitHub PR Webhook<br/>(opened / synchronize / reopened)"] --> WH["FastAPI /webhook/github<br/>HMAC, allowlist & loop guard"]
    WH --> BG["Background Worker<br/>Per-PR lock + max 2 sandboxes"]
    BG --> SB["DockerSandbox<br/>cap_drop=ALL, 2GB RAM, 1 CPU"]
    BG --> AG["Deep Agent (Gemini + Groq fallback)<br/>Guardrails + PostgresSaver + Langfuse"]
    AG <--> SB
    AG --> DEC{"FINAL_STATUS: PASSED<br/>& tracked edits?"}
    DEC -- Yes --> PUSH["Commit (hooks disabled),<br/>record SHA & push to PR branch"]
    DEC -- No --> NOPUSH["Leave PR branch untouched"]
    PUSH --> CMT["Post Markdown summary<br/>comment on GitHub PR"]
    NOPUSH --> CMT
```

### End-to-End Request Lifecycle

1. **Webhook Intake & Validation (`src/main.py`)**
   - `POST /webhook/github` verifies the `X-Hub-Signature-256` HMAC-SHA256 signature against `GITHUB_WEBHOOK_SECRET`.
   - Filters for `pull_request` events with actions `opened`, `synchronize`, or `reopened`.
   - Rejects unauthorized repository owners via `ALLOWED_GITHUB_ACCOUNTS`, ignores `[bot]` senders, and ignores commits recently pushed by PR Sentinel itself (`is_recent_pushed_sha`) to prevent infinite webhook re-trigger loops.
   - Validates `repo_full_name`, HTTPS `github.com` `clone_url`, `branch`, and `base_branch` before queueing work.
   - Deduplicates active runs per `(repo_full_name, pr_number)` and caps concurrent Docker containers (`BoundedSemaphore(2)`).

2. **Isolated Sandbox & Trusted Clone (`src/sandbox_server.py`, `src/agents/agent.py`)**
   - `DockerSandbox` boots `nikolaik/python-nodejs:python3.11-nodejs20` with `cap_drop=["ALL"]`, `no-new-privileges`, `mem_limit="2g"`, `nano_cpus=1_000_000_000`, and `pids_limit=256`.
   - Host code clones the PR branch using a transient HTTP `Authorization` header flag (`-c http.https://github.com/.extraheader=...`) so `GITHUB_TOKEN` never enters `.git/config` or LLM prompts.

3. **Guarded Fix Loop (`src/agents/agent.py`, `src/agents/prompts.py`, `src/guardrails/agent_guardrails.py`)**
   - `create_deep_agent` uses `ChatGoogleGenerativeAI` as the primary model with `ModelFallbackMiddleware` to `ChatGroq`.
   - `SentinelGuardrailMiddleware` enforces:
     - **Path policies:** writes restricted to `/workspace` (blocking `.git`), reads restricted to `/workspace` and `/tmp`, and sensitive files (`.env`, `*.pem`, `*.key`, `id_rsa`, etc.) blocked across file tools and `glob`.
     - **Shell command policies:** blocks `git commit`/`push`/`config`/`remote` mutations (including flagged forms like `git -c ... commit`), `.git/hooks` & `.git/config` tampering, `curl`/`wget`/`ssh`/raw sockets, env dumps (`printenv`, `/proc/*/environ`), and privilege escalation (`sudo`, `docker`, etc.).
     - **Budget & secret redaction:** `ModelCallLimitMiddleware(run_limit=25)`, `ToolCallLimitMiddleware(tool_name="execute", run_limit=20)`, and `redact_secrets` across tool errors, tool outputs (`30,000` char cap), and model responses.
   - The agent inspects the diff, installs dependencies, runs the native test suite, and iterates for up to 5 attempts before emitting `FINAL_STATUS: PASSED` or `FINAL_STATUS: FAILED`.

4. **Checkpointing & Observability (`src/agents/agent.py`)**
   - **PostgreSQL Checkpointing:** When `CHECKPOINTER_DB` starts with `postgresql://` or `postgres://`, `PostgresSaver.from_conn_string(...)` runs `.setup()` and persists LangGraph state per `thread_id` (`{repo_full_name}:pr-{pr_number}:{id}`). Falls back to `InMemorySaver` when empty or `:memory:`.
   - **Langfuse Tracing:** When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured, attaches `CallbackHandler` with `langfuse_session_id` (`{repo_full_name}#pr-{pr_number}`) and flushes traces in `finally`.

5. **Safe Commit, Push & PR Comment (`src/agents/agent.py`, `src/main.py`)**
   - Commits only when the agent's final status is `PASSED` and non-ignored files changed (excluding `.pytest_cache`, `__pycache__`, `node_modules`, `.venv`, `dist`, `build`, `.env*`, etc.).
   - Commits with `-c core.hooksPath=/dev/null`, records the resulting full SHA to suppress webhook loops, pushes to the PR branch, and posts a secret-redacted Markdown comment on the GitHub PR.

---

## Repository Structure

```text
pr-sentinel/
├── src/
│   ├── config.py                   # Pydantic Settings loaded from .env / environment
│   ├── logging.py                  # Stderr + optional rotating file logger with secret/ANSI redaction
│   ├── main.py                     # FastAPI app (/health, /webhook/github), dedup & GitHub commenter
│   ├── sandbox_server.py           # Hardened DockerSandbox backend for Deep Agents
│   ├── agents/
│   │   ├── agent.py                # Sandbox lifecycle, PostgresSaver, Langfuse, LLM fallback, git push
│   │   └── prompts.py              # System prompt contract and credential-free task prompt builder
│   ├── guardrails/
│   │   └── agent_guardrails.py     # Path/command validation, call limits, output secret redaction
│   └── evals/
│       ├── __main__.py             # CLI entrypoint (`python -m src.evals`)
│       └── evaluator.py            # Offline suite + optional Langfuse score publishing
├── tests/                          # Unit tests (pytest)
├── pyproject.toml                  # Dependencies & pytest configuration
└── .env.example                    # Environment variable template
```

---

## Configuration

Copy `.env.example` to `.env` (`.env` is gitignored) and configure the variables read by [`Settings`](src/config.py):

| Variable | Required | Description |
| :--- | :---: | :--- |
| `GOOGLE_API_KEY` | Yes | Google Gemini API key |
| `GOOGLE_MODEL` | Yes | Primary Gemini model name |
| `GROQ_API_KEY` | Yes | Groq API key (fallback LLM) |
| `GROQ_MODEL` | Yes | Fallback Groq model name |
| `GITHUB_TOKEN` | Yes | GitHub token with repo read/write & PR comment permissions |
| `GITHUB_WEBHOOK_SECRET` | Yes (server) | Secret used to verify `X-Hub-Signature-256` on webhooks |
| `ALLOWED_GITHUB_ACCOUNTS` | No | Comma-separated GitHub owner logins allowed to trigger runs (default: `abhay200416`) |
| `CHECKPOINTER_DB` | No | PostgreSQL connection URI (`postgresql://...`) or `:memory:` / empty for in-memory checkpoints |
| `LANGFUSE_PUBLIC_KEY` | No | Langfuse public key for trace and eval reporting |
| `LANGFUSE_SECRET_KEY` | No | Langfuse secret key |
| `LANGFUSE_BASE_URL` | No | Langfuse host URL (e.g., `https://cloud.langfuse.com`) |

---

## Setup & Running Locally

### Prerequisites
- Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/)
- Running Docker daemon (with access to `nikolaik/python-nodejs:python3.11-nodejs20`)
- PostgreSQL database (if using `PostgresSaver` via `CHECKPOINTER_DB`)

### Install Dependencies
```powershell
uv sync
```

### Start the Webhook Server
```powershell
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000
```

Verify the service is healthy:
```powershell
curl http://127.0.0.1:8000/health
# {"status":"ok","service":"pr-sentinel"}
```

### Connect a GitHub Repository Webhook
GitHub webhooks require a publicly reachable HTTPS endpoint. For local testing, expose port `8000` using a tunnel:
```powershell
ngrok http 8000
# or: cloudflared tunnel --url http://localhost:8000
```

Then in your GitHub repository **Settings → Webhooks → Add webhook**:
- **Payload URL:** `https://<your-public-domain>/webhook/github`
- **Content type:** `application/json`
- **Secret:** same value as `GITHUB_WEBHOOK_SECRET` in `.env`
- **Events:** select **Let me select individual events** → **Pull requests**

---

## Testing & Evaluations

Run the full unit test suite:
```powershell
uv run pytest -q
```

Run the offline evaluation suite (checks guardrails, prompt contracts, webhook filtering, sandbox hardening, and secret redaction):
```powershell
uv run python -m src.evals
```

Optional eval flags:
```powershell
uv run python -m src.evals --json
uv run python -m src.evals --category guardrails
uv run python -m src.evals --langfuse   # publishes scores to Langfuse
```

---

## Operational Notes & Current Limits

- **Single-process coordination:** Per-PR deduplication, the pushed-SHA loop guard, and the 2-container concurrency semaphore live in process memory (`src/main.py`, `src/agents/agent.py`). Run a single `uvicorn` worker unless backed by a shared queue/store.
- **Container networking:** Docker sandboxes retain outbound network access so `pip`/`npm` can install dependencies for the PR being tested.
- **Same-repo PR branches:** Automated fix commits push to `origin` on the PR's head branch; PRs opened from external forks cannot be pushed to via `origin`.

## License

MIT — see [LICENSE](LICENSE).
