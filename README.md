# Mail Co-Agent Backend

FastAPI + LangGraph backend for a Gmail co-agent. It plans actions with Gemini (with a Groq fallback chain), calls Gmail APIs for retrieval / drafting / sending, and enforces a human approval gate before sending mail.

## Features

- Conversational email assistance via `POST /agent/chat`
- Gmail search, message detail, and send via the official REST API
- Draft state management (`to`, `subject`, `body`)
- Human-in-the-loop approval before send (`POST /agent/approve`)
- Threaded state with LangGraph `MemorySaver` (`thread_id`)
- Auto-reject of stale interrupts so a new chat turn always starts clean
- Context trimming to keep the LLM prompt under the Groq 12K TPM cap
- JSON 500 wrapper on `/agent/chat` so the Next.js client can parse errors

## Tools exposed to the LLM

| Tool | Purpose |
| --- | --- |
| `SetView` | Switch the visible mailbox pane (inbox / sent / read / unread / filter) |
| `SearchEmails` | Translate a natural-language request into a Gmail query |
| `GetEmailDetails` | Fetch the full body of one message |
| `UpdateDraft` | Prefill the compose popup |
| `OpenEmail` | Navigate the frontend to the email detail page |
| `SendEmail` | Triggers the approval interrupt before the actual send |

## System prompt rules (highlights)

- **Forward = `UpdateDraft` only.** Never combine `SendEmail` with a forward. The user must always review a forwarded email in the compose popup before it leaves the account.
- **"Go back" / "back" / "back to inbox"** always maps to `SetView("inbox")`, never to the previously selected view.
- Never combine `SetView` with `OpenEmail` in the same turn (causes a list/detail ping-pong).
- Never combine `UpdateDraft` with `OpenEmail` in the same turn (causes the compose popup to bounce).
- Always prefer a tool over a text-only answer.

## Provider fallback

`MailAgent` binds every tool schema to a chain of providers:

1. `gemini-2.5-flash` (primary)
2. Groq fallback(s) (`qwen/qwen3.6-27b`, then `openai/gpt-oss-120b`)

If a provider returns 429 or 413, the next provider in the chain is tried immediately. When all providers in the chain are exhausted, the agent sleeps with exponential backoff + uniform jitter and restarts from the primary.

## Context trimming

`trim_messages_for_llm()` keeps the most recent 6 messages verbatim and replaces older `ToolMessage` content with a one-line stub. This keeps multi-turn chats under the Groq 12K TPM limit while still preserving conversation shape for the LLM.

## Approval flow

The graph is compiled with `interrupt_before=["send_email_node"]`. When the LLM calls `SendEmail`:

1. `_review_node` captures the args into `pending_send` and flips `requires_review=True`.
2. The graph pauses before `_send_email_node`.
3. The frontend (`mail-layout-shell.tsx` / `email-detail-shell.tsx`) renders an inline approval card driven by `requires_review`.
4. On Approve, the frontend either resumes the graph (`Command(resume="approved")`) or, as a fallback, POSTs to `/api/mails/send` directly and clears the flags.
5. On Reject, the frontend clears the flags; the graph stays paused and is auto-rejected on the next turn.

## Validation

`OpenEmail` rejects message ids that don't match `^[A-Za-z0-9_-]{16,}$`. Hallucinated ids (subjects, integers, thread ids with `.` / `+`) get an error `ToolMessage` back instead of 400-ing at the Gmail API.

## Tech Stack

- Python 3.10+
- FastAPI + Uvicorn
- LangGraph + LangChain tool-calling
- `langchain-google-genai`, `langchain-groq`
- Gmail REST API (OAuth access token supplied per request)

## Local Setup

### 1. Enter the project

```bash
cd agent
```

### 2. Create virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
```

Required variables:

- `GOOGLE_API_KEY`: Gemini API key used by the primary model
- `GROQ_API_KEY` (optional): enables the Groq fallback chain
- `FRONTEND_URL`: Allowed CORS origin (e.g. `http://localhost:3000`)

### 5. Run the API

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

## Render Deployment

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

`PORT` is injected by Render at runtime.

## API Endpoints

- `GET /health` — liveness probe
- `POST /agent/chat` — run one agent turn (returns the snapshot + interrupted flag)
- `POST /agent/approve` — resume the graph with `"approved"`
- `GET /agent/state/{thread_id}` — read-only snapshot fetch

## Architecture Decisions and Trade-offs

1. **LangGraph state machine over ad-hoc orchestration**
   - Decision: model the agent as explicit nodes (`planner`, `action`, `review`, `send_email`).
   - Why: clearer control flow, resumable threads, built-in interrupt points.
   - Trade-off: higher complexity than a single request-response handler.

2. **Provider chain (Gemini primary + Groq fallback)**
   - Decision: walk a chain of LLMs and back off + retry on 429 / 413.
   - Why: tolerates rate limits without dropping turns.
   - Trade-off: 413 is "request too large" and may persist across the chain if the context is bloated; the `trim_messages_for_llm` helper mitigates that.

3. **Human approval before sending email**
   - Decision: compile graph with `interrupt_before=["send_email_node"]`.
   - Why: reduces accidental sends and gives operator control.
   - Trade-off: extra round-trip and slightly slower UX.

4. **In-memory checkpointing (`MemorySaver`)**
   - Decision: keep thread state in memory.
   - Why: fast to implement, good for local development.
   - Trade-off: state is not durable across restarts or multi-instance deployments.

5. **Frontend-supplied Gmail OAuth token**
   - Decision: backend accepts `access_token` per thread / request.
   - Why: keeps backend simpler and avoids implementing OAuth server flow here.
   - Trade-off: tighter contract with frontend token lifecycle and refresh behavior.

6. **Direct Gmail API calls via `requests`**
   - Decision: explicit REST calls for Gmail operations.
   - Why: transparent behavior and full control over payloads.
   - Trade-off: more manual request/response handling and error normalization.

## What I Would Improve with More Time

1. Replace `MemorySaver` with persistent storage (Redis or Postgres).
2. Harden auth and token handling (backend-managed OAuth + refresh).
3. Add validation and safety guardrails (recipient / domain allowlists, send-policy checks).
4. Improve observability (structured logs, request tracing, latency metrics).
5. Expand tests (tool wrappers, state transitions, endpoint integration).
6. Production reliability (retry / backoff around Gmail, clearer user-facing error mapping).
7. API ergonomics (OpenAPI examples for common flows and failure cases).
