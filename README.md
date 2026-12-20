# Mail Co-Agent Backend

FastAPI + LangGraph agent for Agentic Mail. It reads and searches Gmail, builds new, reply and forward drafts, and returns one-shot `ui_actions` that the Next.js UI replays: switch view, show search results, open an email, open the compose window. It never sends mail itself. Sending is approved and done in the UI. See the [root README](../README.md) for the whole flow.

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 8000
curl http://localhost:8000/health
```

## LLM chain

OpenRouter (`OPENROUTER_MODEL`, default `openrouter/free`), then Gemini (`GEMINI_MODEL`), then Groq (`GROQ_MODELS`). Only providers with a key in `.env` are used, and you need at least one. On any provider error the next one is tried. If all fail on rate limits, the agent backs off and retries, up to 3 rounds.

## Tools

`SearchEmails`, `SetView`, `OpenEmail`, `GetEmailDetails`, `ComposeEmail`, `ReplyToEmail`, `ForwardEmail`, `UpdateDraft`, `SendEmail` (approval request only). The table in the root README lists what each one does.

## Endpoints

- `GET /health`
- `POST /agent/chat` `{thread_id, message, access_token, ui_context, draft}`
- `POST /agent/approve` `{thread_id, decision: "sent"|"rejected", draft}`
- `GET /agent/state/{thread_id}`

## Deploy (e.g. Render)

- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
