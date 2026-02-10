# Mail Co-Agent Backend

FastAPI + LangGraph backend that:

- Maintains shared state (`messages`, `active_draft`, `search_results`, `requires_review`).
- Uses Gemini Flash (`gemini-1.5-flash`) for planning and tool selection.
- Supports Gmail tools: search, detail retrieval, draft update, send.
- Enforces human-in-the-loop with `interrupt_before=["send_email_node"]`.

## Run

1. Create env:

```bash
cp .env.example .env
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start API:

```bash
uvicorn main:app --reload --port 8000
```

## API

- `POST /agent/chat`
- `POST /agent/approve`
- `GET /agent/state/{thread_id}`
- `GET /health`
