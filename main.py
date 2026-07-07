import base64
import json
import os
from email.message import EmailMessage
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict
from uuid import uuid4

import certifi
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import random
import time

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()


def _sanitize_ssl_env() -> None:
    # Strip invalid Windows SSL cert env paths that break google-genai init.
    path_vars = ["SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
                 "CURL_CA_BUNDLE", "SSL_CERT_DIR"]
    for var in path_vars:
        raw = os.getenv(var)
        if not raw:
            continue
        cleaned = raw.strip().strip('"').strip("'")
        path = Path(cleaned)
        if not path.exists():
            os.environ.pop(var, None)
        else:
            os.environ[var] = str(path)

    # Fall back to certifi's CA bundle so SSL context creation always works.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


_sanitize_ssl_env()


class DraftState(TypedDict):
    to: str
    subject: str
    body: str


# Functional TypedDict — class-body form can't use `from` (Python keyword).
SearchResult = TypedDict(
    "SearchResult",
    {
        "id": str,
        "threadId": str,
        "snippet": str,
        "subject": str,
        "from": str,
        "date": str,
        "isUnread": bool,
        "isInbox": bool,
        "isSent": bool,
        "internalDate": str,
    },
)


class MailAgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    access_token: str
    active_draft: DraftState
    search_results: list[SearchResult]
    requires_review: bool
    pending_send: dict[str, Any] | None
    # Frontend watches desired_view + open_message_id to navigate / switch view.
    desired_view: str  # "inbox" | "sent" | "read" | "unread" | "filter"
    open_message_id: str  # message id to navigate to


class SearchEmails(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Natural-language or Gmail search query. "
            "Examples: 'unread emails from boss last week' or "
            "'from:boss after:2025/01/01 label:INBOX is:unread'"
        ),
    )
    max_results: int = Field(default=10, ge=1, le=20)


class GetEmailDetails(BaseModel):
    message_id: str


class UpdateDraft(BaseModel):
    to: str | None = None
    subject: str | None = None
    body: str | None = None


class SendEmail(BaseModel):
    to: str
    subject: str
    body: str


class SetView(BaseModel):
    # Frontend switches the visible mailbox view (inbox/sent/read/unread/filter).
    view: str = Field(
        ...,
        description="One of: inbox, sent, read, unread, filter.",
    )


class OpenEmail(BaseModel):
    # Frontend navigates to the email detail page for this message_id.
    message_id: str


class ChatRequest(BaseModel):
    thread_id: str | None = None
    message: str
    access_token: str | None = None


class ApproveRequest(BaseModel):
    thread_id: str
    access_token: str | None = None


def empty_draft() -> DraftState:
    return {"to": "", "subject": "", "body": ""}


def gmail_get(
    access_token: str,
    path: str,
    params: dict[str, Any] | None = None,
    method: Literal["GET", "POST"] = "GET",
    body: dict[str, Any] | None = None,
):
    # Authenticated Gmail REST call; raises on 4xx/5xx with the body inline.
    import requests

    url = f"https://gmail.googleapis.com/gmail/v1/{path.lstrip('/')}"
    response = requests.request(
        method,
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        params=params,
        json=body,
        timeout=30,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"Gmail API error {response.status_code}: {response.text}")
    return response.json()


def search_emails_impl(access_token: str, query: str, max_results: int = 10) -> list[SearchResult]:
    # Run a Gmail search, then enrich each hit with metadata for the list pane.
    data = gmail_get(
        access_token,
        "users/me/messages",
        params={"q": query, "maxResults": str(max_results)},
    )
    message_refs = data.get("messages", []) or []
    results: list[SearchResult] = []
    for item in message_refs:
        message_id = item.get("id")
        if not message_id:
            continue
        detail = gmail_get(
            access_token,
            f"users/me/messages/{message_id}",
            params={
                "format": "metadata",
                "metadataHeaders": ["Subject", "From", "Date"],
            },
        )
        payload = detail.get("payload", {})
        headers = payload.get("headers", [])
        header_map = {h.get("name", "").lower(): h.get("value", "")
                      for h in headers}
        label_ids = detail.get("labelIds", [])
        is_unread = "UNREAD" in label_ids
        is_inbox = "INBOX" in label_ids
        is_sent = "SENT" in label_ids
        results.append(
            {
                "id": detail.get("id", ""),
                "threadId": detail.get("threadId", ""),
                "snippet": detail.get("snippet", ""),
                "subject": header_map.get("subject", "(No Subject)"),
                "from": header_map.get("from", "Unknown Sender"),
                "date": header_map.get("date", ""),
                "isUnread": is_unread,
                "isInbox": is_inbox,
                "isSent": is_sent,
                "internalDate": detail.get("internalDate", ""),
            }
        )
    return results


def get_email_details_impl(access_token: str, message_id: str) -> dict[str, Any]:
    # Fetch one message in full so the LLM can read its body.
    detail = gmail_get(
        access_token,
        f"users/me/messages/{message_id}",
        params={"format": "full"},
    )
    return {
        "id": detail.get("id"),
        "threadId": detail.get("threadId"),
        "snippet": detail.get("snippet", ""),
        "payload": detail.get("payload", {}),
    }


def send_email_impl(access_token: str, to: str, subject: str, body: str) -> dict[str, str]:
    # Encode and POST the message to Gmail's send endpoint.
    msg = EmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    msg["Content-Type"] = "text/plain; charset=UTF-8"
    msg.set_content(body)

    encoded = base64.urlsafe_b64encode(
        msg.as_bytes()).decode("utf-8").rstrip("=")
    sent = gmail_get(
        access_token,
        "users/me/messages/send",
        method="POST",
        body={"raw": encoded},
    )
    return {"id": sent.get("id", ""), "threadId": sent.get("threadId", "")}


def last_ai_message(messages: list[BaseMessage]) -> AIMessage | None:
    # Return the most recent assistant message, if any.
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


# Cap the LLM context — keep last K verbatim, stub older tool results.
def trim_messages_for_llm(
    messages: list[BaseMessage],
    max_recent: int = 6,
    tool_stub: str = "(prior tool result omitted to keep context small)",
) -> list[BaseMessage]:
    if len(messages) <= max_recent:
        return messages
    head = messages[:-max_recent]
    tail = messages[-max_recent:]
    trimmed: list[BaseMessage] = []
    for message in head:
        if isinstance(message, ToolMessage):
            trimmed.append(
                ToolMessage(content=tool_stub,
                            tool_call_id=message.tool_call_id)
            )
        else:
            trimmed.append(message)
    return [*trimmed, *tail]


def normalize_tool_name(name: str) -> str:
    # Lowercase + strip separators so "Send_Email" and "sendemail" both match.
    return name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


_GMAIL_MESSAGE_ID_RE = __import__("re").compile(r"^[A-Za-z0-9_-]{16,}$")


def _is_valid_gmail_message_id(candidate: str) -> bool:
    # Real Gmail ids are 16+ url-safe chars; reject hallucinated subjects/indices.
    return bool(candidate) and bool(_GMAIL_MESSAGE_ID_RE.match(candidate))


def coerce_tool_args(args: Any) -> dict[str, Any]:
    # Some providers (Groq/Gemini) hand back tool args as a JSON string; parse.
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        text = args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


class MailAgent:
    # Provider order matters: primary first, fallbacks on 429/413.
    PRIMARY_MODEL = "gemini-2.5-flash"
    FALLBACK_MODELS = ("qwen/qwen3.6-27b", "openai/gpt-oss-120b")
    BACKOFF_BASE_SECONDS = 2.0
    BACKOFF_FACTOR = 2.0
    BACKOFF_JITTER_SECONDS = 1.0
    BACKOFF_MAX_SECONDS = 60.0

    def __init__(self):
        # Load keys, bind tools, build provider chain and compiled graph.
        gemini_key = os.getenv("GOOGLE_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")

        if not gemini_key:
            raise RuntimeError("GOOGLE_API_KEY is required in agent/.env")

        self.tools = [SearchEmails, GetEmailDetails,
                      UpdateDraft, SendEmail, SetView, OpenEmail]
        self.providers = self._build_providers(gemini_key, groq_key)
        self.llm = self.providers[0]
        self.graph = self._build_graph()

    def _build_providers(self, gemini_key: str, groq_key: str | None):
        # Primary Gemini + optional Groq fallbacks, all bound to the same tools.
        providers = [
            ChatGoogleGenerativeAI(
                model=self.PRIMARY_MODEL,
                temperature=0.2,
                google_api_key=gemini_key,
            ).bind_tools(self.tools),
        ]
        if groq_key and self.FALLBACK_MODELS:
            for model_name in self.FALLBACK_MODELS:
                providers.append(
                    ChatGroq(
                        model=model_name,
                        temperature=0.2,
                        groq_api_key=groq_key,
                    ).bind_tools(self.tools)
                )
        return providers

    def _is_rate_limit_error(self, exc: Exception) -> bool:
        # Treat Gemini 429 and Groq 413 as "retry on another provider".
        if isinstance(exc, BaseException):
            status = getattr(exc, "status_code", None) or getattr(
                exc, "code", None)
            if status in (429, 413):
                return True
        message = str(exc).lower()
        return (
            "429" in message
            or "413" in message
            or "rate limit" in message
            or "resource_exhausted" in message
            or "request too large" in message
            or "tokens per minute" in message
        )

    def _sleep_with_jitter(self, attempt: int) -> None:
        # Exponential backoff with uniform jitter, clamped to BACKOFF_MAX_SECONDS.
        delay = min(self.BACKOFF_BASE_SECONDS *
                    (self.BACKOFF_FACTOR ** attempt), self.BACKOFF_MAX_SECONDS)
        delay += random.uniform(0, self.BACKOFF_JITTER_SECONDS)
        time.sleep(delay)

    def _invoke_with_fallback(self, messages: list[BaseMessage]):
        # Walk providers in order; on 429/413 hop to the next, or sleep + restart.
        attempt = 0
        provider_index = 0
        while True:
            try:
                return self.providers[provider_index].invoke(messages)
            except Exception as exc:
                if not self._is_rate_limit_error(exc):
                    raise
                provider_index += 1
                if provider_index >= len(self.providers):
                    self._sleep_with_jitter(attempt)
                    attempt += 1
                    provider_index = 0

    def _planner_node(self, state: MailAgentState):
        # LLM turn: build a system prompt, call the provider chain, return the AIMessage.
        draft = state.get("active_draft", empty_draft())
        system = SystemMessage(
            content=(
                "You are a Gmail co-agent with UI navigation powers. "
                "Use tools to drive the user's email UI in real time, not just chat.\n"
                "Available tools:\n"
                "  - SetView(view='inbox'|'sent'|'read'|'unread'|'filter'): switch the visible mailbox pane. "
                "Call this whenever the user asks to view a specific category.\n"
                "  - SearchEmails(query, max_results): translate the user's natural-language request into a "
                "Gmail query (e.g. 'unread from boss last week' -> 'from:boss after:<7d ago> is:unread') and call "
                "this. The results show in the mail list automatically.\n"
                "  - GetEmailDetails(message_id): fetch full body of one email when the user asks to read it.\n"
                "  - OpenEmail(message_id): navigate the user's UI to the email detail page for that id. "
                "ONLY use this when the user explicitly asks to open, show, or view a specific email.\n"
                "  - UpdateDraft({to,subject,body}): open the compose window with prefilled fields so the user "
                "can review/edit before sending. Use this for 'draft me an email', 'draft me a reply', or "
                "'compose something to X' requests. For replies/forward, prefix the subject with 'Re:' or 'Fwd:' "
                "respectively so the UI knows which mode to open. Do NOT call OpenEmail in the same turn — the "
                "compose popup opens by itself once the draft is set.\n"
                "  - SendEmail(to,subject,body): call this when the user has clearly asked to send — e.g. "
                "'send it', 'send the reply', 'reply and send', 'send that email', 'go ahead and send', or any "
                "variant that authorizes delivery. The graph pauses before actually sending so the UI shows a "
                "review/approve modal. The user can still cancel there.\n"
                "Rule of thumb: if the user's message contains 'send' (in the imperative) OR continues from a "
                "draft they just approved, call SendEmail. If the user says 'draft', 'prepare', or 'write me a "
                "reply' (without 'send'), use UpdateDraft instead.\n"
                "You MAY call UpdateDraft and SendEmail in the same turn when the user clearly wants both "
                "compose-popup preview AND delivery (e.g. 'send a reply to the NPS email'). UpdateDraft seeds "
                "the popup, SendEmail fires the interrupt that lets the user confirm or cancel.\n"
                "Forward flow is DIFFERENT from reply flow. The user must always review a forwarded email "
                "before it leaves the account. Forward = UpdateDraft ONLY, never SendEmail in the same turn. "
                "Steps: (1) if the user gave a recipient, use it; if not, leave `to` empty so they can fill it. "
                "(2) call GetEmailDetails on the message currently being viewed to read its body. "
                "(3) call UpdateDraft with subject='Fwd: <original subject>' and body=<quoted original body> "
                "so the compose popup opens with the forwarded content already in place. "
                "Do NOT call SendEmail after a forward — the user has to confirm in the compose popup.\n"
                "Do NOT combine UpdateDraft with OpenEmail — that causes the compose popup to bounce.\n"
                "Do NOT combine SetView with OpenEmail in the same turn. Pick one based on the user's intent:\n"
                "  - 'go back', 'back', 'back to inbox', 'show inbox', 'show all emails', "
                "    'show me read/unread emails' -> ALWAYS call SetView('inbox') for 'go back' / 'back' "
                "    (NOT the previously selected view — the user wants the inbox), and use SetView for the "
                "    category they asked for otherwise. Optionally call SearchEmails afterwards. "
                "    Never OpenEmail for these requests.\n"
                "  - 'open the X email', 'show me the email about Y' -> call OpenEmail (and optionally "
                "    SearchEmails first to resolve the id) — never SetView.\n"
                "Mixing them in one turn makes the UI ping-pong between the list and the detail page.\n"
                "Always prefer tools over text-only answers. If a tool fits the request, call it; do not just "
                "narrate the answer in chat. Users expect the UI to update, not the chat thread.\n"
                "When in doubt, prefer SearchEmails + SetView (or OpenEmail) so the UI updates instead of only "
                "text in chat. Keep drafts concise and professional.\n\n"
                f"Current draft JSON: {json.dumps(draft)}\n"
                f"Current search results count: {len(state.get('search_results', []))}"
            )
        )
        response = self._invoke_with_fallback(
            [system, *trim_messages_for_llm(state.get("messages") or [])])
        return {"messages": [response]}

    def _build_graph(self):
        # Wire planner/action/review/send_email with an interrupt before the send.
        graph_builder = StateGraph(MailAgentState)
        graph_builder.add_node("planner_node", self._planner_node)
        graph_builder.add_node("action_node", self._action_node)
        graph_builder.add_node("review_node", self._review_node)
        graph_builder.add_node("send_email_node", self._send_email_node)

        graph_builder.add_edge(START, "planner_node")
        graph_builder.add_conditional_edges(
            "planner_node", self._route_after_planner)
        graph_builder.add_edge("action_node", "planner_node")
        graph_builder.add_edge("review_node", "send_email_node")
        graph_builder.add_edge("send_email_node", END)

        return graph_builder.compile(
            checkpointer=MemorySaver(),
            interrupt_before=["send_email_node"],
        )

    def _route_after_planner(self, state: MailAgentState):
        # SendEmail goes through review; everything else goes through action.
        ai = last_ai_message(state.get("messages") or [])
        if not ai or not ai.tool_calls:
            return END

        tool_names = {normalize_tool_name(
            call.get("name", "")) for call in ai.tool_calls}
        if "sendemail" in tool_names:
            return "review_node"
        return "action_node"

    def _action_node(self, state: MailAgentState):
        # Execute the LLM's tool calls (search, get, draft, view, open) and update state.
        ai = last_ai_message(state.get("messages") or [])
        if not ai:
            return {}

        access_token = state.get("access_token", "")
        if not access_token:
            raise RuntimeError("Missing access token in state")

        tool_messages: list[ToolMessage] = []
        search_results = state.get("search_results", [])
        draft = dict(state.get("active_draft", empty_draft()))
        desired_view = state.get("desired_view", "")
        open_message_id = state.get("open_message_id", "")

        for call in ai.tool_calls:
            call_name = normalize_tool_name(call.get("name", ""))
            call_args = coerce_tool_args(call.get("args", {}))
            call_id = call.get("id", str(uuid4()))

            try:
                if call_name == "searchemails":
                    results = search_emails_impl(
                        access_token=access_token,
                        query=str(call_args.get("query", "")),
                        max_results=int(call_args.get("max_results", 10)),
                    )
                    search_results = results
                    tool_messages.append(
                        ToolMessage(content=json.dumps(
                            results), tool_call_id=call_id)
                    )
                elif call_name == "getemaildetails":
                    details = get_email_details_impl(
                        access_token=access_token,
                        message_id=str(call_args.get("message_id", "")),
                    )
                    tool_messages.append(
                        ToolMessage(content=json.dumps(
                            details), tool_call_id=call_id)
                    )
                elif call_name == "updatedraft":
                    for key in ("to", "subject", "body"):
                        value = call_args.get(key)
                        if isinstance(value, str):
                            draft[key] = value
                    tool_messages.append(
                        ToolMessage(
                            content=json.dumps({"active_draft": draft}),
                            tool_call_id=call_id,
                        )
                    )
                elif call_name == "setview":
                    requested_view = str(call_args.get(
                        "view", "")).strip().lower()
                    if requested_view in ("inbox", "sent", "read", "unread", "filter"):
                        desired_view = requested_view
                        tool_messages.append(
                            ToolMessage(
                                content=json.dumps(
                                    {"desired_view": desired_view}),
                                tool_call_id=call_id,
                            )
                        )
                    else:
                        tool_messages.append(
                            ToolMessage(
                                content=f"Unsupported view '{requested_view}'. Use inbox|sent|read|unread|filter.",
                                tool_call_id=call_id,
                            )
                        )
                elif call_name == "openemail":
                    requested_id = str(call_args.get("message_id", "")).strip()
                    # Reject hallucinated ids (subjects, indices) — they 400 at Gmail.
                    if requested_id and _is_valid_gmail_message_id(requested_id):
                        open_message_id = requested_id
                        tool_messages.append(
                            ToolMessage(
                                content=json.dumps(
                                    {"open_message_id": open_message_id}),
                                tool_call_id=call_id,
                            )
                        )
                    else:
                        tool_messages.append(
                            ToolMessage(
                                content=(
                                    "OpenEmail requires a real Gmail message_id "
                                    "(16+ hex/url-safe characters). If you don't have one, "
                                    "call SearchEmails first to resolve the user's request, "
                                    "then call OpenEmail with the resolved id."
                                ),
                                tool_call_id=call_id,
                            )
                        )
                else:
                    args_preview = json.dumps(
                        call_args)[:200] if call_args else "(no args)"
                    tool_messages.append(
                        ToolMessage(
                            content=(
                                f"Tool '{call.get('name', '')}' is not handled in action_node. "
                                f"args={args_preview}"
                            ),
                            tool_call_id=call_id,
                        )
                    )
            except Exception as exc:
                tool_messages.append(
                    ToolMessage(
                        content=f"Tool failure: {str(exc)}",
                        tool_call_id=call_id,
                    )
                )

        return {
            "messages": tool_messages,
            "search_results": search_results,
            "active_draft": draft,
            "desired_view": desired_view,
            "open_message_id": open_message_id,
        }

    def _review_node(self, state: MailAgentState):
        # Capture the SendEmail args as pending_send and flip requires_review for the UI.
        ai = last_ai_message(state.get("messages") or [])
        if not ai:
            return {"requires_review": False, "pending_send": None}

        pending_send = None
        for call in ai.tool_calls:
            if normalize_tool_name(call.get("name", "")) == "sendemail":
                pending_send = call.get("args", {})
                break

        return {"requires_review": bool(pending_send), "pending_send": pending_send}

    def _send_email_node(self, state: MailAgentState):
        # Actually deliver the message after human approval; clear the review flags.
        pending_send = state.get("pending_send")
        access_token = state.get("access_token", "")
        if not pending_send:
            return {"requires_review": False}
        if not access_token:
            raise RuntimeError("Missing access token in state")

        to = str(pending_send.get("to", "")).strip()
        subject = str(pending_send.get("subject", "")).strip()
        body = str(pending_send.get("body", ""))

        if not to or not subject:
            raise RuntimeError("Cannot send email: missing to/subject")

        sent = send_email_impl(
            access_token=access_token,
            to=to,
            subject=subject,
            body=body,
        )

        ai = last_ai_message(state.get("messages") or [])
        send_call_id = None
        if ai:
            for call in ai.tool_calls:
                if normalize_tool_name(call.get("name", "")) == "sendemail":
                    send_call_id = call.get("id")
                    break

        messages: list[BaseMessage] = []
        if send_call_id:
            messages.append(ToolMessage(
                content=json.dumps(sent), tool_call_id=send_call_id))
        messages.append(
            AIMessage(
                content=f"Email sent successfully to {to} with subject '{subject}'.")
        )

        return {
            "messages": messages,
            "requires_review": False,
            "pending_send": None,
            "active_draft": empty_draft(),
        }


FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")
agent = MailAgent()
app = FastAPI(title="Mail Co-Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def serialize_message(message: BaseMessage) -> dict[str, Any]:
    # Map a LangChain message to the JSON shape the frontend + proxy expect.
    role = "assistant"
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, ToolMessage):
        role = "tool"
    elif isinstance(message, SystemMessage):
        role = "system"
    data: dict[str, Any] = {
        "role": role,
        "content": message.content,
    }
    # Keep tool_calls on assistant messages so the proxy can synthesize a reply.
    if isinstance(message, AIMessage):
        raw_tool_calls = getattr(message, "tool_calls", None) or []
        if raw_tool_calls:
            data["tool_calls"] = [
                {
                    "id": str(call.get("id", "")),
                    "name": str(call.get("name", "")),
                    "args": call.get("args", {}) or {},
                }
                for call in raw_tool_calls
            ]
    return data


def serialize_state(snapshot_values: dict[str, Any], interrupted: bool):
    # Project a LangGraph snapshot into the JSON the AG-UI proxy emits.
    messages = snapshot_values.get("messages", []) or []
    return {
        "messages": [serialize_message(message) for message in messages],
        "active_draft": snapshot_values.get("active_draft", empty_draft()),
        "search_results": snapshot_values.get("search_results", []),
        "requires_review": snapshot_values.get("requires_review", False) or interrupted,
        "desired_view": snapshot_values.get("desired_view", "") or "",
        "open_message_id": snapshot_values.get("open_message_id", "") or "",
        "pending_send": snapshot_values.get("pending_send"),
    }


@app.get("/health")
def health():
    # Liveness probe for orchestrators.
    return {"status": "ok"}


@app.post("/agent/chat")
def chat(request: ChatRequest):
    # Run one agent turn; auto-reject stale interrupts so the next turn starts clean.
    thread_id = request.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        snapshot = agent.graph.get_state(config)
        current_values = snapshot.values if snapshot and snapshot.values else {}

        access_token = request.access_token or current_values.get(
            "access_token")
        if not access_token:
            raise HTTPException(
                status_code=400,
                detail="access_token is required for this thread")

        # Auto-reject stale interrupt so the new turn starts from a clean slate.
        if snapshot and snapshot.next:
            try:
                agent.graph.invoke(Command(resume="rejected"), config=config)
            except Exception:
                pass
            snapshot = agent.graph.get_state(config)

        input_state: MailAgentState = {
            "messages": [HumanMessage(content=request.message)],
            "access_token": access_token,
        }
        if "active_draft" not in current_values:
            input_state["active_draft"] = empty_draft()
        if "search_results" not in current_values:
            input_state["search_results"] = []

        agent.graph.invoke(input_state, config=config)
        updated = agent.graph.get_state(config)
        interrupted = bool(updated.next)

        return {
            "thread_id": thread_id,
            "state": serialize_state(updated.values or {}, interrupted),
            "interrupted": interrupted,
            "next": list(updated.next) if updated.next else [],
        }
    except HTTPException:
        raise
    except Exception as exc:
        # Return JSON 500 instead of the Starlette HTML page so the client can parse it.
        from fastapi.responses import JSONResponse

        message = str(exc)
        lowered = message.lower()
        is_rate_limit = any(
            marker in lowered
            for marker in ("429", "413", "rate limit", "request too large",
                           "resource_exhausted", "tokens per minute")
        )
        detail = (
            "The AI provider is rate-limiting this request (too many tokens or "
            "requests per minute). Wait a moment and try again."
            if is_rate_limit
            else f"Agent run failed: {message[:500]}"
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": detail,
                "detail": message[:1000],
                "thread_id": thread_id,
            },
        )


@app.post("/agent/approve")
def approve(request: ApproveRequest):
    # Resume the graph with "approved" so send_email_node actually delivers.
    config = {"configurable": {"thread_id": request.thread_id}}
    snapshot = agent.graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id")

    if request.access_token and not snapshot.values.get("access_token"):
        agent.graph.invoke(
            {"access_token": request.access_token}, config=config)
        snapshot = agent.graph.get_state(config)

    if not snapshot.next:
        raise HTTPException(
            status_code=400, detail="Thread is not waiting for approval")

    agent.graph.invoke(Command(resume="approved"), config=config)
    updated = agent.graph.get_state(config)
    interrupted = bool(updated.next)
    return {
        "thread_id": request.thread_id,
        "state": serialize_state(updated.values or {}, interrupted),
        "interrupted": interrupted,
        "next": list(updated.next) if updated.next else [],
    }


@app.get("/agent/state/{thread_id}")
def get_state(thread_id: str):
    # Read-only fetch of a thread's current snapshot.
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = agent.graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id")
    interrupted = bool(snapshot.next)
    return {
        "thread_id": thread_id,
        "state": serialize_state(snapshot.values or {}, interrupted),
        "interrupted": interrupted,
        "next": list(snapshot.next) if snapshot.next else [],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
