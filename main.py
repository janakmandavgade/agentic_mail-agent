import base64
import html
import json
import logging
import os
import random
import re
import time
from datetime import datetime, timezone
from email.utils import getaddresses, parseaddr
from pathlib import Path
from typing import Annotated, Any, TypedDict
from uuid import uuid4

import certifi
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

load_dotenv()
logger = logging.getLogger("mail-agent")
logging.basicConfig(level=logging.INFO)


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


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def empty_draft() -> dict[str, Any]:
    # mode: "new" | "reply" | "forward". Thread fields keep replies in the same Gmail thread.
    return {
        "to": "",
        "subject": "",
        "body": "",
        "mode": "new",
        "threadId": "",
        "inReplyTo": "",
        "references": "",
        "attachments": [],
    }


def normalize_draft(raw: Any) -> dict[str, Any]:
    draft = empty_draft()
    if isinstance(raw, dict):
        for key in draft:
            value = raw.get(key)
            if key == "attachments":
                if isinstance(value, list):
                    draft[key] = [a for a in value if isinstance(a, dict)]
            elif isinstance(value, str):
                draft[key] = value
    if draft["mode"] not in ("new", "reply", "forward"):
        draft["mode"] = "new"
    return draft


def draft_is_empty(draft: dict[str, Any]) -> bool:
    return not (draft.get("to") or draft.get("subject") or draft.get("body"))


class MailAgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    access_token: str
    active_draft: dict[str, Any]
    search_query: str
    search_results: list[dict[str, Any]]
    requires_review: bool
    pending_send: dict[str, Any] | None
    # What the user is looking at right now (sent by the frontend every turn).
    ui_context: dict[str, Any]
    # One-shot UI commands produced during the current turn; reset every turn.
    ui_actions: list[dict[str, Any]]
    turn_id: str


# ---------------------------------------------------------------------------
# Tool schemas (what the LLM sees)
# ---------------------------------------------------------------------------

class SearchEmails(BaseModel):
    """Search the mailbox with Gmail search syntax. Results are shown in the mail list in the UI."""
    query: str = Field(
        ...,
        description=(
            "Gmail search query, e.g. 'from:alice@x.com is:unread newer_than:7d', "
            "'subject:invoice has:attachment', 'in:sent to:bob'."
        ),
    )
    max_results: int = Field(default=10, ge=1, le=25)


class OpenEmail(BaseModel):
    """Open an email in the UI (detail page) and read its content."""
    message_id: str = Field(..., description="Real Gmail message id from search results or UI context.")


class GetEmailDetails(BaseModel):
    """Read an email's content without changing what the UI shows."""
    message_id: str


class SetView(BaseModel):
    """Switch the mailbox view shown in the UI. Also used for 'go back' (view='inbox')."""
    view: str = Field(..., description="One of: inbox, sent, read, unread.")


class ComposeEmail(BaseModel):
    """Start a NEW email (not a reply). Opens the compose window prefilled for the user to review."""
    to: str = Field(default="", description="Recipient email address(es), comma separated.")
    subject: str = ""
    body: str = ""


class ReplyToEmail(BaseModel):
    """Reply to an email. Opens the compose window with the original sender as recipient,
    'Re:' subject, threading headers and the quoted original. Only write the new reply text."""
    message_id: str
    body: str = Field(..., description="The reply text written for the user (no quote, no subject).")


class ForwardEmail(BaseModel):
    """Forward an email (with its attachments). Opens the compose window for review."""
    message_id: str
    to: str = Field(default="", description="Recipient(s). Leave empty if the user did not say.")
    note: str = Field(default="", description="Optional message above the forwarded content.")


class UpdateDraft(BaseModel):
    """Edit fields of the draft currently open in the compose window. Omitted fields stay unchanged."""
    to: str | None = None
    subject: str | None = None
    body: str | None = Field(default=None, description="Full replacement body text.")


class SendEmail(BaseModel):
    """Ask to send the current draft. The UI shows it for explicit user approval; nothing is
    sent until the user clicks Approve. Optional fields override the draft before review."""
    to: str | None = None
    subject: str | None = None
    body: str | None = None


TOOLS = [SearchEmails, OpenEmail, GetEmailDetails, SetView, ComposeEmail,
         ReplyToEmail, ForwardEmail, UpdateDraft, SendEmail]


class ChatRequest(BaseModel):
    thread_id: str | None = None
    message: str
    access_token: str | None = None
    ui_context: dict[str, Any] | None = None
    # Current compose window contents (null when the compose window is closed).
    draft: dict[str, Any] | None = None


class ApproveRequest(BaseModel):
    thread_id: str
    # "sent" once the UI delivered the email, "rejected" when the user cancelled.
    decision: str = "sent"
    draft: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Gmail helpers
# ---------------------------------------------------------------------------

def gmail_get(access_token: str, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"https://gmail.googleapis.com/gmail/v1/{path.lstrip('/')}"
    response = requests.get(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        params=params,
        timeout=30,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Gmail API error {response.status_code}: {response.text[:300]}")
    return response.json()


def _header_map(payload: dict[str, Any]) -> dict[str, str]:
    return {h.get("name", "").lower(): h.get("value", "") for h in payload.get("headers", []) or []}


def _decode_b64url(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8", errors="replace")


def _find_part(part: dict[str, Any], mime: str) -> str | None:
    if part.get("mimeType") == mime and (part.get("body") or {}).get("data"):
        return part["body"]["data"]
    for child in part.get("parts", []) or []:
        found = _find_part(child, mime)
        if found:
            return found
    return None


def _html_to_text(raw: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _collect_attachments(part: dict[str, Any], message_id: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    body = part.get("body") or {}
    if body.get("attachmentId") and (part.get("filename") or "").strip():
        found.append({
            "sourceMessageId": message_id,
            "attachmentId": body["attachmentId"],
            "filename": part["filename"].strip(),
            "mimeType": part.get("mimeType") or "application/octet-stream",
            "size": body.get("size", 0),
        })
    for child in part.get("parts", []) or []:
        found.extend(_collect_attachments(child, message_id))
    return found


def fetch_message(access_token: str, message_id: str) -> dict[str, Any]:
    # Full message, decoded into plain fields the LLM and the compose window can use.
    detail = gmail_get(access_token, f"users/me/messages/{message_id}", params={"format": "full"})
    payload = detail.get("payload", {}) or {}
    headers = _header_map(payload)
    plain = _find_part(payload, "text/plain")
    if plain:
        body = _decode_b64url(plain)
    else:
        html_data = _find_part(payload, "text/html")
        body = _html_to_text(_decode_b64url(html_data)) if html_data else detail.get("snippet", "")
    return {
        "id": detail.get("id", message_id),
        "threadId": detail.get("threadId", ""),
        "from": headers.get("from", ""),
        "replyTo": headers.get("reply-to", ""),
        "to": headers.get("to", ""),
        "cc": headers.get("cc", ""),
        "subject": headers.get("subject", "(No Subject)"),
        "date": headers.get("date", ""),
        "messageIdHeader": headers.get("message-id", ""),
        "references": headers.get("references", ""),
        "body": body.strip(),
        "attachments": _collect_attachments(payload, detail.get("id", message_id)),
    }


def search_emails_impl(access_token: str, query: str, max_results: int = 10) -> list[dict[str, Any]]:
    data = gmail_get(access_token, "users/me/messages",
                     params={"q": query, "maxResults": str(max_results)})
    results: list[dict[str, Any]] = []
    for item in data.get("messages", []) or []:
        message_id = item.get("id")
        if not message_id:
            continue
        detail = gmail_get(
            access_token,
            f"users/me/messages/{message_id}",
            params={"format": "metadata", "metadataHeaders": ["Subject", "From", "Date"]},
        )
        headers = _header_map(detail.get("payload", {}) or {})
        label_ids = detail.get("labelIds", []) or []
        results.append({
            "id": detail.get("id", ""),
            "threadId": detail.get("threadId", ""),
            "snippet": detail.get("snippet", ""),
            "subject": headers.get("subject", "(No Subject)"),
            "from": headers.get("from", "Unknown Sender"),
            "date": headers.get("date", ""),
            "isUnread": "UNREAD" in label_ids,
            "isInbox": "INBOX" in label_ids,
            "isSent": "SENT" in label_ids,
            "internalDate": detail.get("internalDate", ""),
        })
    return results


def with_prefix(subject: str, prefix: str) -> str:
    subject = (subject or "").strip()
    lowered = subject.lower()
    if prefix == "Re:" and lowered.startswith("re:"):
        return subject
    if prefix == "Fwd:" and (lowered.startswith("fwd:") or lowered.startswith("fw:")):
        return subject
    return f"{prefix} {subject}".strip()


def reply_recipient(original: dict[str, Any], user_email: str) -> str:
    # Reply-To wins over From. When replying to our own sent mail, answer the original recipients.
    sender = parseaddr(original.get("replyTo") or original.get("from") or "")[1]
    if user_email and sender.lower() == user_email.lower():
        recipients = [addr for _, addr in getaddresses([original.get("to", "")]) if addr]
        if recipients:
            return ", ".join(recipients)
    return sender


def quote_text(text: str, limit: int = 3000) -> str:
    text = text[:limit]
    return "\n".join(f"> {line}" for line in text.splitlines())


def build_reply_draft(original: dict[str, Any], body: str, user_email: str) -> dict[str, Any]:
    references = " ".join(p for p in [original.get("references", ""), original.get("messageIdHeader", "")] if p)
    quoted = f"On {original.get('date', '')}, {original.get('from', '')} wrote:\n{quote_text(original.get('body', ''))}"
    draft = empty_draft()
    draft.update({
        "to": reply_recipient(original, user_email),
        "subject": with_prefix(original.get("subject", ""), "Re:"),
        "body": f"{body.strip()}\n\n{quoted}",
        "mode": "reply",
        "threadId": original.get("threadId", ""),
        "inReplyTo": original.get("messageIdHeader", ""),
        "references": references.strip(),
    })
    return draft


def build_forward_draft(original: dict[str, Any], to: str, note: str) -> dict[str, Any]:
    forwarded = "\n".join([
        "---------- Forwarded message ---------",
        f"From: {original.get('from', '')}",
        f"Date: {original.get('date', '')}",
        f"Subject: {original.get('subject', '')}",
        f"To: {original.get('to', '')}",
        "",
        original.get("body", ""),
    ])
    draft = empty_draft()
    draft.update({
        "to": to.strip(),
        "subject": with_prefix(original.get("subject", ""), "Fwd:"),
        "body": f"{note.strip()}\n\n{forwarded}".lstrip("\n"),
        "mode": "forward",
        "attachments": original.get("attachments", []),
    })
    return draft


def message_for_llm(message: dict[str, Any], limit: int = 4000) -> dict[str, Any]:
    # Compact view: no raw payloads, truncated body, attachment names only.
    return {
        "id": message["id"],
        "threadId": message["threadId"],
        "from": message["from"],
        "to": message["to"],
        "cc": message["cc"],
        "subject": message["subject"],
        "date": message["date"],
        "body": message["body"][:limit],
        "attachments": [a["filename"] for a in message["attachments"]],
    }


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

_GMAIL_MESSAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")


def is_valid_message_id(candidate: str) -> bool:
    return bool(candidate) and bool(_GMAIL_MESSAGE_ID_RE.match(candidate))


def normalize_tool_name(name: str) -> str:
    return name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def coerce_tool_args(args: Any) -> dict[str, Any]:
    # Some providers return tool args as a JSON string.
    if isinstance(args, dict):
        return args
    if isinstance(args, str) and args.strip():
        try:
            parsed = json.loads(args)
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def last_ai_message(messages: list[BaseMessage]) -> AIMessage | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def trim_messages_for_llm(messages: list[BaseMessage], max_recent: int = 8) -> list[BaseMessage]:
    # Keep the last K messages verbatim; stub older tool results to keep the prompt small.
    if len(messages) <= max_recent:
        return messages
    head, tail = messages[:-max_recent], messages[-max_recent:]
    trimmed: list[BaseMessage] = []
    for message in head:
        if isinstance(message, ToolMessage):
            trimmed.append(ToolMessage(content="(older tool result omitted)",
                                       tool_call_id=message.tool_call_id))
        else:
            trimmed.append(message)
    return [*trimmed, *tail]


def is_rate_limit_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (429, 413):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in (
        "429", "413", "rate limit", "resource_exhausted", "request too large", "tokens per minute"))


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class MailAgent:
    # Provider order: OpenRouter (free router) -> Gemini -> Groq. Any failure moves to the next one.
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    GROQ_MODELS = tuple(
        m.strip() for m in os.getenv("GROQ_MODELS", "openai/gpt-oss-120b,llama-3.3-70b-versatile").split(",")
        if m.strip()
    )
    MAX_ROUNDS = 3
    BACKOFF_BASE_SECONDS = 2.0

    def __init__(self):
        self.providers = self._build_providers()
        if not self.providers:
            raise RuntimeError(
                "No LLM configured. Set OPENROUTER_API_KEY, GOOGLE_API_KEY or GROQ_API_KEY in agent/.env")
        logger.info("LLM chain: %s", " -> ".join(name for name, _ in self.providers))
        self.graph = self._build_graph()

    def _build_providers(self):
        providers = []
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        gemini_key = os.getenv("GOOGLE_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")

        if openrouter_key:
            from langchain_openai import ChatOpenAI

            providers.append((
                f"openrouter:{self.OPENROUTER_MODEL}",
                ChatOpenAI(
                    model=self.OPENROUTER_MODEL,
                    api_key=openrouter_key,
                    base_url="https://openrouter.ai/api/v1",
                    temperature=0.2,
                    timeout=60,
                    max_retries=0,
                ).bind_tools(TOOLS),
            ))
        if gemini_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            providers.append((
                f"gemini:{self.GEMINI_MODEL}",
                ChatGoogleGenerativeAI(
                    model=self.GEMINI_MODEL,
                    temperature=0.2,
                    google_api_key=gemini_key,
                ).bind_tools(TOOLS),
            ))
        if groq_key:
            from langchain_groq import ChatGroq

            for model_name in self.GROQ_MODELS:
                providers.append((
                    f"groq:{model_name}",
                    ChatGroq(model=model_name, temperature=0.2, groq_api_key=groq_key).bind_tools(TOOLS),
                ))
        return providers

    def _invoke_with_fallback(self, messages: list[BaseMessage]) -> AIMessage:
        # Walk the chain; on failure try the next provider. Back off between rounds on rate limits.
        last_exc: Exception | None = None
        for round_index in range(self.MAX_ROUNDS):
            rate_limited = False
            for name, provider in self.providers:
                try:
                    return provider.invoke(messages)
                except Exception as exc:  # noqa: BLE001 - every provider error means "try the next one"
                    logger.warning("LLM provider %s failed: %s", name, str(exc)[:300])
                    last_exc = exc
                    rate_limited = rate_limited or is_rate_limit_error(exc)
            if not rate_limited:
                break
            time.sleep(self.BACKOFF_BASE_SECONDS * (2 ** round_index) + random.uniform(0, 1))
        raise last_exc or RuntimeError("All LLM providers failed")

    def _system_prompt(self, state: MailAgentState) -> str:
        ui = state.get("ui_context") or {}
        draft = state.get("active_draft") or empty_draft()
        results = state.get("search_results") or []
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d (%A)")

        if ui.get("page") == "mail_detail" and ui.get("message_id"):
            location = (
                f"The user is viewing ONE email: id={ui.get('message_id')}, "
                f"from={ui.get('from', '')!r}, subject={ui.get('subject', '')!r}. "
                "'this email', 'it', 'reply', 'forward' refer to this email unless the user says otherwise."
            )
        else:
            location = f"The user is on the mail list, view={ui.get('view', 'inbox')!r}."

        if results:
            rows = "\n".join(
                f"  {i + 1}. id={r.get('id')} | from={r.get('from', '')} | subject={r.get('subject', '')} | date={r.get('date', '')}"
                for i, r in enumerate(results[:15])
            )
            results_block = f"Last search ({state.get('search_query', '')!r}) shown in the UI:\n{rows}"
        else:
            results_block = "No search results are shown."

        draft_block = (
            "Compose window is closed (no draft)." if draft_is_empty(draft) else
            "Compose window is OPEN with this draft: " + json.dumps(
                {k: draft[k] for k in ("to", "subject", "mode")} | {"body": draft["body"][:1500]})
        )

        return (
            "You are a Gmail co-pilot that operates the user's mail app UI through tools. Every action "
            "must happen in the UI, so use tools instead of only describing things in chat.\n"
            f"Today is {today}. The user's own address is {ui.get('user_email') or 'unknown'}.\n\n"
            "How to handle requests:\n"
            "- Find/search/show emails -> SearchEmails with a proper Gmail query (from:, to:, subject:, "
            "is:unread, has:attachment, newer_than:7d, after:YYYY/MM/DD). Results appear in the mail list.\n"
            "- Show inbox / sent / read / unread, or 'go back' -> SetView (go back = inbox).\n"
            "- Open/show/read/summarize a specific email -> OpenEmail with its id (search first if you don't "
            "have the id). Then answer from its content.\n"
            "- Reply -> ReplyToEmail(message_id, body). Never guess the recipient; the tool sets it to the "
            "original sender. If the target email is unclear, search first.\n"
            "- Forward -> ForwardEmail(message_id, to, note).\n"
            "- Write/draft a new email -> ComposeEmail(to, subject, body).\n"
            "- Change the open draft ('make it shorter', 'change subject') -> UpdateDraft.\n"
            "- Send -> SendEmail. Only when the user explicitly asks to send. It shows the draft for "
            "approval; tell the user to click Approve & Send. Never claim an email was sent.\n"
            "- If you need an email id, use the ids listed below or in the UI context. Never invent ids.\n"
            "Write drafts in the user's voice, concise and professional, signed without placeholder names. "
            "Keep chat replies short.\n\n"
            f"UI context: {location}\n{results_block}\n{draft_block}"
        )

    def _planner_node(self, state: MailAgentState):
        system = SystemMessage(content=self._system_prompt(state))
        response = self._invoke_with_fallback([system, *trim_messages_for_llm(state.get("messages") or [])])
        return {"messages": [response]}

    def _route_after_planner(self, state: MailAgentState):
        ai = last_ai_message(state.get("messages") or [])
        if ai and ai.tool_calls:
            return "action_node"
        return END

    def _action_node(self, state: MailAgentState):
        ai = last_ai_message(state.get("messages") or [])
        if not ai:
            return {}
        access_token = state.get("access_token", "")
        if not access_token:
            raise RuntimeError("Missing access token in state")

        user_email = (state.get("ui_context") or {}).get("user_email", "")
        updates: dict[str, Any] = {}
        ui_actions = list(state.get("ui_actions") or [])
        draft = normalize_draft(state.get("active_draft"))
        tool_messages: list[ToolMessage] = []

        def reply(call_id: str, content: Any) -> None:
            text = content if isinstance(content, str) else json.dumps(content)
            tool_messages.append(ToolMessage(content=text, tool_call_id=call_id))

        def open_compose() -> None:
            ui_actions.append({"type": "open_compose", "draft": dict(draft)})

        for call in ai.tool_calls:
            name = normalize_tool_name(call.get("name", ""))
            args = coerce_tool_args(call.get("args", {}))
            call_id = call.get("id") or str(uuid4())
            message_id = str(args.get("message_id", "")).strip()

            try:
                if name in ("openemail", "getemaildetails", "replytoemail", "forwardemail") \
                        and not is_valid_message_id(message_id):
                    reply(call_id, "Invalid message_id. Use an id from the search results or UI context, "
                                   "or call SearchEmails first.")
                    continue

                if name == "searchemails":
                    query = str(args.get("query", "")).strip()
                    max_results = max(1, min(25, int(args.get("max_results", 10) or 10)))
                    results = search_emails_impl(access_token, query, max_results)
                    updates["search_query"] = query
                    updates["search_results"] = results
                    ui_actions.append({"type": "show_search", "query": query, "results": results})
                    reply(call_id, {
                        "count": len(results),
                        "results": [{k: r[k] for k in ("id", "from", "subject", "date", "snippet")}
                                    for r in results],
                    })

                elif name == "openemail":
                    message = fetch_message(access_token, message_id)
                    ui_actions.append({"type": "open_email", "message_id": message_id})
                    reply(call_id, {"opened_in_ui": True, **message_for_llm(message)})

                elif name == "getemaildetails":
                    reply(call_id, message_for_llm(fetch_message(access_token, message_id)))

                elif name == "setview":
                    view = str(args.get("view", "")).strip().lower()
                    if view not in ("inbox", "sent", "read", "unread"):
                        reply(call_id, f"Unsupported view {view!r}. Use inbox|sent|read|unread.")
                        continue
                    ui_actions.append({"type": "set_view", "view": view})
                    reply(call_id, {"view": view, "shown_in_ui": True})

                elif name == "composeemail":
                    draft = empty_draft()
                    for key in ("to", "subject", "body"):
                        if isinstance(args.get(key), str):
                            draft[key] = args[key]
                    open_compose()
                    reply(call_id, {"compose_opened": True, "draft": {k: draft[k] for k in ("to", "subject")}})

                elif name == "replytoemail":
                    original = fetch_message(access_token, message_id)
                    draft = build_reply_draft(original, str(args.get("body", "")), user_email)
                    open_compose()
                    reply(call_id, {"compose_opened": True, "to": draft["to"], "subject": draft["subject"]})

                elif name == "forwardemail":
                    original = fetch_message(access_token, message_id)
                    draft = build_forward_draft(original, str(args.get("to", "")), str(args.get("note", "")))
                    open_compose()
                    reply(call_id, {"compose_opened": True, "to": draft["to"], "subject": draft["subject"],
                                    "attachments": [a["filename"] for a in draft["attachments"]]})

                elif name == "updatedraft":
                    for key in ("to", "subject", "body"):
                        if isinstance(args.get(key), str):
                            draft[key] = args[key]
                    open_compose()
                    reply(call_id, {"compose_opened": True, "draft": {k: draft[k] for k in ("to", "subject")}})

                elif name == "sendemail":
                    for key in ("to", "subject", "body"):
                        if isinstance(args.get(key), str) and args[key].strip():
                            draft[key] = args[key]
                    if not draft["to"].strip() or not draft["subject"].strip():
                        reply(call_id, "Cannot send: the draft needs a recipient and a subject. "
                                       "Ask the user or update the draft first.")
                        continue
                    updates["requires_review"] = True
                    updates["pending_send"] = dict(draft)
                    open_compose()
                    reply(call_id, "The draft is shown in the compose window awaiting the user's approval. "
                                   "It is NOT sent yet. Tell the user to review and click 'Approve & Send'. "
                                   "Do not call SendEmail again this turn.")

                else:
                    reply(call_id, f"Unknown tool {call.get('name', '')!r}.")
            except Exception as exc:  # noqa: BLE001 - report tool failures back to the LLM
                logger.exception("Tool %s failed", name)
                reply(call_id, f"Tool failure: {str(exc)[:500]}")

        return {**updates, "messages": tool_messages, "active_draft": draft, "ui_actions": ui_actions}

    def _build_graph(self):
        builder = StateGraph(MailAgentState)
        builder.add_node("planner_node", self._planner_node)
        builder.add_node("action_node", self._action_node)
        builder.add_edge(START, "planner_node")
        builder.add_conditional_edges("planner_node", self._route_after_planner)
        builder.add_edge("action_node", "planner_node")
        return builder.compile(checkpointer=MemorySaver())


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


def serialize_state(values: dict[str, Any], thread_id: str) -> dict[str, Any]:
    # What the AG-UI proxy puts in STATE_SNAPSHOT. Raw messages stay server-side.
    messages = values.get("messages", []) or []
    reply = ""
    if messages and isinstance(messages[-1], AIMessage):
        reply = message_text(messages[-1])
    return {
        "thread_id": thread_id,
        "turn_id": values.get("turn_id", ""),
        "reply": reply,
        "active_draft": normalize_draft(values.get("active_draft")),
        "search_query": values.get("search_query", ""),
        "search_results": values.get("search_results", []),
        "requires_review": bool(values.get("requires_review", False)),
        "pending_send": values.get("pending_send"),
        "ui_context": values.get("ui_context", {}),
        "ui_actions": values.get("ui_actions", []),
    }


def error_response(exc: Exception, thread_id: str) -> JSONResponse:
    message = str(exc)
    detail = (
        "The AI providers are rate-limiting right now. Wait a moment and try again."
        if is_rate_limit_error(exc) else f"Agent run failed: {message[:500]}"
    )
    return JSONResponse(status_code=500, content={"error": detail, "detail": detail, "thread_id": thread_id})


@app.get("/health")
def health():
    return {"status": "ok", "providers": [name for name, _ in agent.providers]}


@app.post("/agent/chat")
def chat(request: ChatRequest):
    thread_id = request.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}

    try:
        snapshot = agent.graph.get_state(config)
        current = snapshot.values if snapshot and snapshot.values else {}
        access_token = request.access_token or current.get("access_token")
        if not access_token:
            raise HTTPException(status_code=400, detail="access_token is required for this thread")

        # Each turn starts clean: no leftover UI commands, any unapproved send is abandoned,
        # and the frontend's view of the compose window / page is the truth.
        input_state: MailAgentState = {
            "messages": [HumanMessage(content=request.message)],
            "access_token": access_token,
            "ui_actions": [],
            "turn_id": str(uuid4()),
            "requires_review": False,
            "pending_send": None,
            "active_draft": normalize_draft(request.draft),
            "ui_context": request.ui_context or current.get("ui_context") or {},
        }
        if "search_results" not in current:
            input_state["search_results"] = []

        agent.graph.invoke(input_state, config=config)
        updated = agent.graph.get_state(config)
        return {"thread_id": thread_id, "state": serialize_state(updated.values or {}, thread_id)}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - JSON error body so the proxy can show it in chat
        logger.exception("Agent run failed")
        return error_response(exc, thread_id)


@app.post("/agent/approve")
def approve(request: ApproveRequest):
    # The UI delivered (or cancelled) the pending email; record the outcome in the thread.
    config = {"configurable": {"thread_id": request.thread_id}}
    snapshot = agent.graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id")

    draft = normalize_draft(request.draft or snapshot.values.get("pending_send"))
    if request.decision == "sent":
        note = f"Email sent to {draft['to']} with subject '{draft['subject']}'."
        values = {"active_draft": empty_draft()}
    else:
        note = "Sending was cancelled by the user. The draft was not sent."
        values = {"active_draft": draft}
    values.update({
        "messages": [AIMessage(content=note)],
        "requires_review": False,
        "pending_send": None,
        "ui_actions": [],
    })
    agent.graph.update_state(config, values, as_node="planner_node")
    updated = agent.graph.get_state(config)
    return {"thread_id": request.thread_id, "state": serialize_state(updated.values or {}, request.thread_id)}


@app.get("/agent/state/{thread_id}")
def get_state(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = agent.graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id")
    return {"thread_id": thread_id, "state": serialize_state(snapshot.values or {}, thread_id)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
