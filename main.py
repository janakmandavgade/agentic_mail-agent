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
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()


def _sanitize_ssl_env() -> None:
    # Some Windows setups expose invalid cert env paths, which breaks google-genai
    # client initialization with OSError(22). Normalize or clear bad paths.
    path_vars = ["SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_DIR"]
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

    # Ensure a valid CA bundle path exists for SSL context creation.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


_sanitize_ssl_env()


class DraftState(TypedDict):
    to: str
    subject: str
    body: str


class SearchResult(TypedDict):
    id: str
    threadId: str
    snippet: str


class MailAgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    access_token: str
    active_draft: DraftState
    search_results: list[SearchResult]
    requires_review: bool
    pending_send: dict[str, Any] | None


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
        raise RuntimeError(f"Gmail API error {response.status_code}: {response.text}")
    return response.json()


def search_emails_impl(access_token: str, query: str, max_results: int = 10) -> list[SearchResult]:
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
            params={"format": "metadata"},
        )
        results.append(
            {
                "id": detail.get("id", ""),
                "threadId": detail.get("threadId", ""),
                "snippet": detail.get("snippet", ""),
            }
        )
    return results


def get_email_details_impl(access_token: str, message_id: str) -> dict[str, Any]:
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
    msg = EmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    msg["Content-Type"] = "text/plain; charset=UTF-8"
    msg.set_content(body)

    encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8").rstrip("=")
    sent = gmail_get(
        access_token,
        "users/me/messages/send",
        method="POST",
        body={"raw": encoded},
    )
    return {"id": sent.get("id", ""), "threadId": sent.get("threadId", "")}


def last_ai_message(messages: list[BaseMessage]) -> AIMessage | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def normalize_tool_name(name: str) -> str:
    return name.strip().lower().replace("_", "")


class MailAgent:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is required in agent/.env")

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.2,
            google_api_key=api_key,
        ).bind_tools([SearchEmails, GetEmailDetails, UpdateDraft, SendEmail])

        self.graph = self._build_graph()

    def _planner_node(self, state: MailAgentState):
        draft = state.get("active_draft", empty_draft())
        system = SystemMessage(
            content=(
                "You are a Gmail co-agent. Plan tool usage before responding. "
                "Use SearchEmails/GetEmailDetails to gather evidence, UpdateDraft to write drafts, "
                "and SendEmail only when the user explicitly asks to send. "
                "When users give natural-language search requests, translate them to effective Gmail query constraints. "
                "Keep draft concise, professional, and aligned with user intent.\n\n"
                f"Current draft JSON: {json.dumps(draft)}\n"
                f"Current search results count: {len(state.get('search_results', []))}"
            )
        )
        response = self.llm.invoke([system, *(state.get("messages") or [])])
        return {"messages": [response]}

    def _route_after_planner(self, state: MailAgentState):
        ai = last_ai_message(state.get("messages") or [])
        if not ai or not ai.tool_calls:
            return END

        tool_names = {normalize_tool_name(call.get("name", "")) for call in ai.tool_calls}
        if "sendemail" in tool_names:
            return "review_node"
        return "action_node"

    def _action_node(self, state: MailAgentState):
        ai = last_ai_message(state.get("messages") or [])
        if not ai:
            return {}

        access_token = state.get("access_token", "")
        if not access_token:
            raise RuntimeError("Missing access token in state")

        tool_messages: list[ToolMessage] = []
        search_results = state.get("search_results", [])
        draft = dict(state.get("active_draft", empty_draft()))

        for call in ai.tool_calls:
            call_name = normalize_tool_name(call.get("name", ""))
            call_args = call.get("args", {}) or {}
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
                        ToolMessage(content=json.dumps(results), tool_call_id=call_id)
                    )
                elif call_name == "getemaildetails":
                    details = get_email_details_impl(
                        access_token=access_token,
                        message_id=str(call_args.get("message_id", "")),
                    )
                    tool_messages.append(
                        ToolMessage(content=json.dumps(details), tool_call_id=call_id)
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
                else:
                    tool_messages.append(
                        ToolMessage(
                            content=f"Tool {call.get('name')} is not handled in action_node.",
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
        }

    def _review_node(self, state: MailAgentState):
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
            messages.append(ToolMessage(content=json.dumps(sent), tool_call_id=send_call_id))
        messages.append(
            AIMessage(content=f"Email sent successfully to {to} with subject '{subject}'.")
        )

        return {
            "messages": messages,
            "requires_review": False,
            "pending_send": None,
            "active_draft": empty_draft(),
        }

    def _build_graph(self):
        graph_builder = StateGraph(MailAgentState)
        graph_builder.add_node("planner_node", self._planner_node)
        graph_builder.add_node("action_node", self._action_node)
        graph_builder.add_node("review_node", self._review_node)
        graph_builder.add_node("send_email_node", self._send_email_node)

        graph_builder.add_edge(START, "planner_node")
        graph_builder.add_conditional_edges("planner_node", self._route_after_planner)
        graph_builder.add_edge("action_node", "planner_node")
        graph_builder.add_edge("review_node", "send_email_node")
        graph_builder.add_edge("send_email_node", END)

        return graph_builder.compile(
            checkpointer=MemorySaver(),
            interrupt_before=["send_email_node"],
        )

FRONTEND_URL = os.getenv("FRONTEND_URL")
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
    role = "assistant"
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, ToolMessage):
        role = "tool"
    elif isinstance(message, SystemMessage):
        role = "system"
    return {
        "role": role,
        "content": message.content,
    }


def serialize_state(snapshot_values: dict[str, Any], interrupted: bool):
    messages = snapshot_values.get("messages", []) or []
    return {
        "messages": [serialize_message(message) for message in messages],
        "active_draft": snapshot_values.get("active_draft", empty_draft()),
        "search_results": snapshot_values.get("search_results", []),
        "requires_review": snapshot_values.get("requires_review", False) or interrupted,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/agent/chat")
def chat(request: ChatRequest):
    thread_id = request.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = agent.graph.get_state(config)
    current_values = snapshot.values if snapshot and snapshot.values else {}

    access_token = request.access_token or current_values.get("access_token")
    if not access_token:
        raise HTTPException(status_code=400, detail="access_token is required for this thread")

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


@app.post("/agent/approve")
def approve(request: ApproveRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    snapshot = agent.graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id")

    if request.access_token and not snapshot.values.get("access_token"):
        agent.graph.invoke({"access_token": request.access_token}, config=config)
        snapshot = agent.graph.get_state(config)

    if not snapshot.next:
        raise HTTPException(status_code=400, detail="Thread is not waiting for approval")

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
