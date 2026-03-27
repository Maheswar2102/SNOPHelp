from collections import deque
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.rag import (
    RagAuthenticationError,
    RagConfigurationError,
    RagKnowledgeBaseEmptyError,
    RagService,
)


# FastAPI entrypoint used by both browser UI and JSON API clients.
app = FastAPI(title="PDF Help Agent API", version="1.0.0")


# In-memory per-session conversation history used for follow-up question resolution.
_session_histories: dict[str, deque[tuple[str, str]]] = {}
_session_lock = Lock()


CHAT_HTML = """<!doctype html>
<html lang="en">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>PDF Help Agent Chat</title>
        <style>
            :root {
                --bg: #f4f6ef;
                --card: #ffffff;
                --ink: #1e2a20;
                --muted: #526253;
                --accent: #1f7a5b;
                --accent-2: #2f5d9a;
                --line: #dbe4d8;
            }

            * {
                box-sizing: border-box;
            }

            body {
                margin: 0;
                font-family: "Segoe UI", "Trebuchet MS", sans-serif;
                color: var(--ink);
                background:
                    radial-gradient(circle at 10% 10%, #eaf0df 0%, transparent 35%),
                    radial-gradient(circle at 90% 90%, #e8eef8 0%, transparent 40%),
                    var(--bg);
            }

            .shell {
                max-width: 900px;
                margin: 2rem auto;
                padding: 0 1rem;
            }

            .card {
                background: var(--card);
                border: 1px solid var(--line);
                border-radius: 18px;
                overflow: hidden;
                box-shadow: 0 12px 35px rgba(20, 30, 20, 0.08);
            }

            .header {
                padding: 1rem 1.25rem;
                border-bottom: 1px solid var(--line);
                display: flex;
                align-items: center;
                justify-content: space-between;
            }

            .title {
                margin: 0;
                font-size: 1.1rem;
            }

            .sub {
                margin: 0.25rem 0 0;
                color: var(--muted);
                font-size: 0.9rem;
            }

            .chat {
                height: 56vh;
                min-height: 380px;
                overflow-y: auto;
                padding: 1rem;
                display: flex;
                flex-direction: column;
                gap: 0.9rem;
            }

            .bubble {
                max-width: 85%;
                border: 1px solid var(--line);
                border-radius: 14px;
                padding: 0.8rem 0.9rem;
                line-height: 1.5;
                white-space: pre-wrap;
            }

            .user {
                align-self: flex-end;
                background: #e9f8f2;
                border-color: #bfdfd3;
            }

            .bot {
                align-self: flex-start;
                background: #f8fbf7;
            }

            .meta {
                margin-top: 0.6rem;
                padding-top: 0.6rem;
                border-top: 1px dashed #cad6ca;
                color: var(--muted);
                font-size: 0.85rem;
            }

            .composer {
                border-top: 1px solid var(--line);
                padding: 0.8rem;
                display: grid;
                grid-template-columns: 1fr auto;
                gap: 0.7rem;
            }

            textarea {
                width: 100%;
                resize: vertical;
                min-height: 56px;
                max-height: 200px;
                border: 1px solid #c8d4c7;
                border-radius: 12px;
                padding: 0.7rem 0.8rem;
                font: inherit;
                color: var(--ink);
                outline: none;
            }

            textarea:focus {
                border-color: var(--accent);
                box-shadow: 0 0 0 3px rgba(31, 122, 91, 0.12);
            }

            button {
                border: 0;
                border-radius: 12px;
                padding: 0 1rem;
                min-width: 110px;
                font-weight: 600;
                color: #fff;
                background: linear-gradient(140deg, var(--accent), var(--accent-2));
                cursor: pointer;
            }

            button:disabled {
                opacity: 0.7;
                cursor: wait;
            }

            .status {
                margin: 0.6rem 0 0;
                font-size: 0.85rem;
                color: var(--muted);
            }

            .thinking {
                align-self: flex-start;
                background: #f8fbf7;
                border: 1px solid var(--line);
                border-radius: 14px;
                padding: 0.85rem 1.1rem;
                display: flex;
                align-items: center;
                gap: 5px;
            }

            .thinking span {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: var(--accent);
                display: inline-block;
                animation: bounce 1.2s infinite ease-in-out;
            }

            .thinking span:nth-child(2) { animation-delay: 0.2s; }
            .thinking span:nth-child(3) { animation-delay: 0.4s; }

            @keyframes bounce {
                0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
                40%            { transform: scale(1.0); opacity: 1;   }
            }

            @media (max-width: 700px) {
                .chat {
                    height: 60vh;
                }
                .bubble {
                    max-width: 95%;
                }
                .composer {
                    grid-template-columns: 1fr;
                }
                button {
                    min-height: 46px;
                }
            }
        </style>
    </head>
    <body>
        <main class="shell">
            <section class="card">
                <header class="header">
                    <div>
                        <h1 class="title">SNOP Cloud Studio Help Agent</h1>
                        <p class="sub">Ask questions grounded in your ingested document.</p>
                    </div>
                </header>
                <div id="chat" class="chat"></div>
                <form id="composer" class="composer">
                    <textarea id="question" placeholder="Ask anything from the help document..." required></textarea>
                    <button id="send" type="submit">Ask</button>
                </form>
            </section>
            <p id="status" class="status">Ready</p>
        </main>

        <script>
            const chat = document.getElementById("chat");
            const form = document.getElementById("composer");
            const input = document.getElementById("question");
            const sendBtn = document.getElementById("send");
            const status = document.getElementById("status");
            const sessionStorageKey = "pdf-help-agent-session-id";

            // Reuse one stable session id so follow-up questions can use previous turns.
            let sessionId = localStorage.getItem(sessionStorageKey);
            if (!sessionId) {
                sessionId = (window.crypto && crypto.randomUUID)
                    ? crypto.randomUUID()
                    : `sid-${Date.now()}-${Math.floor(Math.random() * 1e6)}`;
                localStorage.setItem(sessionStorageKey, sessionId);
            }

            // Submit on Enter (Shift+Enter inserts a newline)
            input.addEventListener("keydown", (e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    if (!sendBtn.disabled) form.requestSubmit();
                }
            });

            function addBubble(role, text, citations = []) {
                const bubble = document.createElement("div");
                bubble.className = `bubble ${role}`;
                bubble.textContent = text;

                if (role === "bot" && citations.length > 0) {
                    const meta = document.createElement("div");
                    meta.className = "meta";
                    meta.textContent = "Sources: " + citations
                        .map((c) => (c.page ? `${c.source} (page ${c.page})` : c.source))
                        .join(", ");
                    bubble.appendChild(meta);
                }

                chat.appendChild(bubble);
                chat.scrollTop = chat.scrollHeight;
                return bubble;
            }

            function addThinking() {
                const bubble = document.createElement("div");
                bubble.className = "thinking";
                bubble.innerHTML = "<span></span><span></span><span></span>";
                chat.appendChild(bubble);
                chat.scrollTop = chat.scrollHeight;
                return bubble;
            }

            async function askQuestion(question) {
                const response = await fetch("/ask", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ question, session_id: sessionId })
                });

                if (!response.ok) {
                    let message = "Request failed";
                    try {
                        const err = await response.json();
                        if (typeof err.detail === "string") {
                            message = err.detail;
                        } else if (err.detail && typeof err.detail.message === "string") {
                            message = err.detail.message;
                        }
                    } catch {
                        message = "Request failed";
                    }
                    throw new Error(message);
                }

                return response.json();
            }

            form.addEventListener("submit", async (event) => {
                event.preventDefault();
                const question = input.value.trim();
                if (!question) {
                    return;
                }

                addBubble("user", question);
                input.value = "";
                input.focus();
                sendBtn.disabled = true;
                status.textContent = "Thinking...";

                const thinkingBubble = addThinking();

                try {
                    const data = await askQuestion(question);
                    thinkingBubble.remove();
                    addBubble("bot", data.answer || "Not found in document.", data.citations || []);
                    status.textContent = "Ready";
                } catch (error) {
                    thinkingBubble.remove();
                    addBubble("bot", "Error: " + error.message);
                    status.textContent = "Request failed";
                } finally {
                    sendBtn.disabled = false;
                }
            });

            addBubble("bot", "Hello. Ask a question from your ingested PDF help document.");
        </script>
    </body>
</html>
"""


class AskRequest(BaseModel):
    # User question payload accepted by POST /ask.
    question: str = Field(min_length=2, max_length=2000)
    # Optional chat session id used to track recent turns for follow-up questions.
    session_id: str | None = Field(default=None, min_length=3, max_length=200)


class CitationModel(BaseModel):
    # Citation metadata returned with grounded answers.
    source: str
    page: int | None = None


class AskResponse(BaseModel):
    # Standard response envelope for chat/API consumers.
    answer: str
    citations: list[CitationModel]


def _get_session_history(session_id: str | None) -> list[tuple[str, str]]:
    if not session_id:
        return []

    with _session_lock:
        turns = _session_histories.get(session_id)
        if not turns:
            return []
        return list(turns)


def _append_session_turn(session_id: str | None, question: str, answer: str) -> None:
    if not session_id:
        return

    with _session_lock:
        turns = _session_histories.get(session_id)
        if turns is None:
            turns = deque(maxlen=max(1, settings.conversation_history_turns))
            _session_histories[session_id] = turns
        turns.append((question, answer))


@app.get("/")
def root() -> dict:
    # Lightweight service discovery endpoint.
    return {
        "message": "PDF Help Agent API is running",
        "chat": "/chat",
        "docs": "/docs",
        "health": "/health",
        "ask": "/ask",
    }


@app.get("/chat", response_class=HTMLResponse)
def chat() -> str:
    # Returns the in-browser chat UI page.
    return CHAT_HTML


@app.get("/health")
def health() -> dict:
    # Health probe used for readiness checks.
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        # Build service per request so configuration changes are picked up safely.
        service = RagService()
        history = _get_session_history(payload.session_id)
        result = service.ask(payload.question, history=history)
        _append_session_turn(payload.session_id, payload.question, result.answer)
        return AskResponse(
            answer=result.answer,
            citations=[CitationModel(source=c.source, page=c.page) for c in result.citations],
        )
    except ValueError as exc:
        # Settings/validation errors surfaced as user-fixable 400 responses.
        raise HTTPException(
            status_code=400,
            detail={"code": "configuration_error", "message": str(exc)},
        ) from exc
    except RagConfigurationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "configuration_error", "message": str(exc)},
        ) from exc
    except RagKnowledgeBaseEmptyError as exc:
        # Indicates ingest has not run or data store is empty.
        raise HTTPException(
            status_code=400,
            detail={"code": "knowledge_base_empty", "message": str(exc)},
        ) from exc
    except RagAuthenticationError as exc:
        # Provider authentication failures are mapped to HTTP 401.
        raise HTTPException(
            status_code=401,
            detail={"code": "authentication_error", "message": str(exc)},
        ) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc)) from exc
