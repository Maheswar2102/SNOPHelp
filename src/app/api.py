from collections import deque
from pathlib import Path
import re
from threading import Lock
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from app.config import page_image_path, settings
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


def _source_to_key(source_name: str) -> str:
  base = Path(source_name).stem.lower()
  key = re.sub(r"[^a-z0-9]+", "-", base).strip("-")
  return key or "document"


def _page_image_file(source: str, page: int) -> Path:
  return page_image_path() / _source_to_key(source) / f"page_{page:04d}.png"


def _build_image_references(citations: list["CitationModel"], limit: int = 3) -> list["ImageReferenceModel"]:
  references: list[ImageReferenceModel] = []
  for citation in citations:
    if citation.page is None:
      continue
    if len(references) >= limit:
      break
    image_file = _page_image_file(citation.source, citation.page)
    if not image_file.exists():
      continue
    references.append(
      ImageReferenceModel(
        source=citation.source,
        page=citation.page,
        image_url=f"/media/page-image?source={quote(citation.source)}&page={citation.page}",
      )
    )
  return references


CHAT_HTML = """<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SNOP Cloud Studio Help Agent</title>
<style>
/* ─── Design tokens ─────────────────────────────────────────────────── */
:root {
  --bg:        #f0f4f8;
  --surface:   #ffffff;
  --surface-2: #f8fafc;
  --ink:       #1a2332;
  --ink-2:     #4a5568;
  --muted:     #718096;
  --line:      #e2e8f0;
  --accent:    #0d6efd;
  --accent-h:  #0b5ed7;
  --accent-g:  linear-gradient(135deg,#0d6efd,#6610f2);
  --user-bg:   #dbeafe;
  --user-bd:   #93c5fd;
  --bot-bg:    #f8fafc;
  --bot-bd:    #e2e8f0;
  --err-bg:    #fff1f0;
  --err-bd:    #fca5a5;
  --shadow-sm: 0 2px 8px rgba(0,0,0,.06);
  --shadow-md: 0 8px 32px rgba(0,0,0,.10);
  --shadow-lg: 0 20px 60px rgba(0,0,0,.12);
  --radius:    16px;
  --radius-sm: 10px;
  --sidebar-w: 280px;
  --header-h:  64px;
}
[data-theme="dark"] {
  --bg:        #0f1117;
  --surface:   #1a1d27;
  --surface-2: #21242f;
  --ink:       #e8edf5;
  --ink-2:     #a0aec0;
  --muted:     #718096;
  --line:      #2d3148;
  --user-bg:   #1e3a5f;
  --user-bd:   #2563eb;
  --bot-bg:    #21242f;
  --bot-bd:    #2d3148;
  --err-bg:    #2d1515;
  --err-bd:    #dc2626;
  --shadow-sm: 0 2px 8px rgba(0,0,0,.3);
  --shadow-md: 0 8px 32px rgba(0,0,0,.4);
  --shadow-lg: 0 20px 60px rgba(0,0,0,.5);
}

/* ─── Reset & base ──────────────────────────────────────────────────── */
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{height:100%}
body{
  height:100%;
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif;
  font-size:15px;
  line-height:1.6;
  color:var(--ink);
  background:var(--bg);
  transition:background .25s,color .25s;
  overflow:hidden;
}

/* ─── Layout shell ──────────────────────────────────────────────────── */
.app{display:flex;height:100vh;overflow:hidden}

/* ─── Sidebar ───────────────────────────────────────────────────────── */
.sidebar{
  width:var(--sidebar-w);
  flex-shrink:0;
  background:var(--surface);
  border-right:1px solid var(--line);
  display:flex;
  flex-direction:column;
  transition:transform .3s ease,background .25s;
  z-index:20;
}
.sidebar-head{
  padding:1.1rem 1.25rem 0.9rem;
  border-bottom:1px solid var(--line);
  display:flex;
  align-items:center;
  gap:.75rem;
}
.logo-icon{
  width:38px;height:38px;
  border-radius:10px;
  background:var(--accent-g);
  display:flex;align-items:center;justify-content:center;
  flex-shrink:0;
  box-shadow:var(--shadow-sm);
}
.logo-icon svg{width:20px;height:20px;fill:none;stroke:#fff;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.brand-name{font-size:.85rem;font-weight:700;color:var(--ink);letter-spacing:.02em}
.brand-sub{font-size:.72rem;color:var(--muted);margin-top:1px}

.sidebar-section{padding:.85rem 1rem .4rem;font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--muted)}

.suggestion{
  margin:.2rem .6rem;
  padding:.6rem .85rem;
  border-radius:var(--radius-sm);
  background:transparent;
  border:1px solid transparent;
  cursor:pointer;
  font-size:.83rem;
  color:var(--ink-2);
  text-align:left;
  transition:background .15s,border-color .15s,color .15s;
  line-height:1.4;
}
.suggestion:hover{background:var(--surface-2);border-color:var(--line);color:var(--ink)}
.suggestion::before{content:"→  ";color:var(--accent);font-size:.75rem}

.sidebar-footer{
  margin-top:auto;
  padding:.9rem 1rem;
  border-top:1px solid var(--line);
  font-size:.75rem;
  color:var(--muted);
  display:flex;
  align-items:center;
  gap:.5rem;
}
.status-dot{
  width:8px;height:8px;border-radius:50%;
  background:#22c55e;
  box-shadow:0 0 6px #22c55e;
  flex-shrink:0;
  animation:pulse-dot 2.5s infinite;
}
@keyframes pulse-dot{0%,100%{opacity:1}50%{opacity:.4}}

/* ─── Main area ─────────────────────────────────────────────────────── */
.main{flex:1;display:flex;flex-direction:column;min-width:0;overflow:hidden}

/* ─── Top bar ───────────────────────────────────────────────────────── */
.topbar{
  height:var(--header-h);
  background:var(--surface);
  border-bottom:1px solid var(--line);
  padding:0 1.5rem;
  display:flex;
  align-items:center;
  justify-content:space-between;
  flex-shrink:0;
  box-shadow:var(--shadow-sm);
  transition:background .25s;
}
.topbar-title{
  font-size:1.05rem;
  font-weight:700;
  color:var(--ink);
  display:flex;align-items:center;gap:.6rem;
}
.topbar-title .badge{
  font-size:.68rem;
  background:var(--accent-g);
  color:#fff;
  padding:.15rem .55rem;
  border-radius:20px;
  font-weight:600;
  letter-spacing:.02em;
}
.topbar-actions{display:flex;align-items:center;gap:.6rem}
.icon-btn{
  width:36px;height:36px;
  border:1px solid var(--line);
  border-radius:var(--radius-sm);
  background:transparent;
  color:var(--ink-2);
  cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:background .15s,color .15s,border-color .15s;
  flex-shrink:0;
}
.icon-btn:hover{background:var(--surface-2);color:var(--ink);border-color:var(--accent)}
.icon-btn svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}

/* ─── Chat viewport ─────────────────────────────────────────────────── */
.chat-viewport{
  flex:1;
  overflow-y:auto;
  padding:1.5rem 2rem;
  display:flex;
  flex-direction:column;
  gap:1.25rem;
  scroll-behavior:smooth;
}
.chat-viewport::-webkit-scrollbar{width:5px}
.chat-viewport::-webkit-scrollbar-thumb{background:var(--line);border-radius:3px}
.chat-viewport::-webkit-scrollbar-track{background:transparent}

/* ─── Welcome card ──────────────────────────────────────────────────── */
.welcome-card{
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:var(--radius);
  padding:2rem;
  text-align:center;
  box-shadow:var(--shadow-sm);
  max-width:560px;
  margin:auto;
  animation:fade-up .45s ease both;
}
.welcome-icon{
  width:56px;height:56px;
  border-radius:14px;
  background:var(--accent-g);
  display:flex;align-items:center;justify-content:center;
  margin:0 auto 1rem;
}
.welcome-icon svg{width:28px;height:28px;fill:none;stroke:#fff;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.welcome-card h2{font-size:1.2rem;font-weight:700;margin-bottom:.5rem}
.welcome-card p{color:var(--ink-2);font-size:.9rem;line-height:1.6}
.welcome-chips{display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;margin-top:1.1rem}
.chip{
  padding:.35rem .85rem;
  border-radius:20px;
  border:1px solid var(--line);
  background:var(--surface-2);
  font-size:.8rem;
  color:var(--ink-2);
  cursor:pointer;
  transition:background .15s,border-color .15s,color .15s;
}
.chip:hover{background:var(--user-bg);border-color:var(--accent);color:var(--accent)}

/* ─── Message rows ──────────────────────────────────────────────────── */
.msg-row{
  display:flex;
  gap:.75rem;
  animation:fade-up .3s ease both;
  max-width:860px;
}
.msg-row.user-row{flex-direction:row-reverse;align-self:flex-end}
.msg-row.bot-row{align-self:flex-start}

.avatar{
  width:34px;height:34px;border-radius:50%;
  flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
  font-size:.75rem;font-weight:700;
  margin-top:2px;
}
.avatar.user{background:var(--accent-g);color:#fff}
.avatar.bot{
  background:var(--surface-2);
  border:1px solid var(--line);
  color:var(--muted);
}
.avatar svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}

.msg-body{display:flex;flex-direction:column;gap:.3rem;max-width:min(720px,85%)}
.msg-meta{
  display:flex;align-items:center;gap:.6rem;
  font-size:.73rem;color:var(--muted);
  padding:0 .1rem;
}
.user-row .msg-meta{flex-direction:row-reverse}

.bubble{
  padding:.85rem 1.05rem;
  border-radius:var(--radius);
  line-height:1.65;
  border:1px solid transparent;
  position:relative;
  word-break:break-word;
}
.user-row .bubble{
  background:var(--user-bg);
  border-color:var(--user-bd);
  border-bottom-right-radius:4px;
}
.bot-row .bubble{
  background:var(--bot-bg);
  border-color:var(--bot-bd);
  border-bottom-left-radius:4px;
}
.bubble.error{background:var(--err-bg);border-color:var(--err-bd)}

/* inline markdown */
.bubble p{margin:.4rem 0}
.bubble p:first-child{margin-top:0}
.bubble p:last-child{margin-bottom:0}
.bubble strong{font-weight:700}
.bubble em{font-style:italic}
.bubble code{
  background:rgba(0,0,0,.06);
  border-radius:4px;
  padding:.1em .35em;
  font-family:"Cascadia Code","Fira Code",monospace;
  font-size:.88em;
}
[data-theme="dark"] .bubble code{background:rgba(255,255,255,.1)}
.bubble pre{
  background:rgba(0,0,0,.05);
  border:1px solid var(--line);
  border-radius:var(--radius-sm);
  padding:.75rem 1rem;
  overflow-x:auto;
  font-family:"Cascadia Code","Fira Code",monospace;
  font-size:.85em;
  margin:.5rem 0;
  white-space:pre;
}
[data-theme="dark"] .bubble pre{background:rgba(255,255,255,.05)}
.bubble ul,.bubble ol{padding-left:1.4rem;margin:.4rem 0}
.bubble li{margin:.2rem 0}

/* copy + bubble actions */
.bubble-actions{
  position:absolute;
  top:.5rem;right:.6rem;
  display:none;
  gap:.3rem;
}
.bubble:hover .bubble-actions{display:flex}
.copy-btn{
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:6px;
  padding:.2rem .45rem;
  font-size:.7rem;
  color:var(--muted);
  cursor:pointer;
  transition:color .15s,background .15s;
}
.copy-btn:hover{color:var(--accent);background:var(--surface-2)}

/* citations */
.citations{
  display:flex;flex-wrap:wrap;
  gap:.4rem;
  margin-top:.7rem;
  padding-top:.65rem;
  border-top:1px dashed var(--line);
}
.cite-label{
  font-size:.72rem;
  color:var(--muted);
  align-self:center;
  flex-basis:100%;
  margin-bottom:.15rem;
}
.cite-pill{
  display:inline-flex;align-items:center;gap:.3rem;
  background:var(--surface-2);
  border:1px solid var(--line);
  border-radius:20px;
  padding:.22rem .7rem;
  font-size:.75rem;
  color:var(--ink-2);
  transition:border-color .15s,color .15s,background .15s;
}
.cite-pill:hover{border-color:var(--accent);color:var(--accent);background:var(--user-bg)}
.cite-pill svg{width:11px;height:11px;flex-shrink:0;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}

.image-gallery{
  margin-top:.7rem;
  padding-top:.65rem;
  border-top:1px dashed var(--line);
  display:grid;
  grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
  gap:.55rem;
}
.image-card{
  border:1px solid var(--line);
  border-radius:10px;
  overflow:hidden;
  background:var(--surface);
}
.image-card img{
  width:100%;
  height:95px;
  object-fit:cover;
  display:block;
  background:var(--surface-2);
}
.image-caption{
  font-size:.7rem;
  color:var(--muted);
  padding:.35rem .45rem;
  border-top:1px solid var(--line);
}

.answer-layout{display:grid;gap:.55rem}
.answer-section{display:grid;gap:.28rem}
.answer-title{
  font-size:.7rem;
  text-transform:uppercase;
  letter-spacing:.08em;
  color:var(--muted);
  font-weight:700;
}
.answer-text{font-size:.9rem;line-height:1.6}
.step-list{margin:0;padding-left:1.1rem}
.step-list li{margin:.2rem 0;font-size:.88rem}
.followup-actions{
  margin-top:.65rem;
  padding-top:.6rem;
  border-top:1px dashed var(--line);
  display:flex;
  flex-wrap:wrap;
  gap:.4rem;
}
.followup-chip{
  border:1px solid var(--line);
  background:var(--surface-2);
  color:var(--ink-2);
  border-radius:999px;
  font-size:.72rem;
  padding:.22rem .62rem;
  cursor:pointer;
}
.followup-chip:hover{border-color:var(--accent);color:var(--accent)}

/* ─── Thinking dots ─────────────────────────────────────────────────── */
.thinking-row{display:flex;gap:.75rem;animation:fade-up .3s ease both}
.thinking-bubble{
  padding:.85rem 1.1rem;
  background:var(--bot-bg);
  border:1px solid var(--bot-bd);
  border-radius:var(--radius);
  border-bottom-left-radius:4px;
  display:flex;align-items:center;gap:5px;
}
.dot{
  width:8px;height:8px;border-radius:50%;
  background:var(--accent);
  animation:bounce 1.3s infinite ease-in-out;
}
.dot:nth-child(2){animation-delay:.2s}
.dot:nth-child(3){animation-delay:.4s}
@keyframes bounce{0%,80%,100%{transform:scale(.55);opacity:.35}40%{transform:scale(1);opacity:1}}

/* ─── Composer ──────────────────────────────────────────────────────── */
.composer-wrap{
  background:var(--surface);
  border-top:1px solid var(--line);
  padding:1rem 1.5rem 1.1rem;
  transition:background .25s;
}
.composer-inner{
  max-width:860px;
  margin:0 auto;
  display:flex;
  gap:.75rem;
  align-items:flex-end;
}
.textarea-wrap{
  flex:1;position:relative;
}
.mode-toggle{
  max-width:860px;
  margin:.55rem auto 0;
  display:flex;
  gap:.4rem;
}
.mode-btn{
  border:1px solid var(--line);
  background:var(--surface-2);
  color:var(--ink-2);
  border-radius:999px;
  padding:.28rem .75rem;
  font-size:.72rem;
  cursor:pointer;
  transition:all .15s ease;
}
.mode-btn:hover{border-color:var(--accent);color:var(--ink)}
.mode-btn.active{background:var(--accent);border-color:var(--accent);color:#fff}
textarea{
  width:100%;
  resize:none;
  min-height:52px;
  max-height:180px;
  overflow-y:auto;
  border:1.5px solid var(--line);
  border-radius:var(--radius);
  padding:.75rem 3rem .75rem 1rem;
  font:inherit;
  font-size:.93rem;
  color:var(--ink);
  background:var(--surface-2);
  outline:none;
  transition:border-color .2s,box-shadow .2s,background .25s,color .25s;
  line-height:1.5;
}
textarea::placeholder{color:var(--muted)}
textarea:focus{
  border-color:var(--accent);
  box-shadow:0 0 0 3px rgba(13,110,253,.12);
}
.char-count{
  position:absolute;
  bottom:.55rem;right:.75rem;
  font-size:.7rem;
  color:var(--muted);
  pointer-events:none;
  transition:color .2s;
}
.char-count.warn{color:#f59e0b}
.char-count.over{color:#ef4444}

.send-btn{
  border:0;
  border-radius:var(--radius);
  width:52px;height:52px;
  background:var(--accent-g);
  color:#fff;
  cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  flex-shrink:0;
  box-shadow:var(--shadow-sm);
  transition:opacity .2s,transform .15s,box-shadow .15s;
}
.send-btn svg{width:20px;height:20px;fill:none;stroke:#fff;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.send-btn:hover:not(:disabled){box-shadow:var(--shadow-md);transform:translateY(-1px);opacity:.9}
.send-btn:disabled{opacity:.5;cursor:not-allowed;transform:none}

.composer-hint{
  max-width:860px;
  margin:.45rem auto 0;
  font-size:.73rem;
  color:var(--muted);
}

/* ─── Toast ─────────────────────────────────────────────────────────── */
.toast-container{
  position:fixed;top:1rem;right:1rem;
  display:flex;flex-direction:column;gap:.5rem;
  z-index:1000;pointer-events:none;
}
.toast{
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:var(--radius-sm);
  padding:.6rem 1rem;
  font-size:.83rem;
  color:var(--ink);
  box-shadow:var(--shadow-md);
  animation:toast-in .3s ease both;
  pointer-events:all;
  display:flex;align-items:center;gap:.5rem;
  max-width:300px;
}
.toast.success{border-color:#22c55e;background:rgba(34,197,94,.08)}
.toast.error{border-color:#ef4444;background:rgba(239,68,68,.08)}
@keyframes toast-in{from{transform:translateX(110%);opacity:0}to{transform:none;opacity:1}}
@keyframes toast-out{from{transform:none;opacity:1}to{transform:translateX(110%);opacity:0}}

/* ─── Animations ────────────────────────────────────────────────────── */
@keyframes fade-up{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}

/* ─── Sidebar toggle (mobile) ───────────────────────────────────────── */
.sidebar-toggle{display:none}

/* ─── Responsive ────────────────────────────────────────────────────── */
@media(max-width:768px){
  .sidebar{
    position:fixed;left:0;top:0;bottom:0;
    transform:translateX(-100%);
    box-shadow:var(--shadow-lg);
  }
  .sidebar.open{transform:none}
  .sidebar-toggle{display:flex}
  .chat-viewport{padding:1rem}
  .composer-wrap{padding:.75rem 1rem .85rem}
  .composer-inner{gap:.5rem}
  .msg-body{max-width:95%}
}
</style>
</head>
<body>

<div class="app">

  <!-- ═══ Sidebar ══════════════════════════════════════════════════════ -->
  <aside class="sidebar" id="sidebar">
    <div class="sidebar-head">
      <div class="logo-icon">
        <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
      </div>
      <div>
        <div class="brand-name">SNOP Help Agent</div>
        <div class="brand-sub">Cloud Studio AI Assistant</div>
      </div>
    </div>

    <div class="sidebar-section">Suggested Questions</div>
    <button class="suggestion" type="button" data-q="What are the main features of SNOP Cloud Studio?">What are the main features?</button>
    <button class="suggestion" type="button" data-q="How do I get started with SNOP Cloud Studio?">How do I get started?</button>
    <button class="suggestion" type="button" data-q="How does the demand planning module work?">How does demand planning work?</button>
    <button class="suggestion" type="button" data-q="What integrations are supported?">What integrations are supported?</button>
    <button class="suggestion" type="button" data-q="How do I configure user roles and permissions?">User roles and permissions</button>
    <button class="suggestion" type="button" data-q="What are common troubleshooting steps?">Common troubleshooting steps</button>
    <button class="suggestion" type="button" data-q="How do I export or generate reports?">Export and generate reports</button>
    <button class="suggestion" type="button" data-q="What are the system requirements?">System requirements</button>

    <div class="sidebar-footer">
      <div class="status-dot" id="statusDot"></div>
      <span id="sidebarStatus">Ready</span>
    </div>
  </aside>

  <!-- ═══ Main ══════════════════════════════════════════════════════════ -->
  <div class="main">

    <!-- Top bar -->
    <div class="topbar">
      <div class="topbar-title">
        <button class="icon-btn sidebar-toggle" id="sidebarToggle" title="Toggle sidebar" aria-label="Toggle sidebar">
          <svg viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
        </button>
        SNOP Cloud Studio
        <span class="badge">AI Help</span>
      </div>
      <div class="topbar-actions">
        <button class="icon-btn" id="clearBtn" title="Clear conversation" aria-label="Clear conversation">
          <svg viewBox="0 0 24 24"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 .49-4.95"/></svg>
        </button>
        <button class="icon-btn" id="themeBtn" title="Toggle dark mode" aria-label="Toggle dark mode">
          <svg id="themeIcon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
        </button>
      </div>
    </div>

    <!-- Chat -->
    <div class="chat-viewport" id="chat">
      <div class="welcome-card" id="welcomeCard">
        <div class="welcome-icon">
          <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        </div>
        <h2>Ask your Help Document</h2>
        <p>I can answer questions grounded in your ingested PDF documents. Try one of the examples below or type your own question.</p>
        <div class="welcome-chips">
          <button class="chip" type="button" data-q="What are the main features of SNOP Cloud Studio?">Main features</button>
          <button class="chip" type="button" data-q="How do I get started?">Getting started</button>
          <button class="chip" type="button" data-q="How does demand planning work?">Demand planning</button>
          <button class="chip" type="button" data-q="What integrations are available?">Integrations</button>
        </div>
      </div>
    </div>

    <!-- Composer -->
    <div class="composer-wrap">
      <form class="composer-inner" id="composer">
        <div class="textarea-wrap">
          <textarea id="question" placeholder="Ask anything from the help document…" rows="1" maxlength="2000" required></textarea>
          <span class="char-count" id="charCount">0 / 2000</span>
        </div>
        <button class="send-btn" id="sendBtn" type="submit" title="Send (Enter)" aria-label="Send message">
          <svg viewBox="0 0 24 24"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
        </button>
      </form>
      <div class="mode-toggle" id="modeToggle">
        <button class="mode-btn active" type="button" data-style="quick">Quick</button>
        <button class="mode-btn" type="button" data-style="detailed">Detailed</button>
      </div>
      <div class="composer-hint">Press <kbd>Enter</kbd> to send · <kbd>Shift + Enter</kbd> for new line · Ask "in detail" for a deeper explanation</div>
    </div>

  </div><!-- /main -->
</div><!-- /app -->

<!-- Toast container -->
<div class="toast-container" id="toastContainer"></div>

<script>
const SESSION_KEY = "snop-help-agent-session";
const THEME_KEY = "snop-theme";

const chatEl = document.getElementById("chat");
const form = document.getElementById("composer");
const input = document.getElementById("question");
const sendBtn = document.getElementById("sendBtn");
const clearBtn = document.getElementById("clearBtn");
const themeBtn = document.getElementById("themeBtn");
const themeIcon = document.getElementById("themeIcon");
const charCount = document.getElementById("charCount");
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const sidebarStatus = document.getElementById("sidebarStatus");
const statusDot = document.getElementById("statusDot");
const welcomeCard = document.getElementById("welcomeCard");
const modeToggle = document.getElementById("modeToggle");

let isSubmitting = false;
let responseStyle = "quick";
let sessionId = localStorage.getItem(SESSION_KEY);
if (!sessionId) {
  sessionId = (window.crypto && crypto.randomUUID)
    ? crypto.randomUUID()
    : "sid-" + Date.now() + "-" + Math.floor(Math.random() * 1000000);
  localStorage.setItem(SESSION_KEY, sessionId);
}

function showToast(message, type) {
  const host = document.getElementById("toastContainer");
  if (!host) {
    return;
  }
  const toast = document.createElement("div");
  toast.className = "toast " + (type || "success");
  toast.textContent = message;
  host.appendChild(toast);
  setTimeout(() => {
    toast.style.animation = "toast-out .3s ease both";
    toast.addEventListener("animationend", () => toast.remove());
  }, 2200);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_KEY, theme);
  if (themeIcon) {
    themeIcon.innerHTML = theme === "dark"
      ? '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>'
      : '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
  }
}

function autoResize() {
  if (!input) {
    return;
  }
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 180) + "px";
  if (charCount) {
    const len = input.value.length;
    charCount.textContent = len + " / 2000";
    charCount.classList.toggle("warn", len > 1700);
    charCount.classList.toggle("over", len > 1950);
  }
}

function setBusy(busy) {
  if (sendBtn) {
    sendBtn.disabled = busy;
  }
  if (input) {
    input.disabled = busy;
  }
  if (sidebarStatus) {
    sidebarStatus.textContent = busy ? "Thinking..." : "Ready";
  }
  if (statusDot) {
    statusDot.style.background = busy ? "#f59e0b" : "#22c55e";
    statusDot.style.boxShadow = busy ? "0 0 6px #f59e0b" : "0 0 6px #22c55e";
  }
}

function timeNow() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function setResponseStyle(style) {
  responseStyle = style === "detailed" ? "detailed" : "quick";
  if (!modeToggle) {
    return;
  }
  modeToggle.querySelectorAll(".mode-btn").forEach((btn) => {
    const isActive = btn.getAttribute("data-style") === responseStyle;
    btn.classList.toggle("active", isActive);
  });
}

function buildAnswerSections(text) {
  const cleaned = String(text || "").trim();
  const lines = cleaned.split(/\\n+/).map((line) => line.trim()).filter(Boolean);
  const bulletRegex = /^([-*]|\\d+\\.)\\s+(.*)$/;

  const steps = [];
  lines.forEach((line) => {
    const match = line.match(bulletRegex);
    if (match && match[2]) {
      steps.push(match[2].trim());
    }
  });

  let summary = "";
  if (steps.length >= 2) {
    summary = lines.find((line) => !bulletRegex.test(line)) || steps[0];
  } else {
    const sentences = cleaned.split(/(?<=[.!?])\\s+/).map((s) => s.trim()).filter(Boolean);
    summary = sentences.slice(0, 2).join(" ") || cleaned;
  }

  return {
    summary: summary.trim(),
    steps: steps.slice(0, 5),
  };
}

function addMessage(role, text, citations, images) {
  if (welcomeCard) {
    welcomeCard.style.display = "none";
  }

  const row = document.createElement("div");
  row.className = "msg-row " + role + "-row";

  const avatar = document.createElement("div");
  avatar.className = "avatar " + role;
  avatar.textContent = role === "bot" ? "AI" : "You";

  const body = document.createElement("div");
  body.className = "msg-body";

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = (role === "bot" ? "SNOP Help Agent" : "You") + " • " + timeNow();

  const bubble = document.createElement("div");
  bubble.className = "bubble" + (String(text).startsWith("Error:") ? " error" : "");

  if (role === "bot" && !String(text).startsWith("Error:")) {
    const sections = buildAnswerSections(text);
    const layout = document.createElement("div");
    layout.className = "answer-layout";

    const summarySection = document.createElement("div");
    summarySection.className = "answer-section";
    const summaryTitle = document.createElement("div");
    summaryTitle.className = "answer-title";
    summaryTitle.textContent = "Summary";
    const summaryText = document.createElement("div");
    summaryText.className = "answer-text";
    summaryText.textContent = sections.summary;
    summarySection.appendChild(summaryTitle);
    summarySection.appendChild(summaryText);
    layout.appendChild(summarySection);

    if (sections.steps.length > 1) {
      const stepsSection = document.createElement("div");
      stepsSection.className = "answer-section";
      const stepsTitle = document.createElement("div");
      stepsTitle.className = "answer-title";
      stepsTitle.textContent = "Key Steps";
      const list = document.createElement("ul");
      list.className = "step-list";
      sections.steps.forEach((step) => {
        const item = document.createElement("li");
        item.textContent = step;
        list.appendChild(item);
      });
      stepsSection.appendChild(stepsTitle);
      stepsSection.appendChild(list);
      layout.appendChild(stepsSection);
    }

    bubble.appendChild(layout);
  } else {
    bubble.textContent = text;
  }

  if (role === "bot" && Array.isArray(citations) && citations.length > 0) {
    const citeWrap = document.createElement("div");
    citeWrap.className = "citations";
    const label = document.createElement("div");
    label.className = "cite-label";
    label.textContent = "Sources";
    citeWrap.appendChild(label);
    citations.forEach((c) => {
      const pill = document.createElement("span");
      pill.className = "cite-pill";
      const src = c && c.source ? c.source : "unknown";
      const pg = c && c.page ? " p." + c.page : "";
      pill.textContent = src + pg;
      citeWrap.appendChild(pill);
    });
    bubble.appendChild(citeWrap);
  }

  if (role === "bot" && Array.isArray(images) && images.length > 0) {
    const gallery = document.createElement("div");
    gallery.className = "image-gallery";
    images.forEach((imgRef) => {
      if (!imgRef || !imgRef.image_url) {
        return;
      }
      const card = document.createElement("a");
      card.className = "image-card";
      card.href = imgRef.image_url;
      card.target = "_blank";
      card.rel = "noopener noreferrer";

      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = imgRef.image_url;
      img.alt = "Referenced page image";

      const caption = document.createElement("div");
      caption.className = "image-caption";
      const src = imgRef.source ? imgRef.source : "source";
      const pg = imgRef.page ? "p." + imgRef.page : "page";
      caption.textContent = src + " " + pg;

      card.appendChild(img);
      card.appendChild(caption);
      gallery.appendChild(card);
    });
    bubble.appendChild(gallery);
  }

  if (role === "bot" && !String(text).startsWith("Error:")) {
    const actions = document.createElement("div");
    actions.className = "followup-actions";

    const actionButtons = [
      { label: "Explain Simply", question: "Can you explain this in simple terms?", style: "quick" },
      { label: "Show Steps", question: "Can you provide step-by-step instructions for this?", style: "detailed" },
      { label: "More Detail", question: "Can you explain this in detail?", style: "detailed" },
    ];

    actionButtons.forEach((action) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "followup-chip";
      btn.textContent = action.label;
      btn.addEventListener("click", () => submitQuestion(action.question, action.style));
      actions.appendChild(btn);
    });
    bubble.appendChild(actions);
  }

  body.appendChild(meta);
  body.appendChild(bubble);
  row.appendChild(avatar);
  row.appendChild(body);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function addThinking() {
  const row = document.createElement("div");
  row.className = "thinking-row";
  const avatar = document.createElement("div");
  avatar.className = "avatar bot";
  avatar.textContent = "AI";
  const bubble = document.createElement("div");
  bubble.className = "thinking-bubble";
  bubble.innerHTML = '<div class="dot"></div><div class="dot"></div><div class="dot"></div>';
  row.appendChild(avatar);
  row.appendChild(bubble);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  return row;
}

async function askQuestion(question, style) {
  const response = await fetch("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: sessionId, response_style: style }),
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
    } catch (_e) {
      message = "Request failed";
    }
    throw new Error(message);
  }

  return response.json();
}

async function submitQuestion(questionText, styleOverride) {
  if (isSubmitting) {
    return;
  }
  const question = (questionText != null ? questionText : input.value).trim();
  const styleToUse = styleOverride || responseStyle;
  if (!question) {
    return;
  }

  isSubmitting = true;
  setBusy(true);
  input.value = "";
  autoResize();
  addMessage("user", question, [], []);
  const thinking = addThinking();

  try {
    const data = await askQuestion(question, styleToUse);
    thinking.remove();
    addMessage(
      "bot",
      data.answer || "That appears to be outside my documentation scope.",
      data.citations || [],
      data.image_references || []
    );
  } catch (err) {
    thinking.remove();
    const msg = err && err.message ? err.message : "Request failed";
    addMessage("bot", "Error: " + msg, [], []);
    showToast(msg, "error");
  } finally {
    setBusy(false);
    isSubmitting = false;
    input.focus();
  }
}

if (themeBtn) {
  applyTheme(localStorage.getItem(THEME_KEY) || "light");
  themeBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

if (sidebarToggle && sidebar) {
  sidebarToggle.addEventListener("click", () => sidebar.classList.toggle("open"));
}

if (input) {
  input.addEventListener("input", autoResize);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion();
    }
  });
  autoResize();
  input.focus();
}

if (form) {
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion();
  });
}

if (modeToggle) {
  modeToggle.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const style = btn.getAttribute("data-style") || "quick";
      setResponseStyle(style);
    });
  });
  setResponseStyle("quick");
}

document.querySelectorAll(".suggestion[data-q], .chip[data-q]").forEach((btn) => {
  btn.addEventListener("click", (event) => {
    event.preventDefault();
    const q = btn.getAttribute("data-q");
    if (q) {
      submitQuestion(q);
    }
  });
});

if (clearBtn) {
  clearBtn.addEventListener("click", () => {
    chatEl.innerHTML = "";
    if (welcomeCard) {
      chatEl.appendChild(welcomeCard);
      welcomeCard.style.display = "";
    }
    localStorage.removeItem(SESSION_KEY);
    sessionId = (window.crypto && crypto.randomUUID)
      ? crypto.randomUUID()
      : "sid-" + Date.now() + "-" + Math.floor(Math.random() * 1000000);
    localStorage.setItem(SESSION_KEY, sessionId);
    setBusy(false);
    isSubmitting = false;
    showToast("Conversation cleared", "success");
    input.focus();
  });
}
</script>
</body>
</html>
"""


class AskRequest(BaseModel):
    # User question payload accepted by POST /ask.
    question: str = Field(min_length=2, max_length=2000)
    # Optional chat session id used to track recent turns for follow-up questions.
    session_id: str | None = Field(default=None, min_length=3, max_length=200)
    # Optional answer style selected in UI.
    response_style: Literal["quick", "detailed"] | None = None


class CitationModel(BaseModel):
    # Citation metadata returned with grounded answers.
    source: str
    page: int | None = None


class ImageReferenceModel(BaseModel):
    # Page-level visual references related to the grounded citation pages.
    source: str
    page: int
    image_url: str


class AskResponse(BaseModel):
    # Standard response envelope for chat/API consumers.
    answer: str
    citations: list[CitationModel]
    image_references: list[ImageReferenceModel] = Field(default_factory=list)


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


@app.get("/chat")
def chat() -> str:
    # Returns the in-browser chat UI page without caching stale inline JS/CSS.
    return HTMLResponse(
        content=CHAT_HTML,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/health")
def health() -> dict:
    # Health probe used for readiness checks.
    return {"status": "ok"}


@app.get("/media/page-image")
def page_image(source: str = Query(..., min_length=1), page: int = Query(..., ge=1, le=10000)):
    image_file = _page_image_file(source, page)
    if not image_file.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path=str(image_file), media_type="image/png")


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        # Build service per request so configuration changes are picked up safely.
        service = RagService()
        history = _get_session_history(payload.session_id)
        result = service.ask(
            payload.question,
            history=history,
            response_style=payload.response_style,
        )
        _append_session_turn(payload.session_id, payload.question, result.answer)
        return AskResponse(
            answer=result.answer,
            citations=[CitationModel(source=c.source, page=c.page) for c in result.citations],
            image_references=_build_image_references(
                [CitationModel(source=c.source, page=c.page) for c in result.citations]
            ),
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
