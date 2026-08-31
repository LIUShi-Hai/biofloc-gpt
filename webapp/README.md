# Biofloc RAG — Web Portal (Phase A)

Local FastAPI prototype that wraps the three-regime CLI assistant
(`rag_assistant.py`) behind an HTTP/browser interface.

**Status:** Phase A — single laptop, in-memory sessions, no auth, no
rate limiting. Persistence (SQLite), rate limiting, and deployment come
in Phases B–F. See `../WEB_PORTAL_ARCHITECTURE.md`.

## What lives where

```
webapp/
  __init__.py
  main.py          FastAPI app + endpoints + in-memory session store
  handlers.py      Per-turn dispatch for startup / maintenance / troubleshoot
                   (reimplements the CLI's per-turn logic using the pure
                   helpers exported by rag_startup.py, troubleshoot.py,
                   and rag_maintenance.py — the originals are NOT modified)
  static/
    index.html     Plain HTML/CSS/JS chat UI (no build step)
  README.md        This file
```

The originals — `rag_assistant.py`, `rag_maintenance.py`, `rag_startup.py`,
`troubleshoot.py`, `rag_common.py`, `rag_concepts.py`, `rag_query.py`,
`llm_backends.py` — are unchanged. The web layer imports from them.

## Prerequisites

1. The Phase 1 conda environment must be installed and activated (the one
   you use to run `python rag_assistant.py`).
2. **Ollama** is running and the `bge-m3` model is pulled (the embedder).
3. Your `.env` is in place at `../` with `DEEPSEEK_API_KEY` (or whichever
   backend you pin).
4. The FAISS index and metadata files exist at `../biofloc_index.faiss` and
   `../biofloc_metadata.jsonl`.
5. Extra packages for the web layer:

   ```bash
   pip install fastapi "uvicorn[standard]" pydantic
   ```

## Recommended: run under Linux / WSL2

All data paths are resolved relative to the module location
(`../rag_query.py` computes `RAG_DIR = os.path.dirname(__file__)`), so the
code is portable. In practice, run it under the same Linux/WSL2 environment
that hosts the conda environment and the local Ollama server used for
embeddings.

## Running the server

From the project root:

```bash
# Default backend: deepseek (see llm_backends.py)
uvicorn webapp.main:app --reload --port 8000

# Or pin a different backend:
LLM_BACKEND=claude-sonnet uvicorn webapp.main:app --reload --port 8000
```

Then open <http://localhost:8000> in your browser.

Startup takes 10–30 seconds because `rag_query.py` eagerly loads the FAISS
index (~120 MB), the BGE reranker (~500 MB), and connects to Ollama at
import time. Subsequent requests are fast — that load happens once per
process.

## Environment variables

| Variable      | Default      | Meaning                                          |
|---------------|--------------|--------------------------------------------------|
| `LLM_BACKEND` | `deepseek`   | Pinned LLM. One of: `deepseek`, `claude-sonnet`, `claude-opus`, `gpt`, `gpt-mini`. |

No model selector is exposed in the UI by design — cost control relies on
pinning to a single configured backend.

## API surface

| Method | Path          | Purpose                                                |
|--------|---------------|--------------------------------------------------------|
| GET    | `/`           | Serves the chat UI                                     |
| GET    | `/modes`      | Lists the three regimes + the active backend name      |
| GET    | `/greeting?mode=…` | Returns the greeting text for one mode            |
| POST   | `/chat`       | Body: `{session_id?, mode, message, urgent?}`. Returns `{session_id, mode, reply, tier?, phase?, sources[]}` |
| POST   | `/reset`      | Body: `{session_id}`. Drops the in-memory session.     |
| GET    | `/static/*`   | Frontend assets                                        |
| GET    | `/docs`       | Auto-generated FastAPI Swagger UI                      |

The `urgent` field is only honored in `troubleshoot` mode (equivalent of
the CLI `/urgent` flag). Setting the request `mode` to something
different from the session's stored mode causes the session to reset and
a fresh one to be allocated — this matches the CLI's `/mode <name>`
behavior of starting a new session on mode switch.

## Test plan for Phase A

End-to-end smoke tests, run in the browser at <http://localhost:8000>:

1. **Startup mode**
   - Pick "Startup"
   - Say "I want to set up a 50 m³ vannamei BFT system"
   - Answer the assistant's intake questions, then reply "yes" when it
     announces `[INTAKE COMPLETE - awaiting confirmation]`
   - Verify the response shows a tier banner (STRONG/MODERATE/etc.) and
     the sources panel lists up to 5 retrieved chunks with DOIs.

2. **Maintenance mode**
   - Switch the dropdown to "Day-to-day maintenance" (this resets the
     conversation and shows the maintenance greeting)
   - First message:
     `50 m3 vannamei BFT, day 38, TAN 0.8, NO2 0.3, pH 7.6, alkalinity 130 mg/L, floc volume 18 mL/L, feed 4.2 kg/day`
   - The assistant should echo back the captured state and ask you to
     confirm. Reply `yes`.
   - Follow-up: `should I add more carbon source today?`
   - Expect a tier-classified response.

3. **Troubleshoot mode**
   - Switch dropdown to "Troubleshooting"
   - Describe a problem: `my floc is turning black and I smell sulfur`
   - Answer the intake questions; reply "yes" at intake-complete
   - Expect a differential-diagnosis response with sources.
   - Optionally: tick the "urgent" checkbox before the first message and
     verify emergency mode triggers immediately without intake.

4. **Reset**
   - Click "Reset conversation" mid-thread; verify the conversation
     clears and the greeting is re-shown.

If a request fails with a server-side exception, the UI shows the
exception text rather than hanging — check the uvicorn console for the
full traceback.

## Known Phase A limitations

- **In-memory sessions.** Any restart of `uvicorn` (including `--reload`
  picking up a code change) drops all conversations. Phase B fixes this
  with SQLite.
- **No rate limiting.** Phase C.
- **No auth.** Phase A is for laptop-localhost use only — do not expose
  this directly to the public internet.
- **One LLM at a time, pinned by env var.** Phase A intentionally hides
  the model selector for cost control.
- **Concurrency is serial inside retrieval.** FAISS retrieval and the
  reranker are CPU-bound and block the event loop. Two simultaneous
  requests serialize. Fine for low-concurrency use; can be addressed with
  async wrappers or a separate retrieval worker if needed.
- **Source previews are unavailable in Maintenance mode for now.** The
  `answer_operational_question()` helper inside `rag_maintenance.py`
  retrieves chunks internally but doesn't return them, so the web
  response has no `sources` list for maintenance turns. Fixable in
  Phase 1.5 by exposing the chunks.
- **Path coupling.** As noted above, `rag_query.py` hardcodes a WSL
  path. Run under WSL2.
