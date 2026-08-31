# Biofloc GPT

A retrieval-augmented decision-support system for biofloc aquaculture
water-quality management. It combines a domain literature corpus (retrieved with
FAISS + a cross-encoder reranker) with a multi-turn diagnostic dialogue,
citation discipline, and an evidence-tier verifier, on top of a configurable LLM
backend.

It runs in two ways:

- **Web portal** — a FastAPI + browser chat interface (`webapp/`).
- **CLI** — a terminal assistant (`rag_assistant.py`) with three modes:
  `startup` (tank / production start-up), `maintenance` (routine operation), and
  `troubleshoot` (diagnostics).

## Architecture

```
User question
   │
   ▼
Embed (BGE-M3 via Ollama) ──► FAISS retrieval ──► cross-encoder rerank
   │                                                     │
   │                                          top passages as context
   ▼                                                     ▼
Diagnostic intake / mode logic ───────────────► LLM backend (answer + citations)
                                                         │
                                                         ▼
                                          citation / evidence-tier verification
```

Core modules: `rag_query.py` (retrieval + rerank), `rag_common.py` (shared
utilities), `rag_startup.py` / `rag_maintenance.py` / `troubleshoot.py` (mode
logic), `llm_backends.py` (backend abstraction), `citation_verifier.py`
(post-processing), `rag_assistant.py` (CLI entry). The web layer lives in
`webapp/` and reuses the same helpers.

## Prerequisites

- **Python 3.11** (a conda environment is recommended).
- **[Ollama](https://ollama.com/)** running locally, with the embedding model
  pulled:
  ```bash
  ollama pull bge-m3
  ```
- **LLM API key(s)** — at least one backend. Copy `.env.example` to `.env` and
  fill in the key(s) you intend to use.
- **Retrieval index + metadata.** The FAISS index (`biofloc_index.faiss`) and
  metadata (`biofloc_metadata.jsonl`) are **not included in this repository**
  (see *Data* below). Place them in the project root before running.

## Install

```bash
pip install -r requirements.txt
```

## Run — web portal

From the project root:

```bash
uvicorn webapp.main:app --reload --port 8000
```

Then open <http://localhost:8000>. First startup takes ~10–30 s while the FAISS
index and reranker load and the Ollama connection is established.

Select the LLM backend with the `LLM_BACKEND` environment variable:

```bash
LLM_BACKEND=claude-sonnet uvicorn webapp.main:app --reload --port 8000
```

Options: `deepseek` (default), `claude-sonnet`, `claude-opus`, `gpt`, `gpt-mini`.

## Run — CLI

```bash
python rag_assistant.py                     # default backend (DeepSeek)
python rag_assistant.py --model claude-sonnet
python rag_assistant.py --mode troubleshoot # skip the menu, go straight to diagnostics
```

## Data

The retrieval corpus comprises previously published, third-party copyrighted
articles and a reference textbook that **cannot be redistributed in full text**.
The FAISS index and metadata are therefore excluded from this repository (and
from version control via `.gitignore`) and must be supplied separately. The list
of source DOIs allows the corpus to be reconstructed by readers with appropriate
access.

## Further documentation

- `webapp/README.md` — web portal internals and API surface.
- `DEPLOYMENT_HF_Spaces.md` — notes on deploying a demo to Hugging Face Spaces.
- `KNOWN_LIMITATIONS.md` — current limitations and scope.

## License

To be determined. A license will be added once finalized.
