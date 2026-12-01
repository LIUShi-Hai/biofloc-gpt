# Biofloc GPT

A retrieval-augmented decision-support system for biofloc aquaculture
water-quality management. It combines a domain literature corpus (retrieved with
FAISS + a cross-encoder reranker) with a multi-turn diagnostic dialogue,
citation discipline, and an evidence-tier verifier, on top of a configurable LLM
backend.

> **The entire Biofloc GPT framework is open in this repository.** Every part of
> how the system works — retrieval, cross-encoder reranking, the multi-turn
> diagnostic intake, the three operating modes, evidence-tier grading, citation
> verification, the LLM-backend abstraction, and the web portal — is here and
> runnable. The **only** thing not included is the *contents* of the literature
> knowledge base, which is built from copyrighted articles that cannot be
> redistributed (see [The knowledge base](#the-knowledge-base)). We instead
> provide the full list of source DOIs and an open builder so you can
> reconstruct an equivalent corpus yourself.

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
`webapp/` and reuses the same helpers. The open corpus builder is
`build_index.py`.

## What you get vs. what you supply

| Component | Included here? |
|-----------|----------------|
| Full framework / source code (all of the above) | ✅ Yes |
| Corpus builder (`build_index.py`) | ✅ Yes |
| List of the 1,398 source references (`corpus/`) | ✅ Yes |
| The knowledge-base files (`*.faiss`, `*.jsonl`) | ❌ No — you build them (copyright) |
| The source article PDFs | ❌ No — you obtain them under your own access |
| LLM API key | ❌ No — bring your own |

## Deploy it locally — step by step

1. **Get the code and create a Python environment (3.11 recommended).**
   ```bash
   git clone https://github.com/LIUShi-Hai/biofloc-gpt.git
   cd biofloc-gpt
   pip install -r requirements.txt
   ```

2. **Install [Ollama](https://ollama.com/) and pull the embedding model.**
   Ollama runs the BGE-M3 embedder locally (no data leaves your machine for
   embedding).
   ```bash
   ollama serve          # if not already running
   ollama pull bge-m3
   ```
   The cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) downloads
   automatically from Hugging Face on first run.

3. **Add at least one LLM API key.** Copy the template and fill in a key for the
   backend you want (DeepSeek, Anthropic Claude, or OpenAI):
   ```bash
   cp .env.example .env
   # edit .env and set e.g. DEEPSEEK_API_KEY=...
   ```

4. **Provide the knowledge base.** The app needs `biofloc_index.faiss` and
   `biofloc_metadata.jsonl` in the repo root. These are not shipped (see below);
   build them from the DOI list:
   ```bash
   # place your legally-obtained PDFs in corpus/pdfs/ first — see corpus/README.md
   pip install -r corpus/requirements-build.txt
   python build_index.py --pdf-dir corpus/pdfs --dois corpus/corpus_dois.txt
   ```

5. **Run it** (see [Run](#run--web-portal) below). If you already have the two
   index files from elsewhere, just drop them in the repo root and skip step 4.

## The knowledge base

**Why it is not included.** The retrieval corpus is built from **1,398
third-party, copyrighted sources** — 1,386 peer-reviewed articles (by DOI), 12
items whose record carried only a reference-manager key, and the reference
textbook *Biofloc Technology: A Practical Guide Book* (Avnimelech, 3rd ed.).
Redistributing the full text — or the embeddings derived from it — would
infringe the publishers' and author's copyright. So the framework is open, but
the corpus is not; this is the standard arrangement for RAG over copyrighted
literature.

**How to rebuild it.** The complete source list and the open, documented builder
let anyone with lawful access to the same articles reconstruct an equivalent
knowledge base:

- `corpus/corpus_dois.txt` — the 1,386 article DOIs.
- `corpus/corpus_items_without_doi.txt` — 12 sources to resolve manually.
- `corpus/expert_kb_source.txt` — the reference textbook (no DOI), by citation.
- `corpus/README.md` — full rebuild instructions.
- `build_index.py` — reproduces the exact pipeline (chunk size 1200 / overlap
  150 → BGE-M3 embeddings → `IndexFlatIP`), matching what `rag_query.py` loads.

## Run — web portal

From the repo root:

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

## Further documentation

- `corpus/README.md` — rebuilding the knowledge base.
- `webapp/README.md` — web portal internals and API surface.
- `KNOWN_LIMITATIONS.md` — current limitations and scope.

## License

Copyright © 2026 Nanyang Technological University, Singapore. All rights reserved.

Biofloc GPT is released under the NTUitive Dual License Agreement (see `LICENSE`).

- **Non-commercial use** (teaching, academic research, personal experimentation) is permitted without charge.
- **Commercial use**, including commercial research, product development, services or products, requires a separate licence from NTU. Contact: NTUitive, ntuitiveinfo@ntuitive.sg.

Third-party components keep their own licences. All components used by the running application are permissively licensed. PyMuPDF, used only by the optional `build_index.py`, is licensed under AGPL-3.0 and is not distributed with this repository; commercial users who run `build_index.py` need a suitable PyMuPDF licence from Artifex.
