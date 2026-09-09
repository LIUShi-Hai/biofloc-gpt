# Knowledge base (retrieval corpus)

Biofloc GPT retrieves evidence from a corpus of published biofloc-aquaculture
literature. **The corpus text itself is deliberately not distributed here.**

## Why the corpus is not in this repository

The knowledge base is built from **1,398 third-party, copyrighted sources**
(1,386 peer-reviewed articles identified by DOI, 12 items whose source record
carried only a reference-manager key, and one reference textbook — Avnimelech,
*Biofloc Technology: A Practical Guide Book*, 3rd ed.). Redistributing the
full text or the derived embeddings would infringe the publishers' and author's
copyright. We therefore ship the **framework** openly and the **list of
sources**, so that anyone with lawful access to the same articles can
reconstruct an equivalent knowledge base themselves.

This is the standard arrangement for text-mining/RAG work over copyrighted
literature: the method is open and reproducible; the source documents are
obtained by each user under their own institutional access.

## What is in this folder

| File | Contents |
|------|----------|
| `corpus_dois.txt` | The 1,386 article DOIs in the corpus, one per line. |
| `corpus_items_without_doi.txt` | 12 sources whose record lacked a clean DOI; resolve manually. |
| `pdfs/` | *(you create this)* where you place the PDFs you obtain. |

The reference textbook is a separate expert knowledge base in the published
system. It is a commercial book with no DOI, so it is represented here by its
full citation (see `expert_kb_source.txt`) and must be obtained from the
publisher:

> Avnimelech, Y. (2015). *Biofloc Technology: A Practical Guide Book* (3rd ed.).
> World Aquaculture Society, Baton Rouge, Louisiana, USA. ISBN 978-1-888807-22-6.

## How to rebuild the knowledge base

1. **Obtain the PDFs** for the DOIs in `corpus_dois.txt` through your library or
   institutional subscriptions. Do this only where your access permits it.
2. **Name each PDF by its DOI with `/` replaced by `_`**, e.g.
   DOI `10.1002/aff2.126` → `10.1002_aff2.126.pdf`. Put them in `corpus/pdfs/`.
3. From the repo root, run the open builder (see the main `README.md` for the
   full environment setup — Ollama + `bge-m3` are required):
   ```bash
   pip install -r corpus/requirements-build.txt
   python build_index.py --pdf-dir corpus/pdfs --dois corpus/corpus_dois.txt
   ```
   This writes `biofloc_index.faiss` and `biofloc_metadata.jsonl` in the repo
   root — the exact files the app loads.

The builder uses the **same** chunking (1200 characters, 150 overlap),
embedding model (BGE-M3 via Ollama, L2-normalized), and index type
(`IndexFlatIP`) as the published system, so the result is a drop-in corpus.

> Your reconstructed index will not be bit-identical to ours (PDF text
> extraction and article availability differ), but it reproduces the same
> retrieval behaviour over the sources you have.
