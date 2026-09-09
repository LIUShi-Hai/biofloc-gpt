"""Reference corpus builder for Biofloc GPT.

Rebuilds the retrieval knowledge base (`biofloc_index.faiss` +
`biofloc_metadata.jsonl`) from a folder of PDFs that YOU obtain legally.
The corpus itself is not distributed with this repository for copyright
reasons — see `corpus/README.md`. This script is the open, documented
pipeline that reproduces the index the app expects, so anyone with lawful
access to the same articles can reconstruct an equivalent knowledge base.

Pipeline (identical parameters to the published system):
  PDF text (per page, prefixed with a "[Page N]" marker)
    -> RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    -> BGE-M3 embedding via Ollama, L2-normalized
    -> FAISS IndexFlatIP  (inner product on normalized vectors = cosine)
  Metadata JSONL is written row-for-row aligned with the FAISS vectors.

The embedding model, normalization, and index type match `rag_query.py`
exactly, so an index built here is a drop-in for the query pipeline.

Usage:
    # 1. put your PDFs in ./corpus/pdfs/, each named <doi-with-/replaced-by-_>.pdf
    #    e.g. DOI 10.1002/aff2.126  ->  10.1002_aff2.126.pdf
    # 2. ollama serve  &&  ollama pull bge-m3
    # 3. pip install -r corpus/requirements-build.txt
    python build_index.py --pdf-dir corpus/pdfs --dois corpus/corpus_dois.txt

Outputs `biofloc_index.faiss` and `biofloc_metadata.jsonl` in the repo root
(the same paths `rag_query.py` loads from).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
import ollama

# ---- schema constants (must match rag_query.py) ------------------------------
EMBED_MODEL = "bge-m3:latest"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
EMBED_DIM = 1024                 # BGE-M3 dimension
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

HERE = Path(__file__).resolve().parent
INDEX_FILE = HERE / "biofloc_index.faiss"
METADATA_FILE = HERE / "biofloc_metadata.jsonl"


def doi_to_slug(doi: str) -> str:
    """DOI -> expected PDF filename stem (matches the stored `pdf_file` field)."""
    return doi.strip().replace("/", "_")


def read_pdf_pages(path: Path) -> list[str]:
    """Return one text string per page. Requires PyMuPDF (pymupdf)."""
    import fitz  # imported here so the rest of the module works without it
    pages = []
    with fitz.open(path) as doc:
        for page in doc:
            pages.append(page.get_text())
    return pages


def build_page_text(pages: list[str]) -> str:
    """Concatenate pages, each prefixed with a `[Page N]` marker (as in the
    published corpus)."""
    parts = []
    for i, txt in enumerate(pages, start=1):
        parts.append(f"[Page {i}]\n{txt}")
    return "\n".join(parts)


def make_splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def embed(client: "ollama.Client", text: str) -> np.ndarray:
    """Embed one passage with BGE-M3 and L2-normalize (matches embed_query)."""
    resp = client.embeddings(model=EMBED_MODEL, prompt=text)
    vec = np.array([resp["embedding"]], dtype=np.float32)
    faiss.normalize_L2(vec)
    return vec


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild the Biofloc GPT FAISS corpus.")
    ap.add_argument("--pdf-dir", default="corpus/pdfs",
                    help="Folder of PDFs named <doi-with-/replaced-by-_>.pdf")
    ap.add_argument("--dois", default="corpus/corpus_dois.txt",
                    help="Text file with one DOI per line (the corpus roster)")
    args = ap.parse_args()

    pdf_dir = (HERE / args.pdf_dir).resolve()
    dois_path = (HERE / args.dois).resolve()
    if not pdf_dir.is_dir():
        sys.exit(f"PDF folder not found: {pdf_dir}")
    if not dois_path.is_file():
        sys.exit(f"DOI list not found: {dois_path}")

    dois = [ln.strip() for ln in dois_path.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    print(f"Roster: {len(dois)} DOIs")

    splitter = make_splitter()
    client = ollama.Client(host=OLLAMA_HOST)
    index = faiss.IndexFlatIP(EMBED_DIM)

    found = missing = 0
    chunk_id = 0
    with open(METADATA_FILE, "w", encoding="utf-8") as meta_out:
        for doi in dois:
            slug = doi_to_slug(doi)
            pdf_path = pdf_dir / f"{slug}.pdf"
            if not pdf_path.exists():
                missing += 1
                continue
            found += 1
            try:
                pages = read_pdf_pages(pdf_path)
            except Exception as e:  # noqa: BLE001 - report and skip a bad PDF
                print(f"  ! skipping {pdf_path.name}: {e}", file=sys.stderr)
                continue
            chunks = splitter.split_text(build_page_text(pages))
            total = len(chunks)
            for local_idx, text in enumerate(chunks):
                vec = embed(client, text)
                index.add(vec)
                meta_out.write(json.dumps({
                    "chunk_id": chunk_id,
                    "pdf_file": f"{slug}.pdf",
                    "doi": doi,
                    "chunk_index": local_idx,
                    "total_chunks": total,
                    "text": text,
                }, ensure_ascii=False) + "\n")
                chunk_id += 1
            print(f"  {slug}: {total} chunks  (running total {chunk_id})")

    faiss.write_index(index, str(INDEX_FILE))
    print(f"\nDone. PDFs found: {found}, missing: {missing}")
    print(f"Vectors: {index.ntotal}  ->  {INDEX_FILE.name}")
    print(f"Metadata rows: {chunk_id}  ->  {METADATA_FILE.name}")
    if index.ntotal != chunk_id:
        print("WARNING: vector/metadata count mismatch — do not use this index.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
