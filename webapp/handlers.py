"""
Per-turn wrappers for the three regimes.

Each handler exposes a single function:
    <mode>_turn(session, user_msg, model) -> (reply_str, tier_or_None, chunks)

The wrappers re-implement the per-turn dispatch that the CLI does inside
rag_assistant.chat_loop and rag_maintenance.run_maintenance, but assemble
it from the pure helpers already exported by those modules so the
originals do not have to be modified.

`session` is a plain dict (the same shape rag_common.new_session() returns,
with a few mode-specific extras). It is mutated in place across turns so
that follow-ups carry state. The web layer owns its lifecycle (in-memory
keyed by session UUID for Phase A).
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple
from contextvars import ContextVar

# Benchmark-only ablation hooks. Both default off; normal traffic never sets them.
# SKIP_TIER: evidence-grading ablation. Every answer uses one fixed tier prompt
#   (BFGPT_NOTIER_TIER, default MODERATE), the evidence-based NONE refusals are
#   bypassed, and tier labels are removed from the reply.
# CITE_AUDIT: when set to a list, verify_quote_citations() appends the answer
#   text before and after checking, so the checker can be scored on the same text.
SKIP_TIER: ContextVar = ContextVar("skip_tier", default=False)
CITE_AUDIT: ContextVar = ContextVar("cite_audit", default=None)
NOTIER_FIXED_TIER = os.environ.get("BFGPT_NOTIER_TIER", "MODERATE").upper()

# Make the parent directory (containing rag_*.py) importable regardless of
# how uvicorn was invoked.
_PARENT = Path(__file__).resolve().parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

import rag_query
from llm_backends import generate, generate_chat

import rag_common
from rag_common import (
    INTAKE_COMPLETE_MARKER,
    is_user_confirming,
    last_assistant_content,
    check_hardcoded_refusal,
    classify_tier_from_species,
    dedupe_paper_chunks_by_doi,
)

import rag_startup as startup_mod
import troubleshoot as ts_mod
import rag_maintenance as maint_mod


# ============================================================
# Reference-list / bibliography chunk filter
# ============================================================
#
# The corpus PDFs were chunked without bibliography-aware segmentation, so
# some chunks consist mostly of reference-list entries (DOIs, author
# initials, year-in-parens). Those chunks happen to share many surface
# tokens with the user's query and rerank highly, but they contain no
# substantive content. We post-filter retrieval results to drop them.
#
# Heuristic — a chunk is treated as reference-list-dominated if any of:
#   - it contains an explicit "References" / "Bibliography" header
#   - it has >=2 DOIs (10.xxxx/yyy pattern)
#   - it has >=2 numbered-reference markers ("19. Author A,")
#   - it has >=3 author-initials patterns ("Smith A,", "F.K., Doe,")
#   - it is short and has >=3 year-in-parens patterns
#
# Applied via monkey-patch on rag_query.retrieve_and_rerank and every
# module that re-exported it, so internal calls (e.g. species_evidence_check
# in rag_common, emergency_retrieve in troubleshoot) also benefit.

_REF_HEADER = re.compile(r"(?im)^\s*(references|bibliography|works\s+cited)\s*$")
_REF_DOI = re.compile(r"\b10\.\d{4,9}/[A-Za-z0-9./_:()\-]+")
# Numbered reference: "19. Surname X" (period after initial optional, comma
# instead of period also acceptable). Matches both "19. Smith J." and
# "19. Smith J," — not requiring a period after the initial avoids missing
# common Springer/Elsevier styles.
_REF_NUMBERED = re.compile(r"\b\d{1,3}\.\s+[A-Z][A-Za-z'\-]+[,\s]+[A-Z][.,\s]")
# Two author-initial forms — count them together:
#   Form A: "Smith J,"  /  "Smith JA," (Elsevier-style)
#   Form B: "Smith, J." /  "Smith, J.A." (Springer/APA-style)
_REF_INITIALS_A = re.compile(r"\b[A-Z][A-Za-z'\-]+\s+[A-Z]\.?[A-Z]?\.?\s*,")
_REF_INITIALS_B = re.compile(r"\b[A-Z][A-Za-z'\-]+,\s+[A-Z]\.")
_REF_YEAR_PAREN = re.compile(r"\(\s*\d{4}[a-z]?\s*\)")


def chunk_looks_like_references(text: str) -> bool:
    if not text:
        return False
    if _REF_HEADER.search(text):
        return True
    if len(_REF_DOI.findall(text)) >= 2:
        return True
    if len(_REF_NUMBERED.findall(text)) >= 2:
        return True
    initials = len(_REF_INITIALS_A.findall(text)) + len(_REF_INITIALS_B.findall(text))
    if initials >= 3:
        return True
    if len(_REF_YEAR_PAREN.findall(text)) >= 3 and len(text) < 1200:
        return True
    return False


# ============================================================
# Front-matter chunk filter (affiliations / keywords / title-page)
# ============================================================
#
# The other low-quality chunks the user reported are NOT bibliography
# fragments but paper-front-matter: author-affiliation blocks ("Lab of X,
# Department of Y, Faculty of Z, University of W"), title pages, and
# KEYWORDS / PALABRAS CLAVE lists. These rerank highly because they're
# dense with topical tokens, but contain zero substantive content. We
# detect and drop them alongside the bibliography filter.

# "KEYWORDS:" / "Keywords:" / Spanish "PALABRAS CLAVE" (with the
# letter-spacing some journals do, e.g. "P A L A B R A S  C L A V E").
# Also Portuguese ("Palavras-chave") and French ("Mots clés").
_FM_KEYWORDS_HEADER = re.compile(
    r"(?i)\bkey\s*words?\s*:"
    r"|p\s*a\s*l\s*a\s*b\s*r\s*a\s*s\s+c\s*l\s*a\s*v\s*e"
    r"|palavras[\-\s]+chave"
    r"|mots[\-\s]+cl[ée]s"
)
# Affiliation building blocks. Multiple occurrences within one chunk are
# a strong signal of an author-affiliation block.
_FM_AFFIL = re.compile(
    r"(?i)\b(department|laboratory|lab|faculty|centre|center|institute|university)\s+of\b"
)
# Article-ID + page-header artifact, common in some journal templates.
_FM_ARTICLE_ID = re.compile(r"(?i)\barticle\s+id\b")
_FM_PAGE_MARKER = re.compile(r"(?i)\[?\s*page\s+\d+\s*\]?")


def chunk_looks_like_frontmatter(text: str) -> bool:
    if not text:
        return False
    if _FM_KEYWORDS_HEADER.search(text):
        return True
    if len(_FM_AFFIL.findall(text)) >= 2:
        return True
    if _FM_ARTICLE_ID.search(text) and _FM_PAGE_MARKER.search(text):
        return True
    return False


def chunk_is_low_quality(text: str) -> bool:
    """Combined gate used by filtered_retrieve_and_rerank."""
    return chunk_looks_like_references(text) or chunk_looks_like_frontmatter(text)


# ============================================================
# Precise abstract-chunk identification (one-time, at module load)
# ============================================================
#
# The corpus metadata has no section field. To support an abstract-first
# retrieval stage with precise boundaries, we identify which chunks are
# pure abstract content by scanning chunks once at startup:
#
#   1) Group chunks by paper (pdf_file).
#   2) For each paper, find the FIRST chunk in its first 8 chunks whose
#      text contains an 'Abstract' header (allowing letter-spaced forms,
#      markdown bold/header prefixes).
#   3) Find the FIRST chunk AFTER that one (within 8 chunks) whose text
#      contains an 'Introduction' header at the start of a line.
#   4) The "pure-abstract" chunks for this paper are STRICTLY BETWEEN
#      those two marker chunks. Both marker chunks themselves are
#      excluded because they always contain mixed content (title-page
#      metadata before the Abstract word, or end-of-abstract + intro
#      header after).
#   5) Papers missing either marker, or where the markers are adjacent
#      (no chunk between), contribute nothing to the pool. They remain
#      retrievable from body content.
#
# Verified on the 29,427-chunk corpus: 314/504 papers covered, 431 chunk
# ids tagged. Random sample of tagged chunks confirms all are pure
# abstract body content (no title-page, no intro contamination).

_ABS_HDR = re.compile(
    r"(?:^|\n)[\s\*_#>\-　 •]{0,8}A\s*B\s*S\s*T\s*R\s*A\s*C\s*T\b\s*[:.]?",
    re.IGNORECASE,
)
_INTRO_HDR = re.compile(
    r"(?:^|\n)[\s\*_#>\-　 •]{0,8}"
    r"(?:\d+\.?\s+|I\.?\s+)?"
    r"I\s*N\s*T\s*R\s*O\s*D\s*U\s*C\s*T\s*I\s*O\s*N\b",
    re.IGNORECASE,
)

# Bump this whenever _ABS_HDR / _INTRO_HDR / the boundary algorithm
# changes. Cached results that don't match the current version are
# discarded and rebuilt automatically.
ABSTRACT_RULE_VERSION = 1
_ABSTRACT_CACHE_PATH = Path(__file__).resolve().parent / "abstract_chunk_ids_cache.json"


def _build_abstract_chunk_id_set() -> set:
    metadata = getattr(rag_query, "_metadata", None) or []
    papers: dict = {}
    for c in metadata:
        key = c.get("pdf_file") or c.get("doi")
        if not key:
            continue
        papers.setdefault(key, []).append(c)

    abstract_ids: set = set()
    covered = 0
    for paper_key, chunks in papers.items():
        chunks_sorted = sorted(chunks, key=lambda c: c.get("chunk_index", 0))

        abs_marker_ci = None
        for c in chunks_sorted[:8]:
            if _ABS_HDR.search(c.get("text") or ""):
                abs_marker_ci = c.get("chunk_index")
                break
        if abs_marker_ci is None:
            continue

        intro_marker_ci = None
        for c in chunks_sorted:
            ci = c.get("chunk_index", 0)
            if ci <= abs_marker_ci or ci > abs_marker_ci + 8:
                continue
            if _INTRO_HDR.search(c.get("text") or ""):
                intro_marker_ci = ci
                break
        if intro_marker_ci is None:
            continue

        added_for_paper = False
        for c in chunks_sorted:
            ci = c.get("chunk_index", 0)
            if abs_marker_ci < ci < intro_marker_ci:
                abstract_ids.add(c.get("chunk_id"))
                added_for_paper = True
        if added_for_paper:
            covered += 1

    print(
        f"[ABSTRACT INDEX] {covered} papers contributed pure-abstract chunks; "
        f"{len(abstract_ids)} chunk(s) in the abstract pool"
    )
    return abstract_ids


def _load_or_build_abstract_chunk_id_set() -> set:
    """Load the chunk-id set from a JSON cache if it's still valid;
    otherwise rebuild from corpus metadata and persist.

    Cache is considered VALID iff all three conditions hold:
      - the cache file exists,
      - the metadata file's mtime is <= the cache file's mtime
        (so any corpus update — e.g. appending new embeddings — forces
        a rebuild on the next startup),
      - the cache's stored rule_version matches ABSTRACT_RULE_VERSION.

    Failures degrade safely: on any read/parse error or write error, we
    fall back to an in-memory rebuild. The cache file is safe to delete
    manually — next startup will recreate it.
    """
    cache_path = _ABSTRACT_CACHE_PATH
    metadata_path_str = getattr(rag_query, "METADATA_FILE", "")
    metadata_path = Path(metadata_path_str) if metadata_path_str else None

    if cache_path.exists() and metadata_path and metadata_path.exists():
        try:
            cache_mtime = cache_path.stat().st_mtime
            meta_mtime = metadata_path.stat().st_mtime
            if meta_mtime <= cache_mtime:
                with cache_path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                if (
                    isinstance(payload, dict)
                    and payload.get("rule_version") == ABSTRACT_RULE_VERSION
                    and isinstance(payload.get("chunk_ids"), list)
                ):
                    ids = set(payload["chunk_ids"])
                    print(
                        f"[ABSTRACT INDEX] cache hit: loaded {len(ids)} chunk_id(s) "
                        f"from {cache_path.name} (rule v{ABSTRACT_RULE_VERSION})"
                    )
                    return ids
                print(
                    "[ABSTRACT INDEX] cache rule_version mismatch or malformed — "
                    "rebuilding"
                )
            else:
                print(
                    "[ABSTRACT INDEX] metadata file is newer than cache — rebuilding"
                )
        except Exception as e:
            print(f"[ABSTRACT INDEX] cache load failed ({e}); rebuilding")

    ids = _build_abstract_chunk_id_set()

    try:
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "rule_version": ABSTRACT_RULE_VERSION,
                    "chunk_ids": sorted(ids),
                },
                f,
            )
        print(f"[ABSTRACT INDEX] cached {len(ids)} chunk_id(s) to {cache_path.name}")
    except Exception as e:
        print(f"[ABSTRACT INDEX] cache write failed ({e}); continuing in-memory")

    return ids


ABSTRACT_CHUNK_IDS: set = _load_or_build_abstract_chunk_id_set()


# ============================================================
# Abstract sub-FAISS index (true two-stage retrieval)
# ============================================================
#
# The previous "two-stage" implementation partitioned a single FAISS
# retrieval into abstract/body pools post-hoc. Because abstracts are
# ~1.5% of the corpus, they rarely ranked in the top-100 against
# body chunks — so the abstract pool was usually starved, and the
# 40/60 slot reservation crowded out high-quality body chunks.
#
# This builds a SEPARATE FAISS index over only the abstract embeddings
# (extracted from the main index — no re-embedding). At retrieval time
# we search both indexes independently, rerank each, then combine.
# This is what the user asked for: "retrieve abstract first, then top-30
# from body, then rerank for the most relevant."

import numpy as np  # for the sub-index vector extraction
import faiss        # already loaded transitively via rag_query

_ABSTRACT_SUBINDEX: object = None        # FAISS IndexFlatIP or None
_ABSTRACT_POSITION_MAP: list = []        # sub_index_pos -> main_metadata_pos


def _build_abstract_subindex():
    """Extract abstract chunk embeddings from the main FAISS index and
    build a small dedicated index over them. Runs once at module load.

    Reuses rag_query._index and ABSTRACT_CHUNK_IDS. No re-embedding;
    just IndexFlatIP.reconstruct() copies the vectors into a sub-index.
    """
    global _ABSTRACT_SUBINDEX, _ABSTRACT_POSITION_MAP
    metadata = getattr(rag_query, "_metadata", None) or []
    main_index = getattr(rag_query, "_index", None)
    if main_index is None or not metadata or not ABSTRACT_CHUNK_IDS:
        print("[ABSTRACT SUBINDEX] no main index / no abstract chunk ids; skipping")
        return

    positions = [
        i for i, c in enumerate(metadata)
        if c.get("chunk_id") in ABSTRACT_CHUNK_IDS
    ]
    if not positions:
        print("[ABSTRACT SUBINDEX] no abstract chunks resolved against metadata; skipping")
        return

    dim = main_index.d
    vectors = np.zeros((len(positions), dim), dtype=np.float32)
    for i, pos in enumerate(positions):
        vectors[i] = main_index.reconstruct(int(pos))

    sub = faiss.IndexFlatIP(dim)
    sub.add(vectors)

    _ABSTRACT_SUBINDEX = sub
    _ABSTRACT_POSITION_MAP = positions
    print(
        f"[ABSTRACT SUBINDEX] built — {len(positions)} abstract embeddings "
        f"copied from main index (dim={dim})"
    )


_build_abstract_subindex()


def _retrieve_abstracts_only(query_vec, top_k: int = 20) -> list:
    """FAISS search restricted to the abstract sub-index. Returns chunks
    in the same shape rag_query.faiss_retrieve does (with faiss_score)."""
    sub = _ABSTRACT_SUBINDEX
    if sub is None or sub.ntotal == 0 or not _ABSTRACT_POSITION_MAP:
        return []
    metadata = getattr(rag_query, "_metadata", None) or []
    k = min(int(top_k), sub.ntotal)
    scores, indices = sub.search(query_vec, k)
    results = []
    for score, sub_idx in zip(scores[0], indices[0]):
        if sub_idx == -1:
            continue
        orig_pos = _ABSTRACT_POSITION_MAP[int(sub_idx)]
        if orig_pos < 0 or orig_pos >= len(metadata):
            continue
        chunk = metadata[orig_pos].copy()
        chunk["faiss_score"] = float(score)
        results.append(chunk)
    return results


# ============================================================
# Citation-discipline addendum + answer post-processing
# ============================================================
#
# Two complementary mechanisms target the "cited sources don't support
# the claim" problem:
#
#   1) An addendum appended to every tier-specific system prompt that
#      tells the LLM to only cite chunks that directly contain the
#      specific fact, and to only list sources it actually cited.
#
#   2) Post-processing helpers that:
#        (a) strip duplicate "EVIDENCE TIER: X" lines from the top of the
#            LLM output (some models emit it twice);
#        (b) filter the sources panel to only the chunks whose [N] index
#            actually appears in the response body, preserving the
#            original [N] numbering (so [1][3][4] in the body shows as
#            sources 1, 3, 4 in the panel, not renumbered to 1, 2, 3).
#
# These are best-effort. A more robust solution would be an LLM-as-judge
# relevance check per chunk (L2 future work), but that doubles latency
# and cost. Phase A defers that.

CITATION_DISCIPLINE = """

────────────────────────────────────────────
CITATION DISCIPLINE — write like a scientific paper. Cite generously.

When a sentence draws on or is meaningfully supported by a retrieved
chunk, attach a citation to that sentence. Two acceptable formats:

  • `[n]` — plain citation. Use this as the default. The chunk
    meaningfully supports the claim (relevant topic, same species or
    operationally-similar system, named procedure / mechanism /
    parameter).

  • `[n: "verbatim quote"]` — quoted citation. Use this when the chunk
    literally states the specific value, threshold, or recommendation
    in your sentence. The quote must be a SHORT (≤ 20 words)
    contiguous span copied EXACTLY from chunk n — same wording, same
    word order, matching punctuation and case. No paraphrase or
    composite. Use this format for direct quantitative thresholds and
    safety claims — it surfaces strong evidence to the reader.

Cite generously, not sparsely. If a chunk meaningfully supports the
claim, cite it. Don't worry about over-citing — citation accuracy is
verified downstream and weak citations are flagged automatically.
The same chunk can be cited in multiple sentences when it backs
multiple distinct claims.

When to attach a citation (cite at least one when any apply):
  • Technical standard, acceptable range, safety threshold, toxicity
    limit, operational parameter (C:N ratio, dose rate, timing,
    biomass densities).
  • Mechanism, microbial pathway, or documented effect on the user's
    species or an operationally-similar system.
  • Industry-consensus / general-practice claim that the corpus
    discusses.
  • Comparative or qualitative claim that the corpus supports
    (e.g. "stocking density above X causes Y").

When NOT to cite:
  • The sentence merely restates a value the user provided (the user's
    own intake doesn't need a literature citation).
  • The sentence is a procedural / monitoring directive ("recheck in
    24h", "watch for sudden DO drops").
  • The sentence is an inference or extrapolation that the corpus does
    not actually discuss — write it WITHOUT a citation rather than
    fabricate one. You may soften the wording ("by general practice…",
    "no precise threshold is stated in this corpus, but…").

Output rules:
  • Do NOT use any other inline markers (no `[INFER]`, no `[USER]`, no
    `[n?]`, no `[?]`, no `(inferred)`, no `(your data)`). Only `[n]`
    or `[n: "verbatim quote"]` is permitted.
  • DO NOT cite front-matter (author affiliations, KEYWORDS lists,
    title-page metadata) or reference-list fragments — they are not
    evidence even if topically related.
  • SOURCES section lists every chunk number that was cited at least
    once anywhere in the body, deduplicated by chunk number. If a
    chunk is cited five times you list it once.

Micro-examples:
  Plain citation:
    "C:N ratio is the primary lever for inorganic nitrogen control [3]."
  Quoted citation (strong quantitative claim):
    "Maintain alkalinity above 100 mg/L to support nitrification
     [3: \"alkalinity values should be kept above 100 mg/L CaCO3\"]."
  Same chunk multiple sentences:
    "[2] reports that intensive stocking densities require higher
     aeration. The same trial [2] also documented elevated TSS."
────────────────────────────────────────────
"""


MARKDOWN_FORMATTING = """\
OUTPUT FORMAT RULES (apply to every reply):

1. Tabular data → use pipe-delimited GitHub-Flavored Markdown tables.
   The header-separator row is mandatory.

       | Parameter      | Value                       |
       |----------------|-----------------------------|
       | Volume         | 12 L                        |
       | Salinity       | 5 ppt                       |

   Tab-separated columns ("Parameter\\tValue\\n…"), space-aligned
   ASCII tables, and raw `<table>` HTML are FORBIDDEN — they render
   as a single jumbled paragraph in the UI.

2. NEVER use strikethrough (`~~text~~`). The UI renders it as crossed-
   out text, which confuses readers. If you need to flag a value as
   uncertain or worth checking, use *italic* with a brief parenthetical
   note (e.g. "*23% C (worth confirming — typical cane molasses is
   30-40%)*"), never strikethrough.

3. Use standard markdown for everything else: **bold**, *italic*,
   `- bullet`, `## heading`, fenced code blocks, `> blockquote`.

4. Citations are REQUIRED, not optional — and these formatting rules
   NEVER reduce how much you cite. Cite every claim a retrieved source
   supports with `[n]`, generously, exactly as described in the
   CITATION DISCIPLINE section below.
─────────────────────────────────────────────────────────────────────

"""


def _apply_citation_discipline(base_prompt: str) -> str:
    """Wrap a mode-specific system prompt with formatting rules
    (prepended for head-of-prompt attention — a small model skims
    tail instructions) and citation discipline (appended)."""
    return MARKDOWN_FORMATTING + (base_prompt or "") + CITATION_DISCIPLINE


# ============================================================
# LLM relevance judge (semantic chunk filter)
# ============================================================
#
# Reranker scores chunks by similarity to the *query string*, not by
# whether the chunk's content actually contains the *facts* a claim needs.
# This means a chunk titled "biofloc water quality" ranks highly for a
# question about daily maintenance even if the chunk's body is about
# microbial composition, not actionable thresholds.
#
# To address this we add ONE LLM call between retrieve_and_rerank and the
# answer generation: the judge sees the user question + top-N chunks and
# returns a JSON list of indices that DIRECTLY support answering. Failures
# degrade safely — on parse error or empty output, the judge returns the
# input list unchanged.

_RELEVANCE_JUDGE_SYSTEM = """\
You are a relevance judge for a retrieval-augmented Q&A system in
biofloc (BFT) aquaculture. You receive a user question and a list of
retrieved chunks. Each chunk is prefixed with a section label:
  [ABSTRACT] — paper-level summary; states headline findings and outcomes
  [body]     — internal section (intro / methods / results / discussion)

Identify which chunks contain text that could meaningfully support a
practitioner answering the question.

A chunk is RELEVANT if it provides ANY of:
  - a quantitative threshold, range, or value related to the question,
  - a named procedure, dose, intervention, or schedule related to the
    question,
  - a documented effect, mechanism, or outcome in the same species or
    operationally-similar BFT system,
  - a general principle, finding, or recommendation in the question's
    topic area (e.g. nitrogen management, solids control, alkalinity
    buffering, carbon dosing, water quality monitoring).

A chunk is NOT relevant only if:
  - it shares NO underlying principle with the question (purely off-topic
    content — e.g. unrelated species, unrelated process), OR
  - it is a table caption fragment, broken sentence, or methods snippet
    with no interpretable content.

Be INCLUSIVE rather than strict. A practitioner reading the answer
benefits from grounded literature pointers even when chunks discuss
adjacent rather than identical situations. Err on the side of keeping
chunks if you are unsure.

Tie-breaker: when two chunks are similarly relevant, PREFER the [ABSTRACT]
chunk — abstracts state headline conclusions and quantitative outcomes.

Output ONLY a JSON object on a single line:
  {"relevant": [<indices>], "reason": "<short note>"}

Order `relevant` by usefulness, best first. Include AT MOST 8 indices.
If genuinely nothing is even adjacently relevant, return
{"relevant": [], "reason": "..."}.
"""


def _format_chunks_for_judge(chunks: list, snippet_chars: int = 350) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        section = c.get("section", "body")
        marker = "[ABSTRACT]" if section == "abstract" else "[body]"
        text = (c.get("text") or "").replace("\n", " ").strip()
        parts.append(f"{marker} [{i}] {text[:snippet_chars]}")
    return "\n\n".join(parts)


def llm_relevance_filter(
    question: str,
    chunks: list,
    model: str,
    keep_min: int = 3,
    keep_max: int = 8,
) -> list:
    """Return the chunks the LLM judges as directly relevant to `question`.

    - Single batched LLM call.
    - Preserves the chunk dict (rerank score, DOI, text) verbatim, only
      filters and reorders.
    - On any failure (empty response, JSON parse error, exception, empty
      JSON array), returns the top `keep_min` of the input list as a
      fallback so the answer pipeline never starves of context.
    """
    if not chunks or len(chunks) <= keep_min:
        return chunks

    chunks_text = _format_chunks_for_judge(chunks)
    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"RETRIEVED CHUNKS:\n{chunks_text}\n\n"
        "JSON:"
    )

    raw = ""
    try:
        raw = generate(
            system_prompt=_RELEVANCE_JUDGE_SYSTEM,
            user_prompt=user_prompt,
            model_name=model,
            max_tokens=300,
            temperature=0.0,
        ) or ""
    except Exception as e:
        print(f"[RELEVANCE JUDGE] backend error: {e}; passing chunks through")
        return chunks[:keep_max]

    if not raw.strip():
        print("[RELEVANCE JUDGE] empty response; passing top chunks through")
        return chunks[:keep_min]

    # Defensive JSON parse: the model may wrap in fences or add prose.
    parsed = None
    try:
        parsed = json.loads(raw.strip())
    except Exception:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None

    if not isinstance(parsed, dict):
        print(f"[RELEVANCE JUDGE] unparseable output; passing top chunks through. raw={raw[:120]!r}")
        return chunks[:keep_min]

    relevant_idx = parsed.get("relevant") or []
    reason = parsed.get("reason", "")

    if not isinstance(relevant_idx, list) or not relevant_idx:
        print(f"[RELEVANCE JUDGE] no directly-relevant chunks ({reason!r}); keeping top {keep_min} as fallback")
        return chunks[:keep_min]

    filtered = []
    seen = set()
    for v in relevant_idx[:keep_max]:
        try:
            i = int(v)
        except Exception:
            continue
        if 1 <= i <= len(chunks) and i not in seen:
            filtered.append(chunks[i - 1])
            seen.add(i)

    if not filtered:
        print(f"[RELEVANCE JUDGE] indices out of range ({relevant_idx}); passing top chunks through")
        return chunks[:keep_min]

    print(f"[RELEVANCE JUDGE] kept {len(filtered)}/{len(chunks)} chunks; reason: {reason!r}")
    return filtered


# ============================================================
# Answer-call fallback (per-call-type model routing)
# ============================================================
#
# DeepSeek V4 (Flash and Pro) returns empty output non-deterministically
# on the long, format-strict Q&A call — same prompts succeed on Claude/
# GPT. The most likely mechanism is that DeepSeek V4 silently aborts
# rather than emit hedged output when the constraint stack (tier banner
# format + CAVEATS + MONITORING + SOURCES + CITATION_DISCIPLINE) gets
# thick. We can't fix DeepSeek's behavior; what we can do is detect the
# empty output and transparently retry on a configured fallback model.
#
# The fallback applies ONLY to the answer-generation call. Cheaper calls
# (intake extraction, state-update detection, relevance judge — all of
# which use short structured outputs) keep using the user-selected model
# because they succeed on DeepSeek reliably and DeepSeek is cheapest.
#
# Set ANSWER_FALLBACK_MODEL in .env to override (default 'claude-sonnet').
# Set it equal to the primary model to disable fallback.

ANSWER_FALLBACK_MODEL = os.getenv("ANSWER_FALLBACK_MODEL", "claude-sonnet")

_FALLBACK_FOOTER_TEMPLATE = (
    "\n\n_— answered with `{used}` because your selected `{requested}` "
    "returned empty (known DeepSeek V4 quirk, see KNOWN_LIMITATIONS L4)._"
)


def _is_empty_answer(raw: Optional[str], min_chars: int = 50) -> bool:
    return not raw or len(raw.strip()) < min_chars


def _generate_with_answer_fallback(
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    max_tokens: int = 2048,
    temperature: float = 0.2,
) -> Tuple[Optional[str], str]:
    """Single-turn answer call with automatic fallback to ANSWER_FALLBACK_MODEL.

    Returns (text_or_None, model_used). text is None iff BOTH the primary
    and the fallback model failed. If model_name == ANSWER_FALLBACK_MODEL,
    no second attempt is made.
    """
    def _try(m):
        try:
            r = generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model_name=m,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return (r, None) if not _is_empty_answer(r) else (None, "empty/short output")
        except Exception as e:
            return (None, repr(e))

    text, err = _try(model_name)
    if text is not None:
        return text, model_name
    print(f"[ANSWER FALLBACK] primary={model_name} failed: {err}")

    if ANSWER_FALLBACK_MODEL == model_name:
        return None, model_name

    text, err = _try(ANSWER_FALLBACK_MODEL)
    if text is not None:
        print(f"[ANSWER FALLBACK] succeeded with {ANSWER_FALLBACK_MODEL}")
        return text, ANSWER_FALLBACK_MODEL
    print(f"[ANSWER FALLBACK] fallback={ANSWER_FALLBACK_MODEL} also failed: {err}")
    return None, ANSWER_FALLBACK_MODEL


# Prefix used by main.py when it injects the post-Switch context as a
# synthetic assistant turn at history[0]. Recognized here so we can
# fold it into system_prompt at LLM-call time and send a clean,
# standard messages array (starting with role='user') to the provider.
# Claude rejects assistant-first conversations and DeepSeek V4 returns
# empty on them.
_POST_SWITCH_CONTEXT_PREFIX = "(Context the user shared earlier:"


def _project_for_llm(system_prompt: str, messages: list) -> Tuple[str, list]:
    """If the conversation starts with a synthetic post-Switch context
    turn (added by main.py /chat when carrying summary across modes),
    fold it into the system prompt instead of sending it as a leading
    assistant message. Returns the projected (system_prompt, messages)
    pair to pass to the provider.

    The session's stored history is untouched — only the call-time
    projection differs. Rehydrated sessions (where the synthetic turn
    is persisted in session_state) benefit too because every LLM call
    runs through this projection.
    """
    if (messages
            and messages[0].get("role") == "assistant"
            and (messages[0].get("content") or "").lstrip().startswith(
                _POST_SWITCH_CONTEXT_PREFIX)):
        carried = messages[0]["content"].strip()
        return (carried + "\n\n" + system_prompt, messages[1:])
    return (system_prompt, messages)


def _generate_chat_with_answer_fallback(
    system_prompt: str,
    messages: list,
    model_name: str,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    min_chars: int = 20,
) -> Tuple[Optional[str], str]:
    """Multi-turn variant — same semantics as _generate_with_answer_fallback
    but uses generate_chat() under the hood.
    """
    eff_system, eff_messages = _project_for_llm(system_prompt, messages)

    def _try(m):
        try:
            r = generate_chat(
                system_prompt=eff_system,
                messages=eff_messages,
                model_name=m,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return (r, None) if not _is_empty_answer(r, min_chars=min_chars) else (None, "empty/short output")
        except Exception as e:
            return (None, repr(e))

    text, err = _try(model_name)
    if text is not None:
        return text, model_name
    print(f"[ANSWER FALLBACK] primary={model_name} failed: {err}")

    if ANSWER_FALLBACK_MODEL == model_name:
        return None, model_name

    text, err = _try(ANSWER_FALLBACK_MODEL)
    if text is not None:
        print(f"[ANSWER FALLBACK] succeeded with {ANSWER_FALLBACK_MODEL}")
        return text, ANSWER_FALLBACK_MODEL
    print(f"[ANSWER FALLBACK] fallback={ANSWER_FALLBACK_MODEL} also failed: {err}")
    return None, ANSWER_FALLBACK_MODEL


def _fallback_footer(requested_model: str, used_model: str) -> str:
    """One-line italic footer appended when fallback fired (so the user is
    not silently misled about which model produced the response)."""
    if used_model == requested_model:
        return ""
    return _FALLBACK_FOOTER_TEMPLATE.format(used=used_model, requested=requested_model)


# Loose regex: tolerate leading whitespace, markdown emphasis (**, __, *,
# _), markdown header marks (#), blockquote (>), bullet chars (-, •), and
# the full-width space (U+3000). Some LLMs wrap the banner in **...** or
# prefix it with a list marker.
_TIER_LINE = re.compile(
    r"^[\s\*_#>\-　 •​]{0,15}EVIDENCE\s+TIER\s*[:：]",
    re.IGNORECASE,
)
_CITE_MARKER = re.compile(r"\[(\d+)(?:\s*,\s*\d+)*\]")
_CITE_NUMBER = re.compile(r"(\d+)")

# Locates the LLM's trailing "SOURCES" / "SOURCES:" header line. Used both
# to union SOURCES-only citations into the cited set (partition_cited_and_retrieved)
# and to strip the textual list from the displayed reply (strip_sources_block),
# since the UI panel below the message already enumerates every cited chunk.
_SOURCES_HEADER = re.compile(r"(?im)^\s*#{0,4}\s*SOURCES\s*:?\s*$")
_SOURCES_LIST_ITEM = re.compile(r"^\s*\[(\d+)\]")
_SOURCES_ITEM_LINE = re.compile(r"^\s*\[\d+\][^\n]*$")


_TIER_LINE_MULTILINE = re.compile(
    r"(?im)^[\s\*_#>\-　 •​]{0,20}EVIDENCE\s+TIER\s*[:：][^\n]*",
)


def strip_tier_banner(text: str) -> str:
    """Strip EVERY 'EVIDENCE TIER: ...' line from the response body.

    The frontend renders its own colored tier badge from the response
    `tier` field — that is the SOLE banner the user should see. The LLM
    is instructed by the system-prompt format to emit a textual banner
    too, which visually duplicates the colored badge. We strip all of
    them here so there's exactly one banner in the UI.

    Uses re.finditer with MULTILINE so it catches banners anywhere in
    the response, including markdown-wrapped variants (`**EVIDENCE TIER:
    STRONG**`, `# EVIDENCE TIER: ...`, etc.) per the broad character
    class in _TIER_LINE_MULTILINE.
    """
    if not text:
        return text
    matches = list(_TIER_LINE_MULTILINE.finditer(text))
    if not matches:
        return text

    new_text = text
    stripped = 0
    # Process from end backwards so positions stay valid as we splice.
    for m in reversed(matches):
        line_end = new_text.find("\n", m.start())
        delete_end = line_end + 1 if line_end != -1 else len(new_text)
        new_text = new_text[: m.start()] + new_text[delete_end:]
        stripped += 1

    # Trim any leading blank lines left behind by the splice.
    new_text = new_text.lstrip("\n")

    print(
        f"[STRIP TIER BANNER] stripped {stripped} banner line(s); "
        f"raw_first_150={text[:150]!r}"
    )
    return new_text


# Backwards-compatible alias — the original adjacent-dedupe name is kept
# so the 5 existing call sites don't need to change. The behavior is
# now "strip ALL banner lines" since the frontend renders the badge.
def dedupe_tier_banner(text: str) -> str:
    return strip_tier_banner(text)


# Tier labels the tier prompts make the LLM write ("**Evidence:** MODERATE").
_EVIDENCE_LABEL_RE = re.compile(
    r"(?im)^[\s\*_#>\-]{0,20}evidence(?:\s+(?:tier|level|strength))?[\s\*_]*[:：][\s\*_]*"
    r"(?:STRONG|MODERATE|WEAK|NONE)\b[^\n]*\n?",
)
# Startup's tier-specific italic grounding notes ("*Direct BFT literature exists ...*").
_GROUNDING_NOTE_RE = re.compile(
    r"(?im)^[\s>\*_]*(?:Direct|Some|No direct) BFT literature exists[^\n]*\n?",
)


def strip_tier_labels_for_ablation(text: str) -> str:
    """SKIP_TIER only: remove every tier banner or label so the reply carries no grade."""
    if not text:
        return text
    text = _EVIDENCE_LABEL_RE.sub("", strip_tier_banner(text))
    return _GROUNDING_NOTE_RE.sub("", text).lstrip("\n")


# ─────────────────────────────────────────────────────────────────────
# Cooperative cancellation
# ─────────────────────────────────────────────────────────────────────
# The /chat / /edit_retry / /retry handlers in webapp/main.py arm an
# asyncio.Event on session["_cancel_event"] before invoking the turn
# function. POST /cancel sets the event. Turn handlers call
# _check_cancel() at every stage boundary; if the event is set, they
# raise CancelledTurn which the /chat handler catches and turns into
# a no-persist "stopped" reply.
#
# This is cooperative (between stages), not preemptive. A single
# in-flight LLM round-trip will still complete because the OpenAI /
# Anthropic / DeepSeek sync clients don't expose a stop signal —
# fixing that needs an async-client refactor (roadmap P2.1).

class CancelledTurn(Exception):
    """Raised by _check_cancel() when the session's stop flag fires."""
    pass


def _check_cancel(session: dict) -> None:
    """Cheap probe — one dict lookup + one bool. Drop at every stage
    boundary in the turn handlers so a user clicking stop has a place
    to be honored.
    """
    ev = session.get("_cancel_event")
    if ev is not None and ev.is_set():
        raise CancelledTurn()


def _evidence_tier_from_chunks(chunks: list) -> str:
    """Map a list of retrieved+filtered RAG chunks to an evidence
    tier label. Used by troubleshoot's emergency / diagnosis branches
    so their banner reads "Evidence: Strong / Moderate / Weak / None"
    — identical to startup and maintenance.

    Heuristic:
      - 0 chunks                                  → NONE
      - ≥ 4 chunks AND top rerank_score ≥ 0.55    → STRONG
      - ≥ 2 chunks                                → MODERATE
      - 1 chunk                                   → WEAK
    """
    if not chunks:
        return "NONE"
    top = 0.0
    if isinstance(chunks[0], dict):
        try:
            top = float(chunks[0].get("rerank_score", 0.0))
        except (TypeError, ValueError):
            top = 0.0
    n = len(chunks)
    if n >= 4 and top >= 0.55:
        return "STRONG"
    if n >= 2:
        return "MODERATE"
    return "WEAK"


def partition_cited_and_retrieved(response_text: str, chunks: list):
    """Split chunks into (cited, retrieved_not_cited).

    `cited`: chunks whose 1-based index appears as [N] either inline in
        the response body OR in the LLM's trailing "SOURCES:" block. The
        union catches cases where the model summarizes citations only at
        the end without inline markers. Each cited chunk gets
        `display_index` set to the [N] number used.
    `retrieved_not_cited`: chunks that were given to the LLM but it did
        NOT cite. We surface these for transparency — so the user can
        see what was retrieved AND what got filtered or unused by the
        LLM, instead of just "0 sources" when citation discipline
        suppressed all citations.
    """
    if not chunks:
        return [], []
    cited_nums = set()
    for m in _CITE_MARKER.finditer(response_text or ""):
        for nm in _CITE_NUMBER.findall(m.group(0)):
            try:
                cited_nums.add(int(nm))
            except ValueError:
                continue
    # Union with the LLM's trailing "SOURCES:" block. The LLM sometimes
    # declares chunks there without using them inline; treat that as a
    # cited signal too so the panel matches the textual SOURCES list.
    header = _SOURCES_HEADER.search(response_text or "")
    if header:
        tail_lines = (response_text[header.end():]).splitlines()[:50]
        for line in tail_lines:
            if not line.strip():
                continue
            if line.lstrip().startswith(("#", "===", "---", "═")):
                break
            m2 = _SOURCES_LIST_ITEM.match(line)
            if m2:
                try:
                    cited_nums.add(int(m2.group(1)))
                except ValueError:
                    pass
    cited = []
    retrieved_not_cited = []
    for i, c in enumerate(chunks, 1):
        c_copy = dict(c)
        c_copy["display_index"] = i
        if i in cited_nums:
            cited.append(c_copy)
        else:
            retrieved_not_cited.append(c_copy)
    return cited, retrieved_not_cited


# Captures every citation form that survives verify_quote_citations:
#   [n]          plain
#   [n, m, ...]  multi-citation (comma-separated)
#   [n?]         unverified
#   [n, m?]      multi-citation + unverified
# Group 1 = numeric payload; group 2 = optional trailing "?".
_CITE_GROUP_FULL = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)(\??)\]")


def renumber_citations_in_order(text: str, cited_chunks: list):
    """Renumber inline citations by order of first appearance.

    Academic-paper convention: the first chunk cited in the response body
    becomes `[1]`, the next newly-cited chunk becomes `[2]`, etc. The
    inline `[n]` markers and the `display_index` on every cited chunk
    are rewritten in lockstep so the panel and the body agree.

    Chunks that ended up in `cited_chunks` only because their index
    appeared in the LLM's trailing SOURCES block (Fix 2's union, with
    that block already stripped from `text`) are appended after all
    inline-cited chunks, in original chunk order.

    A citation marker referring to a number that is not in the cited
    set (e.g., an out-of-range hallucination the verifier left as-is)
    is preserved untouched — we never half-rewrite a marker.

    Returns `(new_text, new_cited_chunks)`.
    """
    if not text or not cited_chunks:
        return text, cited_chunks

    cited_old_indices = {
        c.get("display_index") for c in cited_chunks
        if c.get("display_index") is not None
    }

    # 1) First-appearance order of inline numbers (only counting numbers
    #    that are actually in the cited set; out-of-range numbers are
    #    skipped here AND left untouched in the rewrite step below).
    order = []
    seen = set()
    for m in _CITE_GROUP_FULL.finditer(text):
        for raw in m.group(1).split(","):
            try:
                n_int = int(raw.strip())
            except ValueError:
                continue
            if n_int in cited_old_indices and n_int not in seen:
                seen.add(n_int)
                order.append(n_int)

    # 2) Append SOURCES-only declared chunks (cited but never inline),
    #    in original chunk position so ordering stays deterministic.
    for c in cited_chunks:
        old = c.get("display_index")
        if old is not None and old not in seen:
            seen.add(old)
            order.append(old)

    mapping = {old: new for new, old in enumerate(order, 1)}

    # 3) Rewrite every citation marker. If any number in a group isn't
    #    in the mapping, leave the whole marker unchanged. Numbers
    #    inside a grouped marker are sorted ascending so [4, 1] renders
    #    as [1, 4] — paper-style "smaller first" convention.
    def _replace(m):
        suffix = m.group(2) or ""
        new_nums = []
        for raw in m.group(1).split(","):
            try:
                n_int = int(raw.strip())
            except ValueError:
                return m.group(0)
            new_idx = mapping.get(n_int)
            if new_idx is None:
                return m.group(0)
            new_nums.append(new_idx)
        new_nums.sort()
        return "[" + ", ".join(str(n) for n in new_nums) + suffix + "]"

    new_text = _CITE_GROUP_FULL.sub(_replace, text)

    # 4) Reorder cited_chunks to match the new numbering; rewrite each
    #    chunk's display_index. Chunks whose old display_index isn't in
    #    `order` (shouldn't happen, but defensive) are dropped.
    by_old = {c.get("display_index"): c for c in cited_chunks}
    new_cited = []
    for new_idx, old in enumerate(order, 1):
        src = by_old.get(old)
        if src is None:
            continue
        chunk = dict(src)
        chunk["display_index"] = new_idx
        new_cited.append(chunk)

    return new_text, new_cited


# Run regex for the adjacent-marker reorder pass. Matches 2+ consecutive
# citation markers separated only by horizontal whitespace (spaces / tabs).
# A run spanning a newline would imply different paragraphs, so we don't
# treat that as "adjacent".
_CITE_RUN = re.compile(
    r"\[\d+(?:\s*,\s*\d+)*\??\]"
    r"(?:[ \t]*\[\d+(?:\s*,\s*\d+)*\??\])+"
)
_CITE_SINGLE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)(\??)\]")


def reorder_adjacent_citations(text: str) -> str:
    """Sort runs of adjacent citation markers so the smaller (lowest
    min number) one comes first. Handles runs of any length — `[1][5][4]`
    settles to `[1][4][5]` in a single pass. Within-group order
    (`[5, 4]` → `[4, 5]`) is handled separately inside
    renumber_citations_in_order.

    The previous pair-based bubble sort using re.sub failed on 3+ runs
    because re.sub never re-scans across an already-matched region: it
    would consume `[1][5]` (no swap needed, 1<5), advance past `[5]`,
    and leave the trailing `[4]` un-paired. This run-based pass parses
    the entire adjacent run in one shot and sorts every marker in it.
    """
    if not text:
        return text

    def _min_num(nums_str: str) -> int:
        return min(int(x.strip()) for x in nums_str.split(","))

    def _sort_run(m):
        run_text = m.group(0)
        markers = [sub.group(0) for sub in _CITE_SINGLE.finditer(run_text)]
        try:
            markers.sort(
                key=lambda mk: _min_num(_CITE_SINGLE.match(mk).group(1))
            )
        except (ValueError, AttributeError):
            return run_text
        # Emit back-to-back; collapsing any inter-marker whitespace is
        # acceptable since adjacent citations conventionally render
        # without spaces between superscripts.
        return "".join(markers)

    return _CITE_RUN.sub(_sort_run, text)


# Heading-line for a reference-list block: a short label ending in
# ":" — covers SOURCES, "Species-specific evidence", "General BFT
# principles", "Reported-in citations", "References", "Citations",
# and any future LLM-emitted heading of the same shape.
_REF_HEADING = re.compile(r"^\s*#{0,4}\s*[A-Za-z][^\n]{0,80}:\s*$")
# Bare-keyword variant — LLM sometimes emits the SOURCES list under a
# single all-caps word (no colon, no markdown). Restricted to a known
# vocabulary so we don't accidentally strip ordinary paragraphs that
# happen to be followed by a bracketed citation.
_REF_HEADING_BARE = re.compile(
    r"^\s*#{0,4}\s*[*_]{0,2}\s*"
    r"(?:SOURCES?|REFERENCES?|CITATIONS?|"
    r"EVIDENCE|BIBLIOGRAPHY|"
    r"CITED\s+SOURCES?|"
    r"REPORTED[\s-]+IN(?:\s+CITATIONS?)?)"
    r"\s*[*_]{0,2}\s*$",
    re.IGNORECASE,
)
_REF_ITEM    = re.compile(r"^\s*\[\d+\]")

# Decorative horizontal-rule lines (═══, ===, ---, ___). The LLM
# occasionally emits these between sections; in a chat layout they're
# heavy and clutter the reading flow. Markdown's own <hr> would also
# render as a thick line.
_DIVIDER_LINE = re.compile(r"(?m)^\s*[═=─_-]{3,}\s*$")


def strip_ascii_dividers(text: str) -> str:
    """Strip orphan horizontal-divider lines from the response body."""
    if not text:
        return text
    return _DIVIDER_LINE.sub("", text)


# Marker recognition anywhere in the FIRST few lines of the response.
# The colon and mode tag are both optional — the LLM occasionally
# emits bare "OUT_OF_SCOPE" without the ":<mode>" suffix and lets the
# surrounding prose name the target mode. The marker may also appear
# on line 2 or 3 if the LLM emitted an EVIDENCE TIER banner (or other
# format scaffolding) on line 1, so we use multiline + .search() to
# tolerate leading wrapper content.
_OUT_OF_SCOPE_MARKER = re.compile(
    r"(?im)^[\s\*_#>\-]*OUT[_\s-]?OF[_\s-]?SCOPE\b[:\s\-—]*([A-Za-z][\w-]*)?",
)
_OUT_OF_SCOPE_MODE_HINT = re.compile(
    r"\b(startup(?:\s*planning)?|maintenance|troubleshoot(?:ing)?)\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_TOKEN_MAP = {
    "startup":         "startup",
    "maintenance":     "maintenance",
    "troubleshoot":    "troubleshoot",
    "troubleshooting": "troubleshoot",
}


def detect_out_of_scope(answer: str) -> Optional[str]:
    """If the LLM emitted OUT_OF_SCOPE as the start of its reply,
    return the suggested mode ('startup' / 'maintenance' /
    'troubleshoot'). Otherwise None.

    Accepts the three variants the LLM is observed to emit:
      (a) OUT_OF_SCOPE: startup            ← intended format
      (b) OUT_OF_SCOPE startup             ← no colon
      (c) OUT_OF_SCOPE                     ← bare marker; infer mode
                                              from a keyword in the
                                              next ~200 chars
    """
    if not answer:
        return None
    # Scan the first ~600 chars (covers the case where the LLM emitted
    # an EVIDENCE TIER / heading line BEFORE the marker — the OUT_OF_SCOPE
    # token may live on line 2 or 3 instead of line 1).
    head = answer.lstrip()[:600]
    m = _OUT_OF_SCOPE_MARKER.search(head)
    if not m:
        return None
    tag = (m.group(1) or "").lower()
    if tag in _OUT_OF_SCOPE_TOKEN_MAP:
        return _OUT_OF_SCOPE_TOKEN_MAP[tag]
    # Bare OUT_OF_SCOPE — scan the next 200 chars for a mode keyword.
    rest = head[m.end():][:200]
    hint = _OUT_OF_SCOPE_MODE_HINT.search(rest)
    if not hint:
        return None
    tok = hint.group(1).lower()
    if "startup" in tok:
        return "startup"
    if "maintenance" in tok:
        return "maintenance"
    if "troubleshoot" in tok:
        return "troubleshoot"
    return None


_OUT_OF_SCOPE_FRIENDLY = {
    "startup":     "Startup",
    "maintenance": "Maintenance",
    "troubleshoot": "Troubleshooting",
}


def out_of_scope_reply(suggested_mode: str, current_mode: str = "") -> str:
    """Friendly response shown to the user in place of the LLM's
    OUT_OF_SCOPE marker. Renders TWO buttons:

      - [[SWITCH:<target>]]   primary, accent — switch to the suggested mode
      - [[CONTINUE:<current>]] secondary, muted — stay here and answer anyway

    The user picks. Both markers are plain text so they survive
    persistence + reload + cache; the frontend turns them into
    buttons via `decorateSwitchMarkers`.
    """
    target_label = _OUT_OF_SCOPE_FRIENDLY.get(suggested_mode, suggested_mode)
    if current_mode:
        current_label = _OUT_OF_SCOPE_FRIENDLY.get(current_mode, current_mode)
        return (
            f"This question might fit **{target_label}** mode better "
            f"than the current **{current_label}** mode. Up to you:\n\n"
            f"[[SWITCH:{suggested_mode}]] [[CONTINUE:{current_mode}]]"
        )
    # Back-compat path: no current_mode passed → original single-button
    # behavior (only Switch).
    return (
        f"This question looks like it belongs in **{target_label}** mode, "
        f"not the current one. Want me to switch and continue there?\n\n"
        f"[[SWITCH:{suggested_mode}]]"
    )


def _strip_out_of_scope_marker(answer: str) -> str:
    """Remove leading OUT_OF_SCOPE marker line(s) from an LLM reply
    so what remains can be rendered as the actual answer. Used when
    post-Switch suppression overrides the redirect: the user already
    chose this mode, so we must not show a second redirect to them.
    """
    if not answer:
        return answer
    lines = answer.splitlines()
    keep_from = 0
    for i, line in enumerate(lines):
        stripped = line.strip().lstrip("*_#>- ").strip()
        if _OUT_OF_SCOPE_MARKER.match(stripped):
            keep_from = i + 1
        elif stripped == "":
            if keep_from == i:
                keep_from = i + 1
            else:
                break
        else:
            break
    cleaned = "\n".join(lines[keep_from:]).strip()
    if len(cleaned) < 40:
        return (
            "Let me take this in the current mode. Could you share a "
            "bit more about your system so I can give a specific answer?"
        )
    return cleaned


# Tolerant match for the standard "ready to draft?" confirmation
# question, so we can subtract it before checking for OTHER questions.
_CONFIRM_PHRASE_RE = re.compile(
    r"(did i get this right|any corrections|is (this|that) correct|"
    r"anything (to correct|i missed|else)|corrections before i draft|"
    r"have i (got|captured) (this|everything))[^?\n]*\?",
    re.IGNORECASE,
)


def _intake_still_asking(answer: str) -> bool:
    """True when the reply emits INTAKE_COMPLETE_MARKER but ALSO still
    contains open clarifying questions — i.e. the model contradicted
    itself by gathering AND completing in one turn. We detect this by
    removing the marker and the standard confirmation question, then
    checking whether any question mark remains in the body."""
    if not answer or INTAKE_COMPLETE_MARKER not in answer:
        return False
    body = answer.replace(INTAKE_COMPLETE_MARKER, "")
    body = _CONFIRM_PHRASE_RE.sub("", body)
    return "?" in body


# ────────────────────────────────────────────────────────────────────
# Leaving intake with partial information
# ────────────────────────────────────────────────────────────────────
# Intake must not trap a user who has nothing more to give. Once the
# system has asked at least once, a bare acknowledgement, "I don't have
# that", or a direct request for advice moves on to the answer, as does
# reaching the turn cap. Hardcoded refusals and the NONE tier still apply
# on the answer path.
INTAKE_MAX_TURNS = 4
_ACK_ONLY = {"yes", "y", "yeah", "yep", "ok", "okay", "sure", "correct", "right", "fine"}
_WANTS_ANSWER_RE = re.compile(
    r"\b(what (do|would|should) (you|i)\b[^.?!]*\b(think|recommend|suggest|do)\b|"
    r"what specific action|your (best|recommendation|advice)|"
    r"just (tell|give)|go ahead|based on what i)",
    re.IGNORECASE,
)
_NO_DATA_RE = re.compile(
    r"\b(did not|didn'?t|do not|don'?t|haven'?t|have not|not)\s+"
    r"(have|measure|measured|know|sure|test|tested|record|recorded)\b|"
    r"\bno (data|idea|readings?|measurements?)\b",
    re.IGNORECASE,
)
PARTIAL_INTAKE_NOTE = (
    "\n\n--- PARTIAL INTAKE ---\n"
    "The user could not supply every intake field, or asked you to proceed. "
    "Do NOT ask for more details first. Give your recommendation now from "
    "the evidence provided, using general ranges where a value is unknown. "
    "List your assumptions, and say which missing values would change the "
    "advice."
)
RECAP_NOTE = (
    "\n\n--- RECOMMENDATION REQUEST ---\n"
    "The user is asking for your recommendation. Restate your conclusion and "
    "the specific actions from your earlier answer in this conversation, "
    "keeping its citation numbers. Do not ask for readings first and do not "
    "decline."
)


def _prior_user_turns(history: list) -> int:
    return sum(1 for t in history if t["role"] == "user" and not t.get("meta", False))


def _user_wants_answer(user_msg: str) -> bool:
    text = user_msg.strip()
    if text.lower().rstrip(".!") in _ACK_ONLY or _WANTS_ANSWER_RE.search(text):
        return True
    return (len(text.split()) <= 12 and not re.search(r"\d", text)
            and bool(_NO_DATA_RE.search(text)))


def intake_should_proceed(user_msg: str, prior_user_turns: int) -> bool:
    """True when intake should stop asking and answer with what it has."""
    if prior_user_turns < 1:
        return False
    return prior_user_turns >= INTAKE_MAX_TURNS or _user_wants_answer(user_msg)


# ────────────────────────────────────────────────────────────────────
# Pre-retrieval scope classifier
# ────────────────────────────────────────────────────────────────────
# A fast LLM call that runs BEFORE RAG retrieval. If the question
# clearly belongs in a different mode, we short-circuit to the canned
# redirect (Switch button) without spending seconds on a wasted
# retrieve + rerank + answer cycle.

_SCOPE_CHECK_SYSTEM_PROMPT = (
    "You are a scope classifier for a Biofloc Technology (BFT) assistant "
    "that operates in three modes:\n\n"
    "- startup: planning, designing, or just-now establishing a NEW "
    "biofloc system. Covers BOTH (a) production systems for shrimp/fish, "
    "AND (b) animal-free reactors / inoculum reactors / biofloc-"
    "maturation reactors fed with NH4Cl + organic carbon. Typical "
    "signals: \"I'm setting up...\", \"I want to build...\", \"I'm "
    "about to start...\", \"what should my initial dosing/setpoints/"
    "protocol be?\", \"what readings should I watch in the first 2-3 "
    "weeks?\", \"how do I get floc to form?\", \"C/N target during "
    "establishment\".\n\n"
    "- maintenance: routine day-to-day operations of a STABLE running "
    "system whose current readings are WITHIN normal target ranges. "
    "Procedural advice (\"what should I do today?\", \"when to dose "
    "next?\", \"should I exchange water now?\"). NOT for diagnosing "
    "deviated parameters.\n\n"
    "- troubleshoot: an OBSERVED parameter deviation, anomaly, symptom, "
    "or sustained adverse trend in the user's CURRENT or RECENT "
    "readings. The user reports specific deviated numbers or visible "
    "problems. Examples: \"TAN climbed to 3 mg/L\", \"pH has been "
    "dropping for a week\", \"shrimp are lethargic\", \"NO2 stuck > 4 "
    "mg/L\", \"SV30 ballooned to 300 mL/L\".\n\n"
    "Decision rule (apply IN ORDER):\n"
    "1. Does the user describe an OBSERVED PROBLEM in current/recent "
    "data (specific deviated readings, observed symptoms, sustained "
    "adverse trend)?  -> troubleshoot.\n"
    "2. Otherwise, is the user PLANNING / DESIGNING / ESTABLISHING / "
    "asking about the FIRST FEW WEEKS of a new system (with or without "
    "animals)?  -> startup.\n"
    "3. Otherwise, is the user asking PROCEDURAL questions about a "
    "stable running system whose readings are at target?  -> "
    "maintenance.\n\n"
    "Important:\n"
    "- \"What should I monitor / what setpoints / how to begin\" are "
    "STARTUP questions, not troubleshoot — even though they mention "
    "parameter names.\n"
    "- \"Get floc forming as quickly as possible\" during setup is a "
    "STARTUP planning question, NOT a troubleshoot problem.\n\n"
    "Given the current mode and the user's message, decide whether the "
    "current mode is correct.\n\n"
    "Reply with ONE WORD only:\n"
    "- IN_SCOPE       - current mode is correct\n"
    "- startup        - should be handled in startup mode instead\n"
    "- maintenance    - should be handled in maintenance mode instead\n"
    "- troubleshoot   - should be handled in troubleshoot mode instead\n\n"
    "No explanation. One word only."
)


def _topic_message_for_scope_check(user_msg: str, history: list) -> str:
    """A 'yes' / 'sure' confirmation carries no topic signal — fall
    back to the most recent earlier user message with substance so
    the classifier scores the actual question, not the confirmation.
    """
    if len((user_msg or "").strip()) >= 20:
        return user_msg
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            c = (turn.get("content") or "").strip()
            if len(c) >= 20 and c != (user_msg or "").strip():
                return c
    return user_msg


def prevalidate_turn_scope(
    session: dict, user_msg: str, current_mode: str, model: str,
) -> Optional[str]:
    """Fast top-of-turn scope check. Runs at the start of every turn
    handler (startup_turn / maintenance_turn / troubleshoot_turn).
    Returns the suggested target mode if the user's message belongs
    in a different mode, None otherwise.

    Skipped on the immediate post-Switch turn (`_suppress_oos_once`
    is set) — the user just deliberately chose this mode; do not
    bounce them right back. The flag is NOT popped here; the
    post-LLM gate later in the same turn consumes it.

    Exceptions in the classifier call fall through to None so a
    transient LLM failure can't deadlock a normal turn.
    """
    if session.get("_suppress_oos_once"):
        return None

    # Skip the pre-LLM classifier on follow-up turns. Once the user
    # has engaged with this mode (≥ 1 prior assistant turn in the
    # session history), subsequent messages are part of an ongoing
    # conversation — typically answers to the assistant's intake
    # questions. The classifier sees just the current message with
    # no context, so a long intake-answer mentioning "initial start",
    # "inoculated", "molasses dosing", "C:N", "water exchange" gets
    # mis-classified as startup. Genuine mid-conversation topic
    # shifts are still caught by the post-LLM detect_out_of_scope
    # marker, where the answer LLM has full history context.
    history = session.get("history") or []
    prior_assistant_turns = sum(
        1 for m in history
        if m.get("role") == "assistant" and not m.get("meta")
    )
    if prior_assistant_turns >= 1:
        return None

    topic = _topic_message_for_scope_check(
        user_msg, history
    )
    try:
        raw = generate(
            system_prompt=_SCOPE_CHECK_SYSTEM_PROMPT,
            user_prompt=(
                f"Current mode: {current_mode}\n"
                f"User message: {topic}\n\nAnswer:"
            ),
            model_name="gpt-mini",
            max_tokens=8,
            temperature=0.0,
        ) or ""
    except Exception:
        return None
    tok = raw.strip().lower().split()[0] if raw.strip() else ""
    if tok in ("in_scope", "in-scope", "inscope", ""):
        return None
    suggested = _OUT_OF_SCOPE_TOKEN_MAP.get(tok)
    if suggested is None or suggested == current_mode:
        return None
    # Anti-ping-pong: if the classifier wants to send the user BACK
    # to the mode they JUST escaped from via a Switch click, suppress.
    # The user explicitly chose the current mode; the classifier's
    # verdict on a borderline case can't override that decision.
    switched_from = session.get("_switched_from_mode")
    if switched_from and suggested == switched_from:
        print(
            f"[PING-PONG GUARD] suppressed redirect: "
            f"current={current_mode!r} -> suggested={suggested!r} "
            f"which is the user's source mode"
        )
        return None
    return suggested


# Default model for the prior-conversation summary. Fast + cheap; we
# don't need the full power of the user's chosen answering model.
_SUMMARIZER_MODEL = "gpt-mini"

_SUMMARIZER_SYSTEM_PROMPT = (
    "You are a brief-summary assistant. Read the dialogue and respond "
    "with ONE OR TWO short sentences capturing only system / "
    "operational details the user disclosed (species, system volume, "
    "salinity, day in cycle, current readings, recent interventions, "
    "and the user's original question intent). Do NOT diagnose, do NOT "
    "plan, do NOT recommend. If the dialogue contains no useful "
    "operational context worth carrying to a different mode, respond "
    "with the single word: NONE"
)


def summarize_conversation_for_mode_switch(session: dict) -> str:
    """Produce a ≤2 sentence summary of the prior conversation, suitable
    for carrying as `prior_context` into the new mode after a Switch.
    Returns "NONE" when there's nothing useful to carry.
    """
    history = session.get("history") or []
    # Keep only user + assistant turns; skip any synthetic notes.
    convo_lines = []
    for turn in history[-12:]:  # last 12 turns is plenty
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if not content or role not in ("user", "assistant"):
            continue
        convo_lines.append(f"{role.upper()}: {content[:800]}")
    if not convo_lines:
        return "NONE"
    user_prompt = "Dialogue:\n" + "\n\n".join(convo_lines) + "\n\nSummary:"
    try:
        raw = generate(
            system_prompt=_SUMMARIZER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model_name=_SUMMARIZER_MODEL,
            max_tokens=200,
            temperature=0.0,
        ) or ""
    except Exception as e:
        print(f"[summarize_for_mode_switch] backend error: {e}")
        return "NONE"
    text = raw.strip().split("\n")[0].strip()  # first non-empty line
    if not text or text.upper() == "NONE":
        return "NONE"
    return text[:400]   # cap length defensively


# Defensive regex catches SOURCES blocks the line-walker misses
# (parenthesized headings like "SOURCES (in order cited)", divider
# lines between heading and first item, indented continuation lines
# of an [N] item, etc.). Anchored on a whole-line heading match so
# it can't accidentally fire on inline citation prose. Runs as a
# second pass after the conservative line-walker.
_SOURCES_BLOCK_FALLBACK = re.compile(
    r"(?im)"
    r"^[\s\*_#>\-]*"                                     # markdown decoration
    r"(?:SOURCES?|REFERENCES?|CITATIONS?|"
    r"CITED\s+SOURCES?|"
    r"REPORTED[\s-]+IN(?:\s+CITATIONS?)?|"
    r"BIBLIOGRAPHY)"                                     # heading keyword
    r"\b[^\n]{0,80}\n"                                   # rest of heading line (clarifier ok)
    r"(?:\s*\n)*"                                        # optional blank lines
    r"(?:^[\s\*_>\-]*\[\d+\][^\n]*\n"                    # an [N] item line
    r"(?:^[ \t][^\n]*\n)*)+"                             # plus any indented continuation
)


def strip_sources_block(text: str) -> str:
    """Remove every "heading + [N] item list" reference block from the
    response body. Catches:
        SOURCES: …
        Species-specific evidence: …
        General BFT principles: …
        Reported-in citations: …
        References: …
        SOURCES (no colon) followed by [N] items
        SOURCES (in order cited) etc. with parenthesized clarifier
        SOURCES followed by ASCII divider + [N] items
    plus any future variant. The per-source panel below each assistant
    message already lists every cited chunk, so these blocks are
    redundant noise in the prose.

    Two-pass strip: (1) conservative line-walker for well-formed
    blocks, (2) defensive regex pass for edge-case variants.
    """
    if not text:
        return text
    text = _strip_sources_block_walker(text)
    text = _SOURCES_BLOCK_FALLBACK.sub("", text)
    text = text.rstrip()
    return text + "\n" if text else text


def _strip_sources_block_walker(text: str) -> str:
    """Pass 1 — line-by-line walker. Conservative: only strips when a
    recognized heading is immediately followed (after optional blank
    lines) by one or more contiguous `[N]` item lines."""
    if not text:
        return text
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        if _REF_HEADING.match(lines[i]) or _REF_HEADING_BARE.match(lines[i]):
            # Skip blank lines between heading and first [N] item.
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and _REF_ITEM.match(lines[j]):
                # Walk to end of the block: contiguous [N] + blank lines.
                end = j
                while end < len(lines):
                    if _REF_ITEM.match(lines[end]):
                        end += 1
                    elif not lines[end].strip():
                        end += 1
                    else:
                        break
                # Drop heading..end-1 entirely; don't append anything.
                i = end
                continue
        out.append(lines[i])
        i += 1
    # Trim trailing blank lines so the body ends cleanly.
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + ("\n" if out else "")


# Backwards-compatible alias for the legacy single-list callers.
def filter_cited_sources(response_text: str, chunks: list) -> list:
    cited, _ = partition_cited_and_retrieved(response_text, chunks)
    return cited


# ============================================================
# Quote-grounded citation verification
# ============================================================
#
# Each citation the LLM emits is required (per CITATION_DISCIPLINE) to
# carry an inline verbatim quote: `[n: "short quote from chunk n"]`.
# This helper validates that the quoted span actually appears in chunk n
# (after light normalization to absorb whitespace and unicode quote/dash
# variation). Verified citations are rewritten to clean `[n]` and the
# quote is attached to the chunk dict so the UI can display "Supports:
# ...quote...". Unverified citations are rewritten to `[n?]` so the
# frontend can render them as a red warning superscript.

_CITE_QUOTED = re.compile(r'\[(\d+)\s*:\s*"([^"\n]{1,400})"\]')

# Mapping table for unicode -> ASCII normalization used by the
# substring check. Smart quotes and dashes often differ between the
# LLM's quote (which gets re-typed in standard markdown punctuation) and
# the chunk text extracted from PDFs (which preserves typographic
# variants). Fold both sides to a common form before comparison.
_QUOTE_FOLD = str.maketrans({
    "“": '"', "”": '"',  # curly double quotes
    "‘": "'", "’": "'",  # curly single quotes
    "–": "-", "—": "-", "―": "-",  # en/em dashes
    "‐": "-", "‑": "-", "‒": "-",  # hyphen variants
    " ": " ",  # non-breaking space
    "​": "",   # zero-width space
})

_WS_RUN = re.compile(r"\s+")


def _normalize_for_substring(text: str) -> str:
    if not text:
        return ""
    folded = text.translate(_QUOTE_FOLD).casefold()
    return _WS_RUN.sub(" ", folded).strip()


def verify_quote_citations(answer_text: str, chunks: list):
    """Validate every `[n: "quote"]` citation against chunk n's text.

    Returns (rewritten_answer_text, stats_dict). Mutates each chunk dict
    to add a `verified_quotes: list[str]` field listing the original
    (un-normalized) quotes that grounded against it.

    Verified citations are rewritten to plain `[n]`. Unverified ones are
    rewritten to `[n?]`. Citations the LLM emitted without the quoted
    form (bare `[n]`) are left untouched — backwards-compatible.
    """
    if not answer_text:
        return answer_text, {"verified": 0, "unverified": 0, "total": 0}

    normalized_chunks = [
        _normalize_for_substring(c.get("text") or "") for c in chunks
    ]

    # Initialize verified_quotes on every chunk so downstream code can
    # rely on the field existing.
    for c in chunks:
        c.setdefault("verified_quotes", [])

    verified_count = 0
    unverified_count = 0
    sample_failures = []

    def _replace(m: "re.Match") -> str:
        nonlocal verified_count, unverified_count
        idx_str, quote = m.group(1), m.group(2)
        try:
            idx = int(idx_str)
        except ValueError:
            return m.group(0)
        if not (1 <= idx <= len(chunks)):
            unverified_count += 1
            if len(sample_failures) < 3:
                sample_failures.append(f"[n={idx} out of range]")
            return f"[{idx_str}?]"
        normalized_quote = _normalize_for_substring(quote)
        chunk_norm = normalized_chunks[idx - 1]
        if normalized_quote and normalized_quote in chunk_norm:
            verified_count += 1
            chunks[idx - 1]["verified_quotes"].append(quote)
            return f"[{idx_str}]"
        else:
            unverified_count += 1
            if len(sample_failures) < 3:
                sample_failures.append(f"[{idx_str}: {quote[:60]!r}]")
            return f"[{idx_str}?]"

    rewritten = _CITE_QUOTED.sub(_replace, answer_text)

    total = verified_count + unverified_count
    if total:
        msg = (
            f"[QUOTE VERIFY] {verified_count}/{total} citation(s) verified, "
            f"{unverified_count} unverified"
        )
        if sample_failures:
            msg += f"; failures sample: {sample_failures}"
        print(msg)
    stats = {
        "verified": verified_count,
        "unverified": unverified_count,
        "total": total,
    }
    audit = CITE_AUDIT.get()
    if audit is not None:
        audit.append({"before": answer_text, "after": rewritten, "stats": dict(stats),
                      "chunks": [c.get("text") or "" for c in chunks]})
    return rewritten, stats


# ============================================================
# Claim-type sentence tagging (INFER / USER markers)
# ============================================================
#
# The LLM is instructed by CITATION_DISCIPLINE to mark inference and
# user-restatement sentences with `[INFER]` and `[USER]` tags at
# sentence-end. We rewrite these to unique unicode sentinels that the
# frontend then converts to badged superscripts. Sentinels (U+27EA /
# U+27EB delimiters) won't collide with markdown or any normal text.
#
# DOMPurify sanitization on the frontend allows <sup class title>
# (already widened by the quote-citation work) so the rendered badges
# pass through unmodified.

_INFER_TAG_RE = re.compile(r"\s*\[INFER\]")
_USER_TAG_RE = re.compile(r"\s*\[USER\]")

# Feature flag for the missing-citation auto-detector. Enabled in the
# iteration that targets "瞎引用" (sloppy citation) — the LLM was
# observed hiding literature claims under [USER] markers. The detector
# catches sentences with claim keywords that lack `[n]` / `[n?]` /
# `[INFER]`, and also flags `[USER]`-tagged sentences that contain
# claim keywords without a clear user-self-reference pattern.
ENABLE_MISSING_CITATION_FLAG = True

# Literature-claim keywords. Presence of any of these in a sentence
# suggests a fact-about-thresholds-ranges-standards claim that needs a
# `[n: "..."]` citation (or honest `[INFER]` if no chunk supports).
_CLAIM_KW_RE = re.compile(
    r"\b(acceptable|optimal|safe|normal|toxic|harmful|standard|threshold|"
    r"range|recommended|consensus|established|typical|generally|"
    r"literature|reported|published)\b",
    re.IGNORECASE,
)

# Patterns that indicate the sentence is genuinely about the USER's
# own input (their values, their protocol, their thresholds). When a
# [USER]-tagged sentence ALSO contains a claim keyword, we suppress
# the warning if a self-reference is present (the user is just
# restating their own protocol — legitimate [USER] use).
_USER_SELF_REF_RE = re.compile(
    r"\b(your|today's|at day \d+|since your|given your|you reported|"
    r"with your|based on your|you (?:dosed|added|set|target|maintain|"
    r"chose|reported))\b",
    re.IGNORECASE,
)

# Sentence splitter — tolerant of "e.g.", "mg/L.", "L. vannamei", etc.
# False splits affect only detector granularity, not correctness.
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# Defensive stripper for any stray [INFER] / [USER] / [?] / ⟪...⟫
# markers in the LLM output. The prompt no longer asks for them, but
# LLMs sometimes echo old patterns; we scrub these so only [n] and
# [n?] citation markers remain user-visible.
_LEGACY_MARKERS_RE = re.compile(
    r"\s*(?:\[\s*INFER\s*\]|\[\s*USER\s*\]|\[\s*\?\s*\]|⟪(?:INFER|USER|MISSING)⟫)",
    re.IGNORECASE,
)


# A citation bracket carrying a non-numeric tag after a , or ; — e.g.
# [5, general], [5, analog: Litopenaeus vannamei], [5, general; 6, general].
# Plain [n], [n, m], [n?], and the quoted form [n: "quote"] are NOT matched
# (they have no comma/semicolon-led token), so they pass through untouched.
_TAGGED_CITE_RE = re.compile(r"\[\s*\d+(?:\s*[,;]\s*[^\]\n]+)\s*\]")


def _strip_citation_tags(text: str) -> str:
    """Reduce a tagged citation to its plain numeric form, keeping only
    the integer indices: [5, general] -> [5];
    [5, general; 6, general] -> [5, 6]; [5, analog: X] -> [5].
    A legit multi-numeric citation [5, 6] is preserved unchanged.
    """
    def _repl(m):
        nums = [t.strip() for t in re.split(r"[,;]", m.group(0)[1:-1])
                if t.strip().isdigit()]
        return "[" + ", ".join(nums) + "]" if nums else m.group(0)
    return _TAGGED_CITE_RE.sub(_repl, text)


def strip_legacy_markers(text: str) -> str:
    """Remove stray [INFER], [USER], [?], or ⟪INFER⟫/⟪USER⟫/⟪MISSING⟫
    markers from the response, and normalize tagged citations like
    [n, general] down to plain numeric [n]. Only [n] / [n, m] / [n?]
    citation markers should remain user-visible.
    """
    if not text:
        return text
    text = _LEGACY_MARKERS_RE.sub("", text)
    text = _strip_citation_tags(text)
    return text


def annotate_sentence_tags(text: str):
    """Convert `[INFER]` / `[USER]` markers to unicode sentinels.

    The frontend's decorateCitations() picks up ⟪INFER⟫ and ⟪USER⟫
    and replaces them with badged superscripts. We use unicode
    sentinels (not HTML) so the answer text remains plain through the
    markdown -> HTML pipeline (marked.js handles unicode as text).
    """
    if not text:
        return text, {"inferred": 0, "user_echo": 0}

    inferred = len(_INFER_TAG_RE.findall(text))
    user_echo = len(_USER_TAG_RE.findall(text))

    rewritten = _INFER_TAG_RE.sub("⟪INFER⟫", text)
    rewritten = _USER_TAG_RE.sub("⟪USER⟫", rewritten)

    if inferred or user_echo:
        print(f"[CLAIM TAGS] inferred={inferred} user_echo={user_echo}")

    return rewritten, {"inferred": inferred, "user_echo": user_echo}


def flag_uncited_claims(text: str):
    """Append ⟪MISSING⟫ sentinel to sentences making literature claims
    without a citation marker.

    A sentence is flagged when:
      - it contains a literature-claim keyword (_CLAIM_KW_RE), AND
      - it has no `[n]` (verified) citation, AND
      - it has no `[n?]` (unverified) citation, AND
      - it has no ⟪INFER⟫ sentinel, AND
      - one of:
        * it has no marker at all (uncited factual claim), OR
        * it has ⟪USER⟫ AND no user-self-reference pattern
          (mis-USER: literature claim hidden under [USER]).

    Flagged sentences get a trailing space + ⟪MISSING⟫ which the
    frontend renders as a red [?] warning superscript.
    """
    if not ENABLE_MISSING_CITATION_FLAG or not text:
        return text, {"missing": 0, "mis_user": 0, "unmarked": 0}

    sentences = _SENT_SPLIT_RE.split(text)
    flagged_sents = []
    mis_user = 0
    unmarked = 0

    for sent in sentences:
        if not sent.strip():
            flagged_sents.append(sent)
            continue

        has_claim_kw = bool(_CLAIM_KW_RE.search(sent))
        if not has_claim_kw:
            flagged_sents.append(sent)
            continue

        has_verified_cite = bool(re.search(r"\[\d+(?:\s*,\s*\d+)*\]", sent))
        has_unverified_cite = bool(re.search(r"\[\d+(?:\s*,\s*\d+)*\?\]", sent))
        has_infer = "⟪INFER⟫" in sent
        if has_verified_cite or has_unverified_cite or has_infer:
            flagged_sents.append(sent)
            continue

        has_user_marker = "⟪USER⟫" in sent
        has_user_self_ref = bool(_USER_SELF_REF_RE.search(sent))

        # mis-USER: claim keyword + [USER] marker but no clear
        # user-self-reference → likely a literature claim hidden under
        # [USER]. Flag.
        if has_user_marker:
            if has_user_self_ref:
                # Likely legitimate: user restating their own protocol.
                flagged_sents.append(sent)
                continue
            else:
                mis_user += 1
                flagged_sents.append(_append_missing(sent))
                continue

        # No marker at all + claim keyword → unmarked factual claim.
        unmarked += 1
        flagged_sents.append(_append_missing(sent))

    rewritten = " ".join(flagged_sents)
    total_missing = mis_user + unmarked
    if total_missing:
        print(
            f"[CLAIM AUDIT] missing={total_missing} "
            f"(mis_user={mis_user}, unmarked={unmarked})"
        )
    return rewritten, {
        "missing": total_missing,
        "mis_user": mis_user,
        "unmarked": unmarked,
    }


def _append_missing(sent: str) -> str:
    """Append ⟪MISSING⟫ before any trailing whitespace so the sentinel
    sits next to the sentence's terminal punctuation."""
    stripped = sent.rstrip()
    trailing = sent[len(stripped):]
    return stripped + " ⟪MISSING⟫" + trailing


_ORIGINAL_RETRIEVE = rag_query.retrieve_and_rerank


def filtered_retrieve_and_rerank(query, top_k_retrieve=30, top_k_rerank=10):
    """Dual-channel retrieval + low-quality filter.

    Channel 1 — expert KB (Avnimelech textbook), top_k_expert = 5.
    Channel 2 — main paper corpus, top_k_papers = top_k_rerank.
    Both pre-tagged with `source_type` by rag_query. Expert-first order
    is preserved through the quality filter so they keep their priority
    positions in the formatted context block.

    The only quality gate is `chunk_is_low_quality`, which drops
    bibliography fragments and front-matter. Expert chunks shouldn't
    trip this filter (it's a textbook, no bibliography pages were
    embedded), but we apply it uniformly for safety.

    Fallback: if the dual-channel function is unavailable for any
    reason (older rag_query, expert KB unloaded), falls through to
    single-channel main-corpus retrieval.
    """
    # Try dual-channel first. Fall back to single-channel on failure.
    raw = None
    try:
        if hasattr(rag_query, "retrieve_and_rerank_with_expert_priority"):
            raw = rag_query.retrieve_and_rerank_with_expert_priority(
                query,
                top_k_expert=5,
                top_k_papers=int(top_k_rerank),
            )
    except Exception as e:
        print(f"[RETRIEVE] dual-channel call failed: {e}; falling back to single-channel")
        raw = None

    if raw is None:
        over_retrieve = max(int(top_k_retrieve), 40)
        over_rerank = max(int(top_k_rerank) * 2, 20)
        raw = _ORIGINAL_RETRIEVE(
            query,
            top_k_retrieve=over_retrieve,
            top_k_rerank=over_rerank,
        )

    # Apply low-quality filter to both expert and paper chunks while
    # preserving the expert-first ordering produced by dual-channel.
    cleaned_expert = []
    cleaned_paper = []
    for c in raw:
        if chunk_is_low_quality(c.get("text", "")):
            continue
        if c.get("source_type") == "expert_guide":
            cleaned_expert.append(c)
        else:
            cleaned_paper.append(c)
    cleaned = cleaned_expert + cleaned_paper

    if not cleaned:
        # Filter was too aggressive — return raw rather than nothing.
        return raw[: int(top_k_rerank) + 5]

    print(
        f"[filtered_retrieve] expert={len(cleaned_expert)}, "
        f"paper={len(cleaned_paper)}, total returned={len(cleaned)}"
    )
    return cleaned


# Patch every module that holds a reference to retrieve_and_rerank.
for _mod in (rag_query, rag_common, startup_mod, maint_mod, ts_mod):
    if hasattr(_mod, "retrieve_and_rerank"):
        _mod.retrieve_and_rerank = filtered_retrieve_and_rerank

# Local alias so the rest of this file uses the filtered version too.
retrieve_and_rerank = filtered_retrieve_and_rerank

# rag_common.species_evidence_check captured retrieve_and_rerank in its
# closure at import time. Re-import it AFTER the patch so we get the
# version that calls our filtered wrapper.
from rag_common import species_evidence_check


# ============================================================
# Shared helpers
# ============================================================

def new_web_session(mode: str) -> dict:
    """Session dict shape used by the web layer.

    Superset of rag_common.new_session() — adds the maintenance phase
    machine and a couple of mode-specific slots. All optional fields
    are populated lazily; handlers tolerate their absence.
    """
    return {
        "mode": mode,
        "history": [],
        "last_chunks": [],
        "last_chunks_not_cited": [],
        "has_drafted": False,
        # Troubleshoot
        "emergency_handled": False,
        # Maintenance state machine
        # intake -> awaiting_confirm -> awaiting_ops_info -> qa
        # (awaiting_emergency can interrupt qa)
        "maint_phase": "intake",
        "maintenance_state": maint_mod.MaintenanceState(),
        "maintenance_intake_complete": False,
        # The operator's ORIGINAL question (first substantive message), so the
        # first maintenance answer addresses specific intents (e.g. "adjust for
        # the cooling season", "prepare for harvest") instead of a generic
        # "what should I do today" template.
        "maint_original_question": None,
        "pending_emergency_user_msg": None,
        # The question the answer pipeline used most recently. /retry on
        # qa-phase turns regenerates against THIS, not against the literal
        # last user message (which for the ops-info->advice path is the
        # routine/last-op prose, not a question).
        "last_qa_question": None,
    }


def _take_snapshot(session: dict) -> None:
    """Snapshot pre-turn session state so /edit_retry can roll back.

    Captures everything a turn might mutate: history length, mode-specific
    flags, the maintenance dataclass (deep-copied via asdict), the
    last_qa_question pointer, and last_chunks.
    """
    snap = {
        "history_len": len(session.get("history", [])),
        "has_drafted": session.get("has_drafted"),
        "emergency_handled": session.get("emergency_handled"),
        "maint_phase": session.get("maint_phase"),
        "maintenance_intake_complete": session.get("maintenance_intake_complete"),
        "pending_emergency_user_msg": session.get("pending_emergency_user_msg"),
        "last_qa_question": session.get("last_qa_question"),
        "last_chunks": list(session.get("last_chunks") or []),
    }
    ms = session.get("maintenance_state")
    if ms is not None:
        snap["maintenance_state"] = asdict(ms)
    session["_snapshot"] = snap


def _reset_mode_state_after_truncation(session: dict, mode: str) -> None:
    """Multi-turn rewind helper. After truncating session.history
    back to some earlier point (for an /edit_retry on an OLD user
    message), the per-mode state flags can be inconsistent —
    e.g., has_drafted=True even though the drafting turn was
    just removed, or maint_phase='qa' even though the ops-info
    reply that advanced it is gone. Reset to defaults that match
    a freshly-truncated history.

    Conservative policy:
      - Drop in-flight scope-suppression / suggested-mode flags.
      - For startup: reset has_drafted (user is re-asking).
      - For troubleshoot: reset emergency_handled + has_drafted.
      - For maintenance: leave `maintenance_state` (user system
        info is still valid), reset pending_emergency_user_msg,
        and infer maint_phase from history length + the
        persisted `maintenance_intake_complete` marker.
    """
    session.pop("_suggested_mode", None)
    session.pop("_suppress_oos_once", None)
    if mode == "startup":
        session["has_drafted"] = False
    elif mode == "troubleshoot":
        session["emergency_handled"] = False
        session["has_drafted"] = False
    elif mode == "maintenance":
        session["pending_emergency_user_msg"] = None
        history = session.get("history", [])
        had_intake = bool(session.get("maintenance_intake_complete"))
        any_user = any(m.get("role") == "user" for m in history)
        if had_intake and any_user:
            session["maint_phase"] = "qa"
        else:
            session["maint_phase"] = "intake"


def restore_snapshot(session: dict) -> bool:
    """Roll back to the most recent pre-turn snapshot. Returns False if none."""
    snap = session.get("_snapshot")
    if not snap:
        return False
    history = session.get("history", [])
    del history[snap["history_len"]:]
    session["has_drafted"] = snap.get("has_drafted", False)
    session["emergency_handled"] = snap.get("emergency_handled", False)
    session["maint_phase"] = snap.get("maint_phase", "intake")
    session["maintenance_intake_complete"] = snap.get("maintenance_intake_complete", False)
    session["pending_emergency_user_msg"] = snap.get("pending_emergency_user_msg")
    session["last_qa_question"] = snap.get("last_qa_question")
    session["last_chunks"] = list(snap.get("last_chunks") or [])
    if "maintenance_state" in snap:
        session["maintenance_state"] = maint_mod.MaintenanceState(**snap["maintenance_state"])
    return True


def _sources_preview(chunks, limit: Optional[int] = None):
    """Compact source representation for the API response.

    When `limit is None` (default for the cited-sources list), every
    chunk is returned so the panel matches the LLM's citation count
    exactly. Callers that surface the "retrieved but not cited" list
    pass an explicit cap (e.g., `limit=10`) to bound the auxiliary
    panel size. Honors `display_index` set by filter_cited_sources so
    the [N] shown in the panel matches the [N] used in the response
    body. Surfaces the `section` tag ("abstract" | "body") so the UI
    can show an ABSTRACT badge on paper-summary citations. Surfaces
    `verified_quotes` (verbatim spans the LLM successfully grounded
    against this chunk) so the UI can display "Supports: ...".
    """
    out = []
    # Public-demo mode: never send verbatim passage text to the client. Users
    # get the citation + a link to the publisher; the short (<=20-word) grounded
    # quotes still appear inline in the answer body. The full text stays
    # server-side (needed for grounding and quote verification) but is not
    # displayed or downloadable. Enabled by setting PUBLIC_DEMO=1 in the
    # deployment environment; unset locally, so local/CLI use is unchanged.
    hide_text = os.getenv("PUBLIC_DEMO", "").strip().lower() in ("1", "true", "yes", "on")
    iterable = chunks if limit is None else chunks[:limit]
    for i, c in enumerate(iterable, 1):
        # Preview: collapsed whitespace, max 300 chars (used as the
        # summary-line excerpt in the UI).
        single_line = (c.get("text") or "").replace("\n", " ").strip()
        # Full text: paragraph structure preserved, capped at 5000 chars
        # so a pathologically long chunk can't bloat the response.
        full_text = (c.get("text") or "").strip()
        if len(full_text) > 5000:
            full_text = full_text[:5000] + "\n[...truncated]"
        verified = list(c.get("verified_quotes") or [])
        if hide_text:
            single_line = ""
            full_text = ""
        out.append({
            "index": int(c.get("display_index") or i),
            "rerank_score": round(float(c.get("rerank_score", 0.0)), 4),
            "doi": c.get("doi") or c.get("source") or "",
            "preview": single_line[:300] + ("..." if len(single_line) > 300 else ""),
            "text": full_text,
            "section": c.get("section", "body"),
            "source_type": c.get("source_type", "research_paper"),
            "verified_quotes": verified,
        })
    return out


# ============================================================
# STARTUP
# ============================================================
#
# Mirrors rag_assistant.handle_startup_turn() but:
#   - returns (reply, tier, chunks) instead of an augmented prompt
#   - runs the LLM call itself (the CLI does this in chat_loop)
#   - does not call print(); status messages flow to server logs via the
#     helpers' own prints, which is acceptable for Phase A.

def startup_turn(session: dict, user_msg: str, model: str,
                 skip_intake: bool = False) -> Tuple[str, Optional[str], list]:
    _take_snapshot(session)
    history = session["history"]
    last_assist = last_assistant_content(history)

    # ── Top-of-turn scope check ──────────────────────────────────────
    # Catches mode mismatches at any conversation phase — not just on
    # the drafting/retrieval turn.
    suggested = prevalidate_turn_scope(session, user_msg, "startup", model)
    if suggested:
        session["_suggested_mode"] = suggested
        reply = out_of_scope_reply(suggested, session.get("mode") or "")
        # Keep the off-topic exchange in history so subsequent turns (or
        # a regenerate of this turn) can see what the user actually
        # asked. /continue_in_mode calls restore_snapshot which rolls
        # both appends back before the in-scope re-run, so Continue
        # still works without double-appending.
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": reply, "tier": "OUT_OF_SCOPE"})
        return (reply, "OUT_OF_SCOPE", [])

    tier: Optional[str] = None

    # ── Decide whether this turn triggers the drafting step ─────────
    # skip_intake (direct-answer mode) triggers drafting immediately, so the
    # corpus pipeline runs on turn 1 with no clarifying-question intake.
    confirming = is_user_confirming(user_msg, last_assist)
    partial = (not skip_intake and not confirming and not session["has_drafted"]
               and intake_should_proceed(user_msg, _prior_user_turns(history)))
    if (skip_intake or confirming or partial) and not session["has_drafted"]:
        convo_text = " ".join(
            t["content"] for t in history if t["role"] in ("user", "assistant")
        )

        refusal_kw = startup_mod.check_hardcoded_refusal(convo_text)
        if refusal_kw:
            augmented, tier = startup_mod.build_drafting_message(
                user_msg, "REFUSE",
                protocol_chunks=[],
                refuse_reason=refusal_kw,
            )
            session["has_drafted"] = True
        else:
            target_species = startup_mod.extract_target_species(history)
            species_chunks: list = []
            is_regime_a = bool(
                target_species and target_species.lower() not in
                ("n/a", "none", "not applicable", "fish-free", "no fish")
            )

            if is_regime_a:
                try:
                    species_evidence = startup_mod.species_evidence_check(target_species)
                    tier = startup_mod.classify_tier(species_evidence)
                    species_chunks = species_evidence["chunks"]
                except Exception:
                    tier = "MODERATE"

            try:
                query = startup_mod.synthesize_retrieval_query(history, model)
            except Exception as e:
                return (f"(retrieval-query synthesis failed: {e})", None, [])

            _check_cancel(session)
            try:
                protocol_chunks = retrieve_and_rerank(query)
            except Exception as e:
                return (f"(retrieval failed: {e})", None, [])

            _check_cancel(session)
            # Semantic relevance filter before the answer LLM sees them.
            protocol_chunks = llm_relevance_filter(query, protocol_chunks, model)
            # Collapse multi-passage same-DOI chunks into single composite
            # entries so the LLM's [n] numbering and the panel's [n]
            # numbering are guaranteed to be identical.
            protocol_chunks = dedupe_paper_chunks_by_doi(protocol_chunks)
            session["last_chunks"] = protocol_chunks

            if tier is None:
                top = protocol_chunks[0]["rerank_score"] if protocol_chunks else 0.0
                if top >= startup_mod.PROTOCOL_QUALITY_STRONG:
                    tier = "STRONG"
                elif top >= startup_mod.PROTOCOL_QUALITY_MODERATE:
                    tier = "MODERATE"
                else:
                    tier = "NONE"
            if SKIP_TIER.get():
                tier = NOTIER_FIXED_TIER

            augmented, _ = startup_mod.build_drafting_message(
                user_msg, tier,
                protocol_chunks=protocol_chunks,
                species_chunks=species_chunks,
                target_species=target_species,
            )
            if partial and tier != "NONE":
                augmented += PARTIAL_INTAKE_NOTE
            session["has_drafted"] = True
    elif session["has_drafted"] and _user_wants_answer(user_msg) and session.get("_drafted_cited"):
        session["last_chunks"] = session["_drafted_cited"]
        tier = session.get("_drafted_tier")
        augmented = user_msg + RECAP_NOTE
    else:
        augmented = user_msg

    # ── Append user turn, generate, append assistant turn ───────────
    _check_cancel(session)
    history.append({"role": "user", "content": augmented})
    answer, used_model = _generate_chat_with_answer_fallback(
        system_prompt=_apply_citation_discipline(startup_mod.SYSTEM_PROMPT),
        messages=history,
        model_name=model,
        max_tokens=6144,
    )
    _check_cancel(session)

    if answer is None:
        fallback = (
            f"(both `{model}` and the fallback model `{ANSWER_FALLBACK_MODEL}` "
            f"returned empty.)\n\nTry a different model from the dropdown "
            f"above and click ⟲ to retry."
        )
        history.append({"role": "assistant", "content": fallback, "tier": tier})
        return (fallback, tier, session.get("last_chunks", []))

    # OUT_OF_SCOPE: the LLM detected the user's question belongs to a
    # different mode. Keep the user turn in history so
    # /switch_mode_summary can produce a non-empty summary; the next
    # /chat call after Switch starts a fresh session anyway.
    suggested = detect_out_of_scope(answer)
    suppress = session.pop("_suppress_oos_once", False)
    if suggested and suggested != session.get("mode") and not suppress:
        session["_suggested_mode"] = suggested
        return (out_of_scope_reply(suggested, session.get("mode") or ""), "OUT_OF_SCOPE", [])
    if suppress and suggested:
        # User already chose this mode via Switch — don't re-redirect.
        # Strip the marker so the rendered reply is just the answer.
        answer = _strip_out_of_scope_marker(answer)

    # Guard against the model asking clarifying questions AND emitting
    # the intake-complete marker in the same turn. Strip the marker so
    # the next "yes" can't trigger drafting on incomplete intake; the
    # user just sees the questions + running summary and answers them.
    if _intake_still_asking(answer):
        answer = answer.replace(INTAKE_COMPLETE_MARKER, "").rstrip()

    answer = dedupe_tier_banner(answer)
    answer, _ = verify_quote_citations(answer, session.get("last_chunks", []))
    # Strip any stray [INFER]/[USER]/[?] markers the LLM might still emit
    # despite the prompt now disallowing them. Only [n]/[n?] remain.
    answer = strip_legacy_markers(answer)
    answer = answer + _fallback_footer(model, used_model)
    cited, _not_cited = partition_cited_and_retrieved(answer, session.get("last_chunks", []))
    session["last_chunks_not_cited"] = _not_cited
    # The UI panel below the message lists every cited chunk, so the
    # LLM's plaintext "SOURCES: [N] filename…" tail is redundant. Strip
    # it AFTER partition (which still parsed it for index union) and
    # BEFORE history append (so the model doesn't see its own stale list).
    answer = strip_sources_block(answer)
    # Drop any orphan ═══ / === / --- divider lines.
    answer = strip_ascii_dividers(answer)
    # Renumber inline citations + reorder cited list by first-appearance
    # in the body so the panel reads like an academic bibliography: [1],
    # [2], [3], … with no gaps and matching the prose order. Then
    # reorder adjacent markers ([5][4] → [4][5]) so each citation site
    # also reads smallest-first.
    answer, cited = renumber_citations_in_order(answer, cited)
    answer = reorder_adjacent_citations(answer)
    if cited:
        # History now holds the renumbered answer, so a later recap must use this order.
        session["_drafted_cited"], session["_drafted_tier"] = cited, tier
    if SKIP_TIER.get():
        answer, tier = strip_tier_labels_for_ablation(answer), None
    history.append({"role": "assistant", "content": answer, "tier": tier})
    return (answer, tier, cited)


# ============================================================
# TROUBLESHOOT
# ============================================================
#
# Mirrors rag_assistant.handle_troubleshoot_turn().
# `urgent` is the equivalent of the CLI's /urgent flag — set by the caller
# for the next message.

def troubleshoot_turn(session: dict, user_msg: str, model: str,
                      urgent: bool = False,
                      skip_intake: bool = False) -> Tuple[str, Optional[str], list]:
    _take_snapshot(session)
    history = session["history"]
    last_assist = last_assistant_content(history)

    # ── Top-of-turn scope check ──────────────────────────────────────
    # Runs before the emergency classifier so an off-topic message
    # doesn't pay for an `is_emergency_llm` call before being
    # redirected.
    suggested = prevalidate_turn_scope(session, user_msg, "troubleshoot", model)
    if suggested:
        session["_suggested_mode"] = suggested
        reply = out_of_scope_reply(suggested, session.get("mode") or "")
        # See startup_turn for the rationale — keep the off-topic
        # exchange in history so the next turn / regenerate has context;
        # /continue_in_mode's restore_snapshot rolls it back before the
        # in-scope re-run.
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": reply, "tier": "OUT_OF_SCOPE"})
        return (reply, "OUT_OF_SCOPE", [])

    is_first_user_msg = not any(
        t["role"] == "user" and not t.get("meta", False) for t in history
    )

    try:
        emergency = is_first_user_msg and (
            urgent or ts_mod.is_emergency_llm(user_msg, model)
        )
    except Exception:
        emergency = is_first_user_msg and urgent

    # The staged reply needs intake afterwards, so direct-answer mode keeps its path.
    staged = not skip_intake
    if emergency and staged and not urgent:
        emergency = ts_mod.is_critical_now(user_msg, model)

    tier: Optional[str] = None
    augmented = user_msg
    first_aid = False

    if emergency and not session.get("emergency_handled"):
        _check_cancel(session)
        try:
            chunks = ts_mod.emergency_retrieve(user_msg)
        except Exception:
            chunks = []
        _check_cancel(session)
        # Semantic relevance filter — even in emergencies we want chunks
        # that contain actionable triage info, not generic background.
        chunks = llm_relevance_filter(user_msg, chunks, model)
        # Dedupe same-DOI chunks to align LLM numbering with panel numbering.
        chunks = dedupe_paper_chunks_by_doi(chunks)
        session["last_chunks"] = chunks
        build = ts_mod.build_emergency_first_message if staged else ts_mod.build_emergency_message
        augmented = build(user_msg, chunks)
        session["emergency_handled"] = True
        first_aid = staged
        # Evidence-tier banner unified with startup/maintenance — the
        # urgency framing lives in the LLM body text, not in the pill
        # label.
        tier = _evidence_tier_from_chunks(chunks)

    elif (skip_intake or is_user_confirming(user_msg, last_assist)
          or intake_should_proceed(user_msg, _prior_user_turns(history))) \
            and not session["has_drafted"]:
        # skip_intake (direct-answer mode) goes straight to retrieval +
        # differential diagnosis on turn 1, with no clarifying-question intake.
        _check_cancel(session)
        try:
            query = ts_mod.synthesize_diagnosis_query(history, model)
        except Exception as e:
            return (f"(diagnosis-query synthesis failed: {e})", None, [])

        _check_cancel(session)
        try:
            chunks = retrieve_and_rerank(query)
        except Exception as e:
            return (f"(retrieval failed: {e})", None, [])

        _check_cancel(session)
        # Semantic relevance filter before differential diagnosis.
        chunks = llm_relevance_filter(query, chunks, model)
        # Dedupe same-DOI chunks to align LLM numbering with panel numbering.
        chunks = dedupe_paper_chunks_by_doi(chunks)
        session["last_chunks"] = chunks

        augmented = ts_mod.build_diagnosis_message(user_msg, chunks)
        if not skip_intake and not is_user_confirming(user_msg, last_assist):
            augmented += PARTIAL_INTAKE_NOTE
        session["has_drafted"] = True
        tier = _evidence_tier_from_chunks(chunks)

    elif session["has_drafted"] and _user_wants_answer(user_msg) and session.get("_drafted_cited"):
        session["last_chunks"] = session["_drafted_cited"]
        tier = session.get("_drafted_tier")
        augmented = user_msg + RECAP_NOTE

    elif staged and not session["has_drafted"]:
        augmented = user_msg + (ts_mod.EMERGENCY_FOLLOWUP_NOTE if session.get("emergency_handled")
                                else ts_mod.INTAKE_ONLY_NOTE)

    _check_cancel(session)
    history.append({"role": "user", "content": augmented})
    answer, used_model = _generate_chat_with_answer_fallback(
        system_prompt=_apply_citation_discipline(ts_mod.TROUBLESHOOT_SYSTEM_PROMPT),
        messages=history,
        model_name=model,
        max_tokens=6144,
    )
    _check_cancel(session)

    if answer is None:
        fallback = (
            f"(both `{model}` and the fallback model `{ANSWER_FALLBACK_MODEL}` "
            f"returned empty.)\n\nTry a different model from the dropdown "
            f"above and click ⟲ to retry."
        )
        history.append({"role": "assistant", "content": fallback, "tier": tier})
        return (fallback, tier, session.get("last_chunks", []))

    # OUT_OF_SCOPE: the LLM detected the user's question belongs to a
    # different mode. Keep the user turn in history so
    # /switch_mode_summary can produce a non-empty summary; the next
    # /chat call after Switch starts a fresh session anyway.
    suggested = detect_out_of_scope(answer)
    suppress = session.pop("_suppress_oos_once", False)
    # `tier is None` means this turn didn't enter a RAG branch (intake
    # conversation only), so a re-redirect is safe. Once a RAG branch
    # has committed an evidence tier (STRONG/MODERATE/WEAK/NONE), don't
    # bounce the user away from their freshly-retrieved answer.
    if (suggested and suggested != session.get("mode")
            and tier is None
            and not suppress):
        session["_suggested_mode"] = suggested
        return (out_of_scope_reply(suggested, session.get("mode") or ""), "OUT_OF_SCOPE", [])
    if suppress and suggested:
        # User already chose this mode via Switch — don't re-redirect.
        answer = _strip_out_of_scope_marker(answer)

    # Guard: if the model asked clarifying questions AND emitted the
    # intake-complete marker in the same turn, strip the marker so the
    # auto-chain below does NOT fire — the turn stays in intake and the
    # user answers the open questions first.
    if _intake_still_asking(answer):
        answer = answer.replace(INTAKE_COMPLETE_MARKER, "").rstrip()

    # Auto-chain: if the LLM emitted [INTAKE COMPLETE] on this intake
    # turn, run Phase 2 (retrieve + diagnose) immediately instead of
    # waiting for the user to send another "yes". The user sees only the
    # final diagnosis — the dangling "awaiting confirmation" state is
    # gone. The intake summary is preserved in history (sans marker) so
    # the diagnosis LLM call sees coherent conversation flow.
    if (INTAKE_COMPLETE_MARKER in answer
            and not session["has_drafted"]
            and tier is None):
        intake_summary = answer.replace(INTAKE_COMPLETE_MARKER, "").rstrip()
        history.append({"role": "assistant", "content": intake_summary})

        _check_cancel(session)
        try:
            query = ts_mod.synthesize_diagnosis_query(history, model)
        except Exception as e:
            return (f"(diagnosis-query synthesis failed: {e})", None, [])

        _check_cancel(session)
        try:
            chunks = retrieve_and_rerank(query)
        except Exception as e:
            return (f"(retrieval failed: {e})", None, [])

        _check_cancel(session)
        chunks = llm_relevance_filter(query, chunks, model)
        # Dedupe same-DOI chunks to align LLM numbering with panel numbering.
        chunks = dedupe_paper_chunks_by_doi(chunks)
        session["last_chunks"] = chunks

        diag_augmented = ts_mod.build_diagnosis_message("", chunks)
        session["has_drafted"] = True
        tier = _evidence_tier_from_chunks(chunks)

        _check_cancel(session)
        history.append({"role": "user", "content": diag_augmented})
        answer, used_model = _generate_chat_with_answer_fallback(
            system_prompt=_apply_citation_discipline(ts_mod.TROUBLESHOOT_SYSTEM_PROMPT),
            messages=history,
            model_name=model,
            max_tokens=6144,
        )
        _check_cancel(session)
        if answer is None:
            fallback = (
                f"(both `{model}` and the fallback model `{ANSWER_FALLBACK_MODEL}` "
                f"returned empty.)\n\nTry a different model from the dropdown "
                f"above and click ⟲ to retry."
            )
            history.append({"role": "assistant", "content": fallback, "tier": tier})
            return (fallback, tier, session.get("last_chunks", []))

    answer = dedupe_tier_banner(answer)
    answer, _ = verify_quote_citations(answer, session.get("last_chunks", []))
    # Strip any stray [INFER]/[USER]/[?] markers the LLM might still emit
    # despite the prompt now disallowing them. Only [n]/[n?] remain.
    answer = strip_legacy_markers(answer)
    answer = answer + _fallback_footer(model, used_model)
    cited, _not_cited = partition_cited_and_retrieved(answer, session.get("last_chunks", []))
    session["last_chunks_not_cited"] = _not_cited
    # The UI panel below the message lists every cited chunk, so the
    # LLM's plaintext "SOURCES: [N] filename…" tail is redundant. Strip
    # it AFTER partition (which still parsed it for index union) and
    # BEFORE history append (so the model doesn't see its own stale list).
    answer = strip_sources_block(answer)
    # Drop any orphan ═══ / === / --- divider lines.
    answer = strip_ascii_dividers(answer)
    # Renumber inline citations + reorder cited list by first-appearance
    # in the body so the panel reads like an academic bibliography: [1],
    # [2], [3], … with no gaps and matching the prose order. Then
    # reorder adjacent markers ([5][4] → [4][5]) so each citation site
    # also reads smallest-first.
    answer, cited = renumber_citations_in_order(answer, cited)
    answer = reorder_adjacent_citations(answer)
    if cited:
        # History now holds the renumbered answer, so a later recap must use this order.
        session["_drafted_cited"], session["_drafted_tier"] = cited, tier
    if SKIP_TIER.get():
        # Troubleshoot prompts do not depend on the tier; only the label is removed.
        answer, tier = strip_tier_labels_for_ablation(answer), None
    if first_aid:
        answer += ts_mod.EMERGENCY_CLOSING
    history.append({"role": "assistant", "content": answer, "tier": tier})
    return (answer, tier, cited)


# ============================================================
# Deterministic intake fallback (safety net for L4 empty-output)
# ============================================================
#
# rag_maintenance.extract_state_from_message uses an LLM to parse the
# user's prose into state fields. The DeepSeek V4 Flash backend (the
# project default) returns empty output 1-5% of the time per the L4
# limitation in KNOWN_LIMITATIONS.md. When that happens, no fields are
# extracted and the assistant asks for them again — even though the user
# already supplied them in plain telegraphic form.
#
# This regex extractor catches the standard telegraphic format the user
# tests with ("50 m3 vannamei BFT, day 38, TAN 0.8, ..."). It is best-
# effort and conservative: only runs when the LLM extractor produced
# nothing new, only fills empty fields, never overwrites LLM output.

_SPECIES_ALIASES = [
    ("litopenaeus vannamei", "Litopenaeus vannamei"),
    ("penaeus vannamei",     "Penaeus vannamei"),
    ("l. vannamei",          "Litopenaeus vannamei"),
    ("oreochromis niloticus","Oreochromis niloticus"),
    ("nile tilapia",         "Oreochromis niloticus"),
    ("pacific white shrimp", "Litopenaeus vannamei"),
    ("pacific whiteleg shrimp", "Litopenaeus vannamei"),
    ("whiteleg shrimp",      "Litopenaeus vannamei"),
    ("white leg shrimp",     "Litopenaeus vannamei"),
    ("white-leg shrimp",     "Litopenaeus vannamei"),
    ("vannamei",             "Litopenaeus vannamei"),
    ("tilapia",              "Oreochromis niloticus"),
]

# Each entry: (canonical_field, list of regex keyword alternatives, default unit).
# Order matters within a list (longest first to avoid "alk" matching "alkalinity"'s prefix).
_NUMERIC_FIELDS = [
    ("TAN",          [r"total\s+ammonia\s+nitrogen", r"total\s+ammonia", r"\bTAN\b", r"\bammonia\b"], "mg/L"),
    ("NO2",          [r"\bNO2-?\b", r"\bnitrite\b"], "mg/L"),
    ("NO3",          [r"\bNO3-?\b", r"\bnitrate\b"], "mg/L"),
    ("pH",           [r"\bpH\b"], ""),
    ("alkalinity",   [r"\balkalinity\b", r"\balk\b"], "mg/L"),
    ("floc_volume",  [r"floc\s*volume", r"\bfloc\b", r"\bFV\b", r"imhoff(?:\s*cone)?"], "mL/L"),
    ("DO",           [r"dissolved\s+oxygen", r"\bDO\b", r"\boxygen\b"], "mg/L"),
    ("salinity",     [r"\bsalinity\b"], "ppt"),
    ("temperature",  [r"\btemperature\b", r"\btemp\b"], "°C"),
    ("feed_rate",    [r"feeding\s+rate", r"feed\s+rate", r"\bfeed(?:ing)?\b"], "kg/day"),
    ("stocking_density", [r"stocking\s+density"], ""),
    ("C_N_ratio",    [r"\bC[:/]N\s*ratio\b", r"\bC[:/]N\b"], ""),
]


def _regex_intake_extract(text: str) -> dict:
    """Best-effort field extraction for telegraphic intake messages."""
    out: dict = {}
    tl = text.lower()

    # Species
    for kw, canon in _SPECIES_ALIASES:
        if kw in tl:
            out["species"] = canon
            break

    # system_volume — "50 m3", "50 m³", "1000 L", "12 liter"
    m = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(m\^?3|m³|liter[s]?|\bL\b)\b",
        text,
        re.IGNORECASE,
    )
    if m:
        n = m.group(1)
        unit = m.group(2).lower()
        if unit.startswith("m"):
            out["system_volume"] = f"{n} m3"
        else:
            out["system_volume"] = f"{n} L"

    # days_into_cycle — "day 38", "day-38", "DOC 38", "day of culture 38"
    m = (
        re.search(r"\bday\s*[-]?\s*(\d+)\b", tl)
        or re.search(r"\bdoc\s*[-]?\s*(\d+)\b", tl)
        or re.search(r"\bday\s+of\s+culture\s+(\d+)\b", tl)
    )
    if m:
        out["days_into_cycle"] = f"day {m.group(1)}"

    # Numeric water-quality fields — "TAN 0.8" / "TAN: 0.8 mg/L" / "TAN = 0.8"
    accepted_units = {
        "mg/l": "mg/L", "mg/L": "mg/L",
        "ml/l": "mL/L", "mL/L": "mL/L",
        "ppt": "ppt", "ppm": "ppm",
        "%": "%",
        "°c": "°C", "°C": "°C", "°f": "°F", "°F": "°F",
        "kg/day": "kg/day", "kg/d": "kg/day",
        "g/day": "g/day", "g/d": "g/day",
    }
    for canon, kw_list, default_unit in _NUMERIC_FIELDS:
        if canon in out:
            continue
        for kw in kw_list:
            pat = rf"(?:{kw})\s*[:=]?\s*(\d+(?:\.\d+)?)(?:\s*([A-Za-z%°/]+(?:/[A-Za-z%]+)?))?"
            m = re.search(pat, text, re.IGNORECASE)
            if not m:
                continue
            val = m.group(1)
            raw_unit = (m.group(2) or "").strip()
            unit = accepted_units.get(raw_unit.lower(), default_unit) if raw_unit else default_unit
            out[canon] = f"{val} {unit}".strip() if unit else val
            break

    return out


def maint_intake_with_fallback(user_msg: str, model: str, existing_state, asked=None):
    """Run the LLM intake extractor. If it failed to add any new fields,
    apply the deterministic regex extractor on top to fill what it can.

    `asked` lists the fields of the previous followup, so a bare reply such as
    "0.3 mg/L" is read as the field that was requested."""
    text = f"(Assistant asked for: {', '.join(asked)}.) {user_msg}" if asked else user_msg
    new_state, raw = maint_mod.extract_state_from_message(text, model, existing_state)

    pre_filled = {k for k, v in asdict(existing_state).items() if v and k != "notes"}
    post_filled = {k for k, v in asdict(new_state).items() if v and k != "notes"}
    if post_filled - pre_filled:
        return new_state

    # LLM extractor returned nothing new — try regex fallback.
    regex_fields = _regex_intake_extract(user_msg)
    if not regex_fields:
        return new_state

    print(f"[INTAKE FALLBACK] LLM returned empty; regex extracted: {regex_fields}")
    merged = asdict(new_state)
    for k, v in regex_fields.items():
        if v and not merged.get(k):
            merged[k] = v
    notes = merged.pop("notes", [])
    fallback_state = maint_mod.MaintenanceState(**merged)
    fallback_state.notes = list(notes)
    return fallback_state


# ============================================================
# MAINTENANCE
# ============================================================
#
# Reimplements the run_maintenance() loop body as a per-turn state
# machine. Each call advances one phase. Phases:
#
#   intake               - extracting state from user prose; asks
#                          followups until required fields are filled
#   awaiting_confirm     - state captured; user must confirm or correct
#   awaiting_emergency   - emergency classifier fired; waiting for yes/no
#   qa                   - operational Q&A loop
#
# All helpers used here are pure functions exported by rag_maintenance.

_CONFIRM_WORDS = {"yes", "y", "correct", "looks right", "confirm"}
_YES_WORDS = {"yes", "y", "switch", "ok"}
_NO_WORDS = {"no", "n", "stay", "continue"}

OPS_INFO_PROMPT = (
    "Got it. Two more things so I can ground today's advice in your "
    "actual practice — not just the snapshot readings:\n\n"
    "  1) **How do you normally maintain this system day-to-day?** "
    "(e.g. water-exchange routine, carbon-dosing schedule, feeding "
    "frequency, solids management, monitoring intervals)\n\n"
    "  2) **What was your most recent operation?** "
    "(e.g. last water exchange, recent carbon dose, harvest, feed "
    "adjustment, probiotic addition — when, and how much)\n\n"
    "Type both in one message; free-form prose is fine."
)

# Narrowed variants used when the intake LLM already captured one half
# of the ops-info pair (routine OR recent ops) from the user's initial
# prose. The "Two more things" framing would re-ask what's already known.
OPS_INFO_PROMPT_ROUTINE_ONLY = (
    "Got it. One more thing so I can ground today's advice in your "
    "actual practice — **how do you normally maintain this system "
    "day-to-day?** (e.g. water-exchange routine, carbon-dosing "
    "schedule, feeding frequency, solids management, monitoring "
    "intervals). Free-form prose is fine."
)

OPS_INFO_PROMPT_RECENT_OPS_ONLY = (
    "Got it. One more thing so I can ground today's advice in your "
    "actual practice — **what was your most recent operation?** "
    "(e.g. last water exchange, recent carbon dose, harvest, feed "
    "adjustment, probiotic addition — when, and how much). Free-form "
    "prose is fine."
)


def _maint_ops_info_status(state) -> Tuple[bool, bool]:
    """Return (has_routine, has_recent_ops) given the current MaintenanceState.

    Routine is considered known if any of carbon_source / C_N_ratio /
    last_water_exchange is populated (the intake LLM maps the user's
    routine prose into those slots). Recent ops is known iff
    recent_interventions is populated. When both are known, the
    awaiting_confirm path can skip the ops-info turn entirely and
    answer the implicit "what should I do today" question directly.
    """
    has_routine = bool(getattr(state, "carbon_source", None)) \
                  or bool(getattr(state, "C_N_ratio", None)) \
                  or bool(getattr(state, "last_water_exchange", None))
    has_recent_ops = bool(getattr(state, "recent_interventions", None))
    return has_routine, has_recent_ops


def _maint_command(session: dict, user_msg: str) -> Optional[Tuple[str, Optional[str], list]]:
    """Handle /state and /update. Returns response tuple or None."""
    lower = user_msg.strip().lower()
    state: maint_mod.MaintenanceState = session["maintenance_state"]

    if lower == "/state":
        return (state.as_summary_text(), None, session.get("last_chunks", []))

    if lower.startswith("/update"):
        updates = maint_mod.parse_update_command(user_msg)
        if not updates:
            return (
                "(No parseable updates. Usage: `/update FIELD=value [FIELD=value ...]`)",
                None,
                session.get("last_chunks", []),
            )
        session["maintenance_state"] = maint_mod.apply_updates(state, updates)
        return (f"Updated: {updates}", None, session.get("last_chunks", []))

    return None


def _maint_qa_question(session: dict) -> str:
    """Build the question for the FIRST maintenance answer.

    Combines the operator's ORIGINAL question (so specific intents such as
    "adjust for the cooling season" or "prepare for harvest" are not lost) with
    the standard "concrete actions for today + what to monitor" framing. Falls
    back to the generic daily-maintenance question if no original was captured.
    """
    orig = (session.get("maint_original_question") or "").strip()
    base = ("Given the current water-quality readings, routine practice, and "
            "most recent operation, give concrete actions and what to monitor "
            "next.")
    if orig:
        return (f'The operator\'s question is: "{orig}"\n\n'
                f'Answer THAT question specifically for this system. {base}')
    return "What should I do today to maintain this system? " + base


def maintenance_turn(session: dict, user_msg: str, model: str,
                     skip_intake: bool = False) -> Tuple[str, Optional[str], list]:
    _take_snapshot(session)
    history = session["history"]
    history.append({"role": "user", "content": user_msg})

    # Capture the operator's original question on the first substantive message
    # so the first maintenance answer can address it (not a generic template).
    if not session.get("maint_original_question") and user_msg.strip() \
            and not user_msg.strip().lower().startswith("/"):
        session["maint_original_question"] = user_msg.strip()

    # First entry — greet and ask for intake
    if len(history) == 1 and not user_msg.strip():
        reply = maint_mod.GREETING
        history.append({"role": "assistant", "content": reply})
        return (reply, None, [])

    # ── /state and /update commands work in any phase ───────────────
    cmd_result = _maint_command(session, user_msg)
    if cmd_result is not None:
        reply, tier, chunks = cmd_result
        history.append({"role": "assistant", "content": reply})
        return (reply, tier, chunks)

    # ── Hardcoded refusal applies in all phases ─────────────────────
    convo_text = " ".join(t["content"] for t in history)
    refusal_kw = check_hardcoded_refusal(convo_text)
    if refusal_kw:
        reply = (
            f"⚠ I can't provide BFT guidance for this species "
            f"(matched keyword: '{refusal_kw}'). "
            "See the refusal list rationale in the Methods section. "
            "Consider consulting RAS or species-specific literature."
        )
        history.append({"role": "assistant", "content": reply})
        return (reply, "REFUSE", [])

    # ── Top-of-turn scope check ──────────────────────────────────────
    # Runs in EVERY maintenance phase (intake, awaiting_confirm,
    # awaiting_ops_info, qa). Without this, an intake-phase message
    # like "I want to start a new biofloc system" is silently
    # captured as a state correction instead of triggering the
    # Switch-to-Startup button.
    suggested = prevalidate_turn_scope(session, user_msg, "maintenance", model)
    if suggested:
        session["_suggested_mode"] = suggested
        reply = out_of_scope_reply(suggested, session.get("mode") or "")
        # The user_msg was already appended at the top of this handler,
        # so only the assistant reply is missing. /continue_in_mode's
        # restore_snapshot rolls the whole turn back (including the
        # top-of-handler user append) before the in-scope re-run.
        history.append({"role": "assistant", "content": reply, "tier": "OUT_OF_SCOPE"})
        return (reply, "OUT_OF_SCOPE", [])

    phase = session.get("maint_phase", "intake")

    # ── Direct-answer mode: bypass the intake phase machine ─────────
    # skip_intake jumps straight to the qa answer path (retrieval + citations
    # + evidence tier) using whatever state is present (empty by default), with
    # no field-gathering intake. Guarded to the first (intake) turn; any
    # follow-up turns are already in `qa` and fall through normally below.
    if skip_intake and phase == "intake":
        session["maint_phase"] = "qa"
        session["maint_direct"] = True
        return _maint_answer_question(session, user_msg, model)

    # ── Phase: awaiting_emergency (yes/no to escalation offer) ──────
    if phase == "awaiting_emergency":
        choice = user_msg.strip().lower()
        held_user_msg = session.pop("pending_emergency_user_msg", "") or ""

        if choice in _YES_WORDS:
            # Legacy in-flight session that got the old yes/no escalation
            # offer. Route the YES through the unified OUT_OF_SCOPE
            # pipeline so the user sees the Switch button (same UX as
            # newly-detected emergencies after this fix shipped).
            session["maint_phase"] = "qa"
            session["_suggested_mode"] = "troubleshoot"
            return (out_of_scope_reply("troubleshoot", "maintenance"), "OUT_OF_SCOPE", [])

        if choice in _NO_WORDS:
            # Stay in maintenance; answer the original flagged question.
            session["maint_phase"] = "qa"
            return _maint_answer_question(session, held_user_msg, model)

        # Ambiguous — treat as a new question, drop the escalation.
        session["maint_phase"] = "qa"
        return _maint_answer_question(session, user_msg, model)

    # ── Phase: intake (gather required fields) ──────────────────────
    if phase == "intake":
        state = session["maintenance_state"]
        new_state = maint_intake_with_fallback(
            user_msg, model, state, session.get("maint_asked_fields"))
        session["maintenance_state"] = new_state

        if new_state.is_complete():
            reply = (
                new_state.as_summary_text()
                + "\n\nDoes that look right? Reply `yes` to confirm and start "
                "asking questions, or correct anything that's wrong."
            )
            session["maint_phase"] = "awaiting_confirm"
            history.append({"role": "assistant", "content": reply})
            return (reply, None, [])

        # A turn that adds no field counts toward leaving intake. Species stays
        # mandatory because the evidence base is species-specific.
        missing = new_state.missing_required()
        gained = len(state.missing_required()) > len(missing)
        session["maint_stalled_turns"] = 0 if gained else session.get("maint_stalled_turns", 0) + 1
        prior = _prior_user_turns(history) - 1      # this turn is already in history
        if new_state.species and (session["maint_stalled_turns"] >= 2
                                  or intake_should_proceed(user_msg, prior)):
            session["maint_phase"] = "qa"
            session["maintenance_intake_complete"] = True
            implicit_q = (_maint_qa_question(session)
                          + f" These readings are unavailable: {', '.join(missing)}."
                          + PARTIAL_INTAKE_NOTE)
            session["last_qa_question"] = implicit_q
            answer, tier, chunks, not_cited = _maint_answer_no_retry(new_state, implicit_q, model)
            session["last_chunks"] = chunks
            session["last_chunks_not_cited"] = not_cited
            history.append({"role": "assistant", "content": answer, "tier": tier})
            return (answer, tier, chunks)

        session["maint_asked_fields"] = missing[:3]
        reply = maint_mod.compose_intake_followup(new_state)
        history.append({"role": "assistant", "content": reply})
        return (reply, None, [])

    # ── Phase: awaiting_confirm ─────────────────────────────────────
    if phase == "awaiting_confirm":
        if user_msg.strip().lower() in _CONFIRM_WORDS:
            session["maintenance_intake_complete"] = True
            state = session["maintenance_state"]
            has_routine, has_recent_ops = _maint_ops_info_status(state)

            # User already gave both halves of the ops-info pair in the
            # intake prose — skip the redundant "two more things" turn
            # and answer the implicit "what should I do today" question
            # directly (same auto-answer the awaiting_ops_info phase
            # would have produced after a no-op ops-info turn).
            if has_routine and has_recent_ops:
                session["maint_phase"] = "qa"
                implicit_q = _maint_qa_question(session)
                session["last_qa_question"] = implicit_q
                answer, tier, chunks, not_cited = _maint_answer_no_retry(
                    state, implicit_q, model
                )
                session["last_chunks"] = chunks
                session["last_chunks_not_cited"] = not_cited
                history.append(
                    {"role": "assistant", "content": answer, "tier": tier}
                )
                return (answer, tier, chunks)

            # One half is missing — ask only for that half.
            if has_routine and not has_recent_ops:
                session["maint_phase"] = "awaiting_ops_info"
                history.append({
                    "role": "assistant",
                    "content": OPS_INFO_PROMPT_RECENT_OPS_ONLY,
                })
                return (OPS_INFO_PROMPT_RECENT_OPS_ONLY, None, [])

            if has_recent_ops and not has_routine:
                session["maint_phase"] = "awaiting_ops_info"
                history.append({
                    "role": "assistant",
                    "content": OPS_INFO_PROMPT_ROUTINE_ONLY,
                })
                return (OPS_INFO_PROMPT_ROUTINE_ONLY, None, [])

            # Neither half present — original behavior.
            session["maint_phase"] = "awaiting_ops_info"
            history.append({"role": "assistant", "content": OPS_INFO_PROMPT})
            return (OPS_INFO_PROMPT, None, [])
        # Treat as correction — re-extract into the existing state
        state = session["maintenance_state"]
        new_state = maint_intake_with_fallback(user_msg, model, state)
        session["maintenance_state"] = new_state
        if new_state.is_complete():
            reply = (
                "Updated. Current state:\n\n"
                + new_state.as_summary_text()
                + "\n\nReply `yes` to confirm, or keep correcting."
            )
        else:
            reply = maint_mod.compose_intake_followup(new_state)
            session["maint_phase"] = "intake"
        history.append({"role": "assistant", "content": reply})
        return (reply, None, [])

    # ── Phase: awaiting_ops_info ────────────────────────────────────
    # User has confirmed water-quality state; this turn captures their
    # routine maintenance + most recent operation as free-form prose.
    # The implicit question in daily-maintenance mode is "what should I
    # do today?", so we don't acknowledge — we answer it directly.
    if phase == "awaiting_ops_info":
        state = session["maintenance_state"]
        state.notes.append(
            f"Routine maintenance and most recent operation (user-reported): "
            f"{user_msg.strip()}"
        )
        session["maintenance_state"] = state
        session["maint_phase"] = "qa"

        implicit_q = _maint_qa_question(session)
        session["last_qa_question"] = implicit_q
        answer, tier, chunks, not_cited = _maint_answer_no_retry(state, implicit_q, model)
        session["last_chunks"] = chunks
        session["last_chunks_not_cited"] = not_cited
        history.append({"role": "assistant", "content": answer, "tier": tier})
        return (answer, tier, chunks)

    # ── Phase: qa ───────────────────────────────────────────────────
    # Emergency classifier first
    try:
        is_emerg = maint_mod.is_emergency_llm(user_msg, model_name=model)
    except Exception:
        is_emerg = False

    if is_emerg:
        # Acute problems in maintenance mode belong in Troubleshoot.
        # Use the unified OUT_OF_SCOPE Switch-button flow (the same
        # path the LLM-driven detector takes for other mode mismatches)
        # so the user sees a single sky-blue "Switch to Troubleshooting →"
        # button instead of the legacy yes/no escalation dialog.
        # This turn is NOT appended to history and NOT persisted.
        session["_suggested_mode"] = "troubleshoot"
        return (out_of_scope_reply("troubleshoot", "maintenance"), "OUT_OF_SCOPE", [])

    return _maint_answer_question(session, user_msg, model)


def _maint_answer_no_retry(state, question: str, model: str):
    """Single-shot replacement for maint_mod.answer_operational_question.

    Uses the same pure helpers but:
      - one generate() call, no internal retry
      - on empty/failure, returns a short hint pointing at the UI retry
        button (no "DeepSeek empty-output quirk" boilerplate)
      - returns chunks so the API can expose them in the sources panel

    Returns (reply_str, tier_label, chunks).
    """
    if not state.species:
        # No species known (e.g. a direct-answer/skip_intake turn whose message
        # never named one). Return a graceful, user-facing note rather than an
        # internal-error string, and — critically — a 4-tuple: every caller
        # unpacks (reply, tier, chunks, not_cited), so a 3-tuple here raised
        # "not enough values to unpack (expected 4, got 3)".
        return (
            "I can't give grounded maintenance advice without knowing the "
            "cultured species — the evidence base is species-specific. Please "
            "tell me the species (or that it's a fish-free reactor).",
            "NONE",
            [],
            [],
        )

    species_ev = species_evidence_check(state.species)
    species_tier = classify_tier_from_species(species_ev)

    qchunks = retrieve_and_rerank(
        f"{state.species} biofloc {question}",
        top_k_retrieve=30,
        top_k_rerank=10,
    )

    if species_tier == "NONE" and not SKIP_TIER.get():
        return (
            maint_mod.NONE_RESPONSE_TEXT.format(species=state.species or "your species"),
            "NONE",
            [],
            qchunks,
        )

    # Semantic relevance filter — drop chunks that surface-match the query
    # but don't contain the facts a daily-maintenance answer needs.
    qchunks = llm_relevance_filter(question, qchunks, model)

    # Tier consistency: the species tier measures corpus coverage of the
    # species ("are there lots of vannamei BFT papers?"); it does NOT
    # measure whether evidence is available for THIS question. If the
    # relevance filter cut the question-specific pool to almost nothing,
    # the banner shouldn't claim STRONG. Downgrade so the label matches
    # what the answer actually has support for.
    if not qchunks:
        tier = "NONE"
    elif len(qchunks) <= 2 and species_tier in ("STRONG", "MODERATE"):
        tier = "WEAK"
    elif len(qchunks) <= 4 and species_tier == "STRONG":
        tier = "MODERATE"
    else:
        tier = species_tier
    if tier != species_tier:
        print(
            f"[TIER DOWNGRADE] species_tier={species_tier} -> answer_tier={tier} "
            f"(only {len(qchunks)} question-specific chunk(s) survived filtering)"
        )
    if SKIP_TIER.get():
        tier = NOTIER_FIXED_TIER

    if tier == "NONE":
        return (
            maint_mod.NONE_RESPONSE_TEXT.format(species=state.species or "your species"),
            tier,
            [],
            qchunks,
        )

    # state.as_summary_text() includes state.notes, which is where we
    # stashed the routine-maintenance + most-recent-operation prose during
    # the awaiting_ops_info phase. So the LLM sees water quality, routine
    # practice, and recent operation in one block.
    state_text = state.as_summary_text()
    evidence_text = maint_mod.format_evidence_for_user_prompt(qchunks, max_chunks=6)
    user_prompt = (
        f"{state_text}\n\n"
        f"User question:\n{question}\n\n"
        f"Retrieved evidence (top {min(6, len(qchunks))} chunks):\n{evidence_text}"
    )

    if tier == "STRONG":
        sys_prompt, max_tok, temp = maint_mod.STRONG_SYSTEM_PROMPT, 800, 0.2
    elif tier == "MODERATE":
        sys_prompt, max_tok, temp = maint_mod.MODERATE_SYSTEM_PROMPT, 1100, 0.2
    else:  # WEAK
        sys_prompt, max_tok, temp = maint_mod.WEAK_SYSTEM_PROMPT, 1800, 0.3

    sys_prompt = _apply_citation_discipline(sys_prompt)

    raw, used_model = _generate_with_answer_fallback(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        model_name=model,
        max_tokens=max_tok,
        temperature=temp,
    )

    if raw is None:
        return (
            f"(both `{model}` and the fallback model `{ANSWER_FALLBACK_MODEL}` "
            f"returned empty.)\n\nTry a different model from the dropdown "
            f"above and click ⟲ to retry.",
            tier,
            [],
            qchunks,
        )

    raw = dedupe_tier_banner(raw)
    raw, _ = verify_quote_citations(raw, qchunks)
    # Strip any stray [INFER]/[USER]/[?] markers the LLM might still emit.
    raw = strip_legacy_markers(raw)
    raw = raw + _fallback_footer(model, used_model)
    cited_chunks, not_cited = partition_cited_and_retrieved(raw, qchunks)
    # See startup_turn for rationale: strip the LLM's redundant SOURCES
    # tail after partition has consumed it. The caller appends `raw` to
    # session history, so this also keeps the LLM's prior-turn context
    # free of stale chunk filenames.
    raw = strip_sources_block(raw)
    raw = strip_ascii_dividers(raw)
    # Paper-style renumbering (see renumber_citations_in_order), then
    # adjacent-marker sort so each citation site reads smallest-first.
    raw, cited_chunks = renumber_citations_in_order(raw, cited_chunks)
    raw = reorder_adjacent_citations(raw)
    if SKIP_TIER.get():
        raw, tier = strip_tier_labels_for_ablation(raw), None
    return (raw, tier, cited_chunks, not_cited)


def _maint_answer_question(session: dict, user_msg: str, model: str) -> Tuple[str, Optional[str], list]:
    """Body of the Q&A phase: state-update detection, then answer."""
    history = session["history"]
    state: maint_mod.MaintenanceState = session["maintenance_state"]

    # Detect mid-message state update
    try:
        update_check = maint_mod.detect_state_update(user_msg, model)
    except Exception:
        update_check = {"is_update": False, "updates": {}}

    note_prefix = ""
    if update_check.get("is_update") and update_check.get("updates"):
        state = maint_mod.apply_updates(state, update_check["updates"])
        session["maintenance_state"] = state
        note_prefix = f"(noted update: {update_check['updates']})\n\n"

    # Direct-answer mode has no intake to hold the original question, so a
    # follow-up such as "L. vannamei." must not replace it.
    question = user_msg
    orig = session.get("maint_original_question")
    if session.get("maint_direct") and orig and user_msg.strip() != orig:
        question = f"{orig}\n\nThe operator then added: {user_msg.strip()}"
    session["last_qa_question"] = question

    # Scope check is handled at top-of-turn in maintenance_turn — no
    # per-retrieval gate needed here.
    _check_cancel(session)
    answer, tier, chunks, not_cited = _maint_answer_no_retry(state, question, model)
    _check_cancel(session)
    session["last_chunks"] = chunks
    session["last_chunks_not_cited"] = not_cited

    # OUT_OF_SCOPE: the LLM detected the user's question belongs to a
    # different mode. Don't append an assistant turn or run the cleaning
    # pipeline; surface the friendly switch suggestion.
    suggested = detect_out_of_scope(answer)
    suppress = session.pop("_suppress_oos_once", False)
    if suggested and suggested != session.get("mode") and not suppress:
        session["_suggested_mode"] = suggested
        return (out_of_scope_reply(suggested, session.get("mode") or ""), "OUT_OF_SCOPE", [])
    if suppress and suggested:
        # User already chose this mode via Switch — don't re-redirect.
        answer = _strip_out_of_scope_marker(answer)

    reply = ("" if session.get("maint_direct") else note_prefix) + answer
    history.append({"role": "assistant", "content": reply, "tier": tier})
    return (reply, tier, chunks)


# ============================================================
# Regeneration (powers the /retry endpoint)
# ============================================================
#
# Each <mode>_regenerate(session, model) re-runs the most recent assistant
# turn against the current session state, optionally using a different
# model than the original turn used. The contract:
#
#   - If the last entry in session["history"] is an assistant message,
#     pop it (so we don't duplicate or compare against the failed reply).
#   - Do NOT pop the preceding user message — for Q&A phases the user's
#     question is what we're regenerating against. For state-machine
#     phases (intake/awaiting_confirm/awaiting_ops_info) we just re-emit
#     the canned text, which is harmless.
#   - State that was already mutated by the original turn (e.g. extracted
#     fields, notes appended) is NOT rolled back — retry regenerates the
#     response, not the side effects.


def _last_user_message(history) -> Optional[str]:
    for turn in reversed(history):
        if turn.get("role") == "user":
            return turn.get("content", "")
    return None


def _pop_trailing_assistant(history) -> None:
    if history and history[-1].get("role") == "assistant":
        history.pop()


def startup_regenerate(session: dict, model: str) -> Tuple[str, Optional[str], list]:
    history = session["history"]
    _pop_trailing_assistant(history)
    if not history or history[-1].get("role") != "user":
        return ("(nothing to retry)", None, [])

    # history already ends with the (possibly augmented) user message from
    # the original turn — just regenerate.
    tier = history[-1].get("tier")
    answer, used_model = _generate_chat_with_answer_fallback(
        system_prompt=_apply_citation_discipline(startup_mod.SYSTEM_PROMPT),
        messages=history,
        model_name=model,
        max_tokens=6144,
    )
    if answer is None:
        fallback = (
            f"(both `{model}` and the fallback model `{ANSWER_FALLBACK_MODEL}` "
            f"returned empty.)\n\nTry a different model from the dropdown "
            f"above and click ⟲ to retry."
        )
        history.append({"role": "assistant", "content": fallback, "tier": tier})
        return (fallback, tier, session.get("last_chunks", []))

    answer = dedupe_tier_banner(answer)
    answer, _ = verify_quote_citations(answer, session.get("last_chunks", []))
    # Strip any stray [INFER]/[USER]/[?] markers the LLM might still emit
    # despite the prompt now disallowing them. Only [n]/[n?] remain.
    answer = strip_legacy_markers(answer)
    answer = answer + _fallback_footer(model, used_model)
    cited, _not_cited = partition_cited_and_retrieved(answer, session.get("last_chunks", []))
    session["last_chunks_not_cited"] = _not_cited
    # The UI panel below the message lists every cited chunk, so the
    # LLM's plaintext "SOURCES: [N] filename…" tail is redundant. Strip
    # it AFTER partition (which still parsed it for index union) and
    # BEFORE history append (so the model doesn't see its own stale list).
    answer = strip_sources_block(answer)
    # Drop any orphan ═══ / === / --- divider lines.
    answer = strip_ascii_dividers(answer)
    # Renumber inline citations + reorder cited list by first-appearance
    # in the body so the panel reads like an academic bibliography: [1],
    # [2], [3], … with no gaps and matching the prose order. Then
    # reorder adjacent markers ([5][4] → [4][5]) so each citation site
    # also reads smallest-first.
    answer, cited = renumber_citations_in_order(answer, cited)
    answer = reorder_adjacent_citations(answer)
    history.append({"role": "assistant", "content": answer, "tier": tier})
    return (answer, tier, cited)


def troubleshoot_regenerate(session: dict, model: str) -> Tuple[str, Optional[str], list]:
    history = session["history"]
    _pop_trailing_assistant(history)
    if not history or history[-1].get("role") != "user":
        return ("(nothing to retry)", None, [])

    tier = history[-1].get("tier")
    answer, used_model = _generate_chat_with_answer_fallback(
        system_prompt=_apply_citation_discipline(ts_mod.TROUBLESHOOT_SYSTEM_PROMPT),
        messages=history,
        model_name=model,
        max_tokens=6144,
    )
    if answer is None:
        fallback = (
            f"(both `{model}` and the fallback model `{ANSWER_FALLBACK_MODEL}` "
            f"returned empty.)\n\nTry a different model from the dropdown "
            f"above and click ⟲ to retry."
        )
        history.append({"role": "assistant", "content": fallback, "tier": tier})
        return (fallback, tier, session.get("last_chunks", []))

    answer = dedupe_tier_banner(answer)
    answer, _ = verify_quote_citations(answer, session.get("last_chunks", []))
    # Strip any stray [INFER]/[USER]/[?] markers the LLM might still emit
    # despite the prompt now disallowing them. Only [n]/[n?] remain.
    answer = strip_legacy_markers(answer)
    answer = answer + _fallback_footer(model, used_model)
    cited, _not_cited = partition_cited_and_retrieved(answer, session.get("last_chunks", []))
    session["last_chunks_not_cited"] = _not_cited
    # The UI panel below the message lists every cited chunk, so the
    # LLM's plaintext "SOURCES: [N] filename…" tail is redundant. Strip
    # it AFTER partition (which still parsed it for index union) and
    # BEFORE history append (so the model doesn't see its own stale list).
    answer = strip_sources_block(answer)
    # Drop any orphan ═══ / === / --- divider lines.
    answer = strip_ascii_dividers(answer)
    # Renumber inline citations + reorder cited list by first-appearance
    # in the body so the panel reads like an academic bibliography: [1],
    # [2], [3], … with no gaps and matching the prose order. Then
    # reorder adjacent markers ([5][4] → [4][5]) so each citation site
    # also reads smallest-first.
    answer, cited = renumber_citations_in_order(answer, cited)
    answer = reorder_adjacent_citations(answer)
    history.append({"role": "assistant", "content": answer, "tier": tier})
    return (answer, tier, cited)


def maintenance_regenerate(session: dict, model: str) -> Tuple[str, Optional[str], list]:
    history = session["history"]
    _pop_trailing_assistant(history)

    phase = session.get("maint_phase", "intake")
    state: maint_mod.MaintenanceState = session["maintenance_state"]

    if phase == "qa":
        # For the ops-info -> implicit-advice path, last_qa_question is the
        # implicit "what should I do today?" prompt, not the literal last
        # user message (which is the routine/last-op prose). Prefer the
        # tracked question.
        last_q = session.get("last_qa_question") or _last_user_message(history)
        if not last_q:
            return ("(nothing to retry)", None, [])
        answer, tier, chunks, not_cited = _maint_answer_no_retry(state, last_q, model)
        session["last_chunks"] = chunks
        session["last_chunks_not_cited"] = not_cited
        history.append({"role": "assistant", "content": answer, "tier": tier})
        return (answer, tier, chunks)

    if phase == "awaiting_emergency":
        reply = maint_mod.ESCALATION_OFFER_TEMPLATE
        history.append({"role": "assistant", "content": reply})
        return (reply, None, [])

    if phase == "awaiting_ops_info":
        history.append({"role": "assistant", "content": OPS_INFO_PROMPT})
        return (OPS_INFO_PROMPT, None, [])

    if phase == "awaiting_confirm":
        reply = (
            state.as_summary_text()
            + "\n\nDoes that look right? Reply `yes` to confirm and continue, "
            "or correct anything that's wrong."
        )
        history.append({"role": "assistant", "content": reply})
        return (reply, None, [])

    # intake (or anything else)
    followup = maint_mod.compose_intake_followup(state)
    reply = followup or maint_mod.GREETING
    history.append({"role": "assistant", "content": reply})
    return (reply, None, [])
