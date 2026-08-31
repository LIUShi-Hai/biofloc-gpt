"""
Biofloc RAG — Shared helpers
=============================
Common utilities used by startup, troubleshoot, maintenance, and pause modules.
"""

import re
import textwrap

from rag_query import retrieve_and_rerank


# ============================================================
# CONFIRMATION DETECTION
# ============================================================

INTAKE_COMPLETE_MARKER = "[INTAKE COMPLETE - awaiting confirmation]"

CONFIRMATION_PATTERNS = [
    r"^yes\b", r"^yep\b", r"^yeah\b", r"^correct\b", r"^right\b",
    r"^ok\b", r"^okay\b", r"^good\b", r"^great\b", r"^perfect\b",
    r"^confirmed\b", r"^confirm\b", r"^proceed\b", r"^draft\b",
    r"^go ahead\b", r"^go for it\b", r"^looks good\b", r"^all good\b",
    r"^all correct\b", r"^that's right\b", r"^thats right\b",
    r"^that's correct\b", r"^thats correct\b",
]


def is_user_confirming(user_msg: str, last_assistant_msg: str) -> bool:
    """True iff prior assistant turn marked intake-complete AND user is confirming."""
    if not last_assistant_msg:
        return False
    if INTAKE_COMPLETE_MARKER not in last_assistant_msg:
        return False
    msg_lower = user_msg.strip().lower()
    # Allow longer confirmation messages (up to 50 words) but the marker is the gate
    if len(msg_lower.split()) > 50:
        return False
    return any(re.search(p, msg_lower) for p in CONFIRMATION_PATTERNS)


# ============================================================
# CONVERSATION STATE
# ============================================================

def new_session():
    return {
        "history":     [],
        "last_chunks": [],
        "has_drafted": False,
        "mode":        None,    # "startup" | "troubleshoot" | "maintenance" | "pause"
    }


def last_assistant_content(history) -> str:
    for turn in reversed(history):
        if turn["role"] == "assistant":
            return turn["content"]
    return ""


def safe_print(text: str):
    """Strip invalid surrogate/control characters before printing."""
    clean = text.encode("utf-8", errors="replace").decode("utf-8")
    print(clean)


# ============================================================
# CONTEXT BLOCK FORMATTING
# ============================================================

def dedupe_paper_chunks_by_doi(chunks: list) -> list:
    """Collapse same-DOI paper chunks into single composite entries.

    Returns a new list with:
      - All expert-guide chunks (source_type == "expert_guide") first,
        unchanged (no dedup — there is only one book).
      - Then one composite entry per unique paper DOI. If multiple raw
        chunks share a DOI, the composite's `text` is the concatenated
        passages with "(passage X of Y from this paper)" markers; the
        rerank_score is the max across the group; other fields come
        from the highest-scoring chunk in the group.

    The returned list is the canonical "what the LLM sees" list — every
    [n] the LLM emits in its response maps 1-to-1 to this list's
    1-based position. Store it in session and feed it to both
    format_context_block AND partition_cited_and_retrieved so the
    panel numbering matches the body's inline citations.

    Calling this function twice is idempotent: the second call sees no
    same-DOI groups (each unique DOI already has exactly one entry).
    """
    if not chunks:
        return []

    expert = [dict(c) for c in chunks if c.get("source_type") == "expert_guide"]
    paper  = [c for c in chunks if c.get("source_type") != "expert_guide"]

    groups: dict = {}     # doi -> list of source chunks (in input order)
    order: list = []      # first-encounter DOI order
    for c in paper:
        doi = c.get("doi") or "unknown"
        if doi not in groups:
            groups[doi] = []
            order.append(doi)
        groups[doi].append(c)

    merged = []
    for doi in order:
        group = groups[doi]
        if len(group) == 1:
            merged.append(dict(group[0]))
            continue
        top = max(group, key=lambda c: c.get("rerank_score", 0.0))
        parts = []
        for j, c in enumerate(group, 1):
            text = (c.get("text") or "").strip()
            parts.append(f"(passage {j} of {len(group)} from this paper)\n{text}")
        composite = dict(top)
        composite["text"] = "\n\n---\n\n".join(parts)
        composite["doi"] = group[0].get("doi") or top.get("doi") or "unknown"
        composite["source_type"] = "research_paper"
        merged.append(composite)

    return expert + merged


def format_context_block(chunks) -> str:
    """Render retrieved chunks as a numbered [n] context block for the LLM.

    Two source types are handled:
      - Expert-guide chunks (source_type == "expert_guide"): from the
        Avnimelech textbook, dedicated channel. Emit a header like
        "EXPERT GUIDE: Avnimelech (2015), Ch. {chapter}" or "Sec.
        {section}". No deduplication — there is only one book.
      - Research-paper chunks (everything else): each UNIQUE DOI gets
        exactly one [n] number. Same-DOI chunks are concatenated under
        their shared [n] with explicit "passage X of Y" markers so the
        LLM still sees all retrieved content. First-encounter ordering
        is preserved.

    The DOI-dedup logic lives in `dedupe_paper_chunks_by_doi` so callers
    can apply it BEFORE storing chunks in session — keeping the LLM's
    [n] numbering aligned with `partition_cited_and_retrieved`'s
    display_index. Calling dedupe_paper_chunks_by_doi here defensively
    means this function works correctly whether the caller passed raw
    or pre-deduped chunks (idempotent).

    Original-issue context: Issue 1 in
    validation_logs/citation_issues_2026-05-19.md called for DOI
    deduplication. That logic is preserved.
    """
    if not chunks:
        return "(no relevant passages retrieved)"

    chunks = dedupe_paper_chunks_by_doi(chunks)

    blocks = []
    for n, c in enumerate(chunks, 1):
        text = (c.get("text") or "").strip().replace("\n\n", "\n")
        if c.get("source_type") == "expert_guide":
            if len(text) > 1500:
                text = text[:1500] + " ..."
            chapter = (c.get("chapter") or "").strip()
            section = (c.get("section") or "").strip()
            if chapter and section:
                header = f"EXPERT GUIDE: Avnimelech (2015), Ch. {chapter} / {section}"
            elif chapter:
                header = f"EXPERT GUIDE: Avnimelech (2015), Ch. {chapter}"
            elif section:
                header = f"EXPERT GUIDE: Avnimelech (2015), Sec. {section}"
            else:
                header = "EXPERT GUIDE: Avnimelech (2015)"
            blocks.append(f"[{n}] {header}\n{text}")
        else:
            doi = c.get("doi") or "unknown"
            # Composite multi-passage text already had passage markers
            # added during dedup. For single-passage chunks, just clip
            # at 1500 chars; for multi-passage composites we let the
            # full markered body through (already shaped by dedup).
            if "(passage " in text and "from this paper)" in text:
                body = text
            else:
                if len(text) > 1500:
                    text = text[:1500] + " ..."
                body = text
            blocks.append(f"[{n}] DOI: {doi}\n{body}")

    return "\n\n".join(blocks)


# ============================================================
# COMMANDS
# ============================================================

def print_help():
    print(textwrap.dedent("""
        Commands:
          /model <name>    Switch LLM
          /sources         Show retrieved chunks from most recent retrieval
          /mode            Switch regime (startup/troubleshoot/maintenance/pause)
          /restart         Start a fresh session in current mode
          /help            This message
          /quit            Exit
    """).strip())


def print_sources(chunks):
    if not chunks:
        print("No retrieval performed yet in this session.")
        return
    print(f"\n--- Last retrieval ({len(chunks)} chunks) ---\n")
    for i, c in enumerate(chunks, 1):
        print(f"[{i}] rerank={c['rerank_score']:.4f}  "
              f"DOI: {c['doi']}  "
              f"chunk {c['chunk_index']+1}/{c['total_chunks']}")
        print(textwrap.fill(
            c["text"][:500] + ("..." if len(c["text"]) > 500 else ""),
            width=80, initial_indent="    ", subsequent_indent="    "
        ))
        print()


# ============================================================
# SPECIES EXTRACTION
# ============================================================
# Moved here from rag_startup.py so Maintenance and Pause can share the
# same logic without depending on Startup directly.

def extract_target_species(history) -> str:
    """Best-effort extraction of the target species from the conversation.

    Looks for the assistant's most recent intake summary, then for explicit
    'Target species:' lines.
    """
    for turn in reversed(history):
        if turn["role"] == "assistant":
            for line in turn["content"].split("\n"):
                line_lower = line.lower()
                if "target species" in line_lower or "species:" in line_lower:
                    cleaned = re.sub(
                        r"^[\-\*\s]*\**[Tt]arget\s*species\**:?\s*", "", line
                    )
                    cleaned = re.sub(r"\*+", "", cleaned).strip()
                    cleaned = cleaned.split("(")[0].strip()
                    if cleaned and len(cleaned) < 80:
                        return cleaned
    return ""


# ============================================================
# HARDCODED REFUSAL LIST
# ============================================================
# Species/groups where the system declines to provide BFT guidance
# (even exploratory). Rationale documented in paper's Methods section.

REFUSE_SPECIES_KEYWORDS = [
    # IUCN Critically Endangered or worse — formal ethical approval required
    "anguilla anguilla", "european eel",
    "thunnus thynnus", "atlantic bluefin tuna",
    "andrias davidianus", "chinese giant salamander",
    "pangasianodon gigas", "mekong giant catfish",

    # Cold-water salmonids — BFT literature is warm-water; analog gap too large
    "salmo salar", "atlantic salmon",
    "oncorhynchus mykiss", "rainbow trout",
    "salmo trutta", "brown trout",
    "salvelinus alpinus", "arctic char",

    # Non-fish/crustacean taxa — outside corpus scope
    "octopus", "squid",
    "xenopus", " frog ", "rana ",
    "turtle", "terrapin",
    "alligator", "crocodile",
    "seal", "dolphin", "manatee",

    # Obligate air-breathers with specialized respiration
    "lungfish",
    "arapaima", "arapaima gigas",
]


def check_hardcoded_refusal(text: str):
    """Check if any user text matches a refusal keyword.
    Returns the matched keyword if a refusal applies, else None.
    """
    text_lower = text.lower()
    for kw in REFUSE_SPECIES_KEYWORDS:
        if kw in text_lower:
            return kw
    return None


# ============================================================
# TIER 1 SPECIES AND TIER THRESHOLDS
# ============================================================

TIER_1_SPECIES = [
    "Litopenaeus vannamei",
    "Penaeus vannamei",            # synonym
    "Oreochromis niloticus",
]

# Species-evidence thresholds (used for Regime A — fish/shrimp production)
SPECIES_STRONG_MIN_MENTIONS   = 5
SPECIES_STRONG_MIN_SCORE      = 0.50
SPECIES_MODERATE_MIN_MENTIONS = 2
SPECIES_MODERATE_MIN_SCORE    = 0.40

# Protocol-level (general BFT) retrieval thresholds — used in all regimes
PROTOCOL_QUALITY_STRONG   = 0.50
PROTOCOL_QUALITY_MODERATE = 0.20


# ============================================================
# SPECIES EVIDENCE CHECK
# ============================================================

def species_evidence_check(species_name: str) -> dict:
    """Run a species-specific retrieval to gauge how much direct evidence exists.

    Returns dict with:
        chunks:           retrieved chunks (top-10 reranked)
        top_score:        top-1 rerank score
        species_mentions: count of chunks whose text actually mentions
                          the species name (substring, case-insensitive)
    """
    query = f"{species_name} biofloc culture aquaculture"
    chunks = retrieve_and_rerank(query, top_k_retrieve=30, top_k_rerank=10)
    top_score = chunks[0]["rerank_score"] if chunks else 0.0

    name_lower = species_name.lower()
    name_parts = name_lower.split()
    species_mentions = 0
    for c in chunks:
        text_lower = c["text"].lower()
        if name_lower in text_lower:
            species_mentions += 1
        elif name_parts and name_parts[-1] in text_lower:
            species_mentions += 1

    return {
        "chunks":           chunks,
        "top_score":        top_score,
        "species_mentions": species_mentions,
    }


# ============================================================
# TIER CLASSIFICATION
# ============================================================
# Three forms of the same primitive:
#   classify_tier(top_score, mentions)         — lowest-level, takes raw numbers
#   classify_tier_from_species(species_evidence) — for species_evidence_check output
#   classify_tier_from_concept(concept_evidence) — for concept_evidence_check output

def classify_tier(top_score: float, mentions: int) -> str:
    """Map raw evidence numbers to a tier label.
    Returns one of: 'STRONG', 'MODERATE', 'WEAK', 'NONE'.
    """
    if mentions >= SPECIES_STRONG_MIN_MENTIONS and top_score >= SPECIES_STRONG_MIN_SCORE:
        return "STRONG"
    if mentions >= SPECIES_MODERATE_MIN_MENTIONS and top_score >= SPECIES_MODERATE_MIN_SCORE:
        return "MODERATE"
    if top_score >= PROTOCOL_QUALITY_MODERATE:
        return "WEAK"
    return "NONE"


def classify_tier_from_species(species_evidence: dict) -> str:
    """Tier classifier for species-evidence dicts (from species_evidence_check).
    Identical behavior to the original rag_startup.classify_tier().
    """
    return classify_tier(
        top_score=species_evidence["top_score"],
        mentions=species_evidence["species_mentions"],
    )


def classify_tier_from_concept(concept_evidence: dict) -> str:
    """Tier classifier for concept-evidence dicts (from concept_evidence_check).

    Uses the same thresholds as species classification — the 'mentions'
    semantics shift from 'chunks naming the species' to 'chunks passing
    the multi-family concept check', but the numerical thresholds remain
    meaningful.
    """
    return classify_tier(
        top_score=concept_evidence["top_score"],
        mentions=concept_evidence["concept_mention_count"],
    )
