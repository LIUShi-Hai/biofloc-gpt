"""
Citation verification post-processing layer for the BFT RAG system.

Four layers run after LLM generation, before the response is shown:

  Layer 1: Detect quantitative claims (values with units, recommended-
           value phrasings) that lack any [n] citation. Append the flag
           "[claim lacks citation — verify against primary literature]".

  Layer 2: For each existing [n] citation, make a cheap LLM judgment
           call asking whether the cited chunk's text actually supports
           the surrounding claim — distinguishing semantic relevance
           from evidential support. Append PARTIAL or NOT_SUPPORTED
           flags inline.

  Layer 3: Detect threshold-relational claims of the form
           "X is below/above/within [the] critical/safe/optimal
           threshold" and flag them as not numerically verified —
           the system cannot perform arithmetic verification of
           thresholds.

  Layer 4: Append a CITATION ACCURACY REPORT at the end of the response
           with quantified statistics.

The orchestrator `verify_response()` is called from rag_assistant.py
after each LLM generation. It skips REFUSE, NONE, and EMERGENCY tiers
and is fully disablable via the module-level ENABLE_CITATION_VERIFICATION
flag.

Design principles:
  - Visible, not silent. All failures flagged in rendered output.
  - Never abort. Always show the full protocol with flags.
  - Cheap verifier model (deepseek default, gpt-mini fallback).
  - Conservative on missing citations; strict on assertive claims.
  - Skip sections clearly labeled Assumptions/Limitations and SOURCES.
"""

import re
import time
from typing import Optional

from llm_backends import generate


# ============================================================
# Configuration
# ============================================================

ENABLE_CITATION_VERIFICATION = True
# Default verifier: gpt-mini. DeepSeek V4 was previously tried first
# but emptied on the verifier prompt 80%+ of the time despite
# max_tokens=200, forcing the fallback to gpt-mini anyway and doubling
# per-citation latency. We now skip DeepSeek entirely; gpt-mini handles
# verification directly. Set VERIFIER_FALLBACK_MODEL to a model name
# (e.g. "claude-sonnet") to re-enable a fallback layer.
VERIFIER_MODEL = "gpt-mini"
VERIFIER_FALLBACK_MODEL = None
VERIFIER_MAX_TOKENS = 200
VERIFIER_TEMPERATURE = 0.0


# ============================================================
# Flag strings
# ============================================================

_FLAG_MISSING = (
    " [claim lacks citation — verify against primary literature]"
)
_FLAG_PARTIAL = (
    " [partial support — citation discusses related topic but not the specific claim]"
)
_FLAG_NOTSUPP = (
    " [citation does not directly support this claim]"
)
_FLAG_THRESHOLD = (
    " [numerical threshold claim — values not independently verified against cited literature]"
)


# ============================================================
# Regex patterns
# ============================================================

# Citation marker — handles plain [n], grouped [n, m], tagged
# [n, general], [n, analog: Species], [n, general; m, general] etc.
_CITATION_RE = re.compile(r"\[\d+(?:\s*[,;]\s*[^\]\n]+)?\]")

# Quantitative value with unit. Curated unit list to avoid false
# positives like "Section 5" or "Hypothesis 1".
_QUANT_UNIT = (
    r"mg/L|µg/L|ug/L|g/L|"
    r"ppt|ppm|"
    r"°C|°F|"
    r"%|"
    r"kg/m3|kg/m³|kg/ha|"
    r"ind/m2|ind/m²|ind/m3|ind/m³|"
    r"PL/m2|PL/m²|PL/m3|PL/m³|"
    r"mL/L|"
    r"kg/day|kg/d|"
    r"g/day|g/d"
)
_QUANT_VALUE_RE = re.compile(
    rf"\b\d+(?:\.\d+)?\s*(?:{_QUANT_UNIT})\b",
    re.IGNORECASE,
)

# C:N (or C/N) ratio — distinct because the unit form is "X:Y", not unit-suffixed.
_CN_RATIO_RE = re.compile(r"\bC[:/]N\s+ratio\s+of\s+\d+(?:\.\d+)?(?:\s*:\s*\d+(?:\.\d+)?)?", re.IGNORECASE)

# Recommended-value phrasing — verb+number pattern.
_REC_VALUE_RE = re.compile(
    r"\b(?:target|maintain|aim\s+for|add|dose|feed\s+at|"
    r"stocking\s+density(?:\s+of)?|salinity\s+of|temperature\s+of|"
    r"TAN(?:\s+target)?(?:\s+of)?|target\s+TAN)\s+\d+",
    re.IGNORECASE,
)

# Threshold-relational claim. Captures "VALUE UNIT [is/are] [both]
# below/above/within/exceeds/under/over/outside [the/its]
# critical/safe/optimal/acceptable/toxic/recommended [threshold/range/limit]".
_THRESHOLD_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mg/L|µg/L|ug/L|g/L|ppt|ppm|°C|°F|%|mL/L)\s+"
    r"(?:is\s+|are\s+|remains?\s+)?(?:both\s+|all\s+)?"
    r"(?:below|above|within|exceeds?|under|over|outside|exceed)\s+"
    r"(?:the\s+|its\s+)?"
    r"(?:critical|safe|optimal|acceptable|toxic|recommended|safe\s+working)\s*"
    r"(?:threshold|range|limit|level|concentration|value)s?",
    re.IGNORECASE,
)

# Tail-section boundary: the first occurrence marks where Layer 1/2/3
# should stop processing (Assumptions/Limitations and SOURCES are
# honesty-acknowledging sections, not new claims).
_TAIL_BOUNDARY_RE = re.compile(
    r"\n#{0,4}\s*(?:Assumptions\s+and\s+Limitations|"
    r"Critical\s+Unknowns|SOURCES)\b"
    r"|\n═{3,}\s*\n\s*CITATION\s+ACCURACY\s+REPORT",
    re.IGNORECASE,
)

# Extract tier label from the augmented user message.
_TIER_IN_AUGMENTED_RE = re.compile(
    r"EVIDENCE\s+TIER\s*:\s*([A-Z]+)",
    re.IGNORECASE,
)

# CONTEXT block in the augmented user message (per build_drafting_message
# and equivalent troubleshoot wrappers).
_CONTEXT_BLOCK_RE = re.compile(
    r"---\s*BEGIN\s+CONTEXT[^\-]*---\s*\n(.+?)\n---\s*END\s+CONTEXT\s*---",
    re.DOTALL,
)

# Chunk entries inside the context block — produced by
# format_context_block. Two header shapes:
#   "[N] DOI: <doi>\n<text>"                              (research paper)
#   "[N] EXPERT GUIDE: Avnimelech (2015), ...\n<text>"   (expert KB)
# Parsing both transparently means Layer 2's verifier treats expert
# citations equivalently — same SUPPORTS/PARTIAL/NOT_SUPPORTED judgment.
_CHUNK_ENTRY_RE = re.compile(
    r"\[(\d+)\]\s+(?:DOI:|EXPERT\s+GUIDE:)[^\n]*\n(.+?)"
    r"(?=\n\[\d+\]\s+(?:DOI:|EXPERT\s+GUIDE:)|\Z)",
    re.DOTALL | re.IGNORECASE,
)


# ============================================================
# Verifier LLM prompt
# ============================================================

VERIFIER_SYSTEM = (
    "You are a strict citation auditor for aquaculture literature. "
    "Distinguish between semantic relevance (the chunk discusses a "
    "related topic) and evidential support (the chunk's text directly "
    "establishes the specific claim being made). Only the latter "
    "justifies a citation.\n\n"
    "For the given claim and chunk text, output exactly one of these "
    "single-word judgments: SUPPORTS, PARTIAL, NOT_SUPPORTED.\n\n"
    "SUPPORTS = chunk explicitly states the specific value, threshold, "
    "or recommendation in the claim.\n"
    "PARTIAL = chunk discusses the general topic but doesn't establish "
    "the specific claim.\n"
    "NOT_SUPPORTED = chunk is about a different topic, species, or "
    "condition."
)


# ============================================================
# Helpers
# ============================================================

def _extract_tier(augmented_user_msg: str) -> str:
    if not augmented_user_msg:
        return ""
    m = _TIER_IN_AUGMENTED_RE.search(augmented_user_msg)
    if not m:
        return ""
    return m.group(1).upper().strip()


def _extract_chunks_by_index(augmented_user_msg: str) -> dict:
    """Parse the augmented user message and return {n: chunk_text}.
    Returns {} if no context block."""
    if not augmented_user_msg:
        return {}
    cb = _CONTEXT_BLOCK_RE.search(augmented_user_msg)
    if not cb:
        return {}
    block = cb.group(1)
    chunks = {}
    for m in _CHUNK_ENTRY_RE.finditer(block):
        idx = int(m.group(1))
        text = m.group(2).strip()
        chunks[idx] = text
    return chunks


def _split_body_and_tail(response: str) -> tuple:
    """Return (body, tail) where tail starts at the first
    Assumptions/Limitations / SOURCES / Critical-Unknowns / Citation-
    Accuracy heading. Layers 1-3 operate on body only."""
    m = _TAIL_BOUNDARY_RE.search(response)
    if not m:
        return response, ""
    return response[: m.start()], response[m.start():]


def _iter_sentences(text: str):
    """Yield (sentence_text, start_pos, end_pos) for each sentence in
    text. A sentence ends at .!? followed by whitespace+uppercase, or
    at a newline, or at end-of-text. Approximate — false splits in
    abbreviations are acceptable; they only affect detector granularity
    not correctness."""
    if not text:
        return
    # Find boundary positions: after .!? when followed by ws+uppercase.
    # Also split on double-newlines (paragraph breaks).
    boundaries = [0]
    for m in re.finditer(r"[.!?](\s+)(?=[A-Z])|\n\s*\n", text):
        boundaries.append(m.end())
    boundaries.append(len(text))
    seen = set()
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        if (start, end) in seen:
            continue
        seen.add((start, end))
        sent = text[start:end]
        if sent.strip():
            yield sent, start, end


def _has_quantitative_claim(sent: str) -> bool:
    """True iff the sentence contains a value-with-unit, a C:N ratio
    statement, or a recommended-value verb+number pattern."""
    return bool(
        _QUANT_VALUE_RE.search(sent)
        or _CN_RATIO_RE.search(sent)
        or _REC_VALUE_RE.search(sent)
    )


def _has_threshold_claim(sent: str) -> bool:
    return bool(_THRESHOLD_RE.search(sent))


def _has_citation(sent: str) -> bool:
    return bool(_CITATION_RE.search(sent))


# ============================================================
# Layer 2 — verifier LLM call
# ============================================================

def _verify_citation_pair(claim: str, chunk_text: str, model: Optional[str] = None) -> str:
    """Single verifier call. Returns one of:
        'SUPPORTS', 'PARTIAL', 'NOT_SUPPORTED'.
    Returns 'PARTIAL' (conservative) on empty or unparseable response."""
    primary = model or VERIFIER_MODEL

    user_prompt = (
        f"Claim: {claim.strip()}\n"
        f"Cited chunk text: {chunk_text.strip()[:1500]}\n"
        f"Judgment:"
    )

    def _try(m):
        try:
            r = generate(
                system_prompt=VERIFIER_SYSTEM,
                user_prompt=user_prompt,
                model_name=m,
                max_tokens=VERIFIER_MAX_TOKENS,
                temperature=VERIFIER_TEMPERATURE,
            )
            return (r or "").strip()
        except Exception as e:
            print(f"[VERIFIER] {m} error: {e}")
            return ""

    raw = _try(primary)
    if not raw and VERIFIER_FALLBACK_MODEL and VERIFIER_FALLBACK_MODEL != primary:
        print(f"[VERIFIER] {primary} empty, falling back to {VERIFIER_FALLBACK_MODEL}")
        raw = _try(VERIFIER_FALLBACK_MODEL)

    if not raw:
        print("[VERIFIER] both primary and fallback empty; treating as PARTIAL")
        return "PARTIAL"

    up = raw.upper()
    # Order matters: NOT_SUPPORTED includes "SUPPORTED" as substring.
    if "NOT_SUPPORTED" in up or "NOT SUPPORTED" in up:
        return "NOT_SUPPORTED"
    if "PARTIAL" in up:
        return "PARTIAL"
    if "SUPPORTS" in up or "SUPPORT" in up:
        return "SUPPORTS"
    print(f"[VERIFIER] unparseable response, treating as PARTIAL. raw={raw[:80]!r}")
    return "PARTIAL"


# ============================================================
# Body-level processing — Layers 1, 2, 3 combined
# ============================================================

def _process_body(
    body: str,
    chunks_by_index: dict,
    model: Optional[str] = None,
) -> tuple:
    """Walk sentences in body. For each, apply Layer 1 (missing-cite),
    Layer 2 (verify citations), Layer 3 (threshold flag). Returns
    (annotated_body, stats_dict)."""
    flag_inserts = []  # list of (insert_pos, flag_text)

    n_quant_total = 0
    n_supports = 0
    n_partial = 0
    n_notsupp = 0
    n_missing = 0
    n_threshold = 0
    verification_times = []

    for sent, sent_start, sent_end in _iter_sentences(body):
        has_quant = _has_quantitative_claim(sent)
        has_thresh = _has_threshold_claim(sent)
        cites = list(_CITATION_RE.finditer(sent))

        # ── Layer 3: threshold-relational claim ──
        # Append regardless of citation; this is the "system can't do
        # arithmetic verification of thresholds" honest flag.
        if has_thresh:
            n_threshold += 1
            # Insert after sentence-ending punctuation if present, else at sent_end
            insert_at = sent_end
            # If the sentence ends with whitespace, place flag before it
            tail_ws_len = len(sent) - len(sent.rstrip())
            insert_at = sent_end - tail_ws_len
            flag_inserts.append((insert_at, _FLAG_THRESHOLD))

        if not has_quant:
            continue

        n_quant_total += 1

        # ── Layer 1: missing citation ──
        if not cites:
            n_missing += 1
            tail_ws_len = len(sent) - len(sent.rstrip())
            insert_at = sent_end - tail_ws_len
            flag_inserts.append((insert_at, _FLAG_MISSING))
            continue

        # ── Layer 2: verify each citation ──
        judgments = []
        for cm in cites:
            nums = re.findall(r"\d+", cm.group(0))
            if not nums:
                continue
            n_idx = int(nums[0])
            chunk_text = chunks_by_index.get(n_idx, "")
            if not chunk_text:
                # No chunk available for verification — skip; don't
                # mark as supported or unsupported.
                continue
            t0 = time.time()
            judgment = _verify_citation_pair(sent, chunk_text, model=model)
            verification_times.append(time.time() - t0)
            judgments.append(judgment)
            # Insert flag right after the [n] marker if non-SUPPORTS.
            insert_at_abs = sent_start + cm.end()
            if judgment == "PARTIAL":
                flag_inserts.append((insert_at_abs, _FLAG_PARTIAL))
            elif judgment == "NOT_SUPPORTED":
                flag_inserts.append((insert_at_abs, _FLAG_NOTSUPP))

        # Aggregate per-claim category. Per spec: SUPPORTS only if all
        # citations support; NOT_SUPPORTED if any are not-supported;
        # PARTIAL otherwise (including mixed and partial cases).
        if not judgments:
            # All cites had no resolvable chunk. Don't count this claim
            # against the supports/partial/notsupp totals; keep it out
            # of all categories (it's neither verified nor missing).
            # Subtract it from quant_total so percentages add up.
            n_quant_total -= 1
            continue
        if all(j == "SUPPORTS" for j in judgments):
            n_supports += 1
        elif any(j == "NOT_SUPPORTED" for j in judgments):
            n_notsupp += 1
        else:
            n_partial += 1

    # Insert all flags in reverse position order so earlier positions
    # remain valid as we splice.
    annotated = body
    for pos, flag in sorted(flag_inserts, key=lambda x: -x[0]):
        annotated = annotated[:pos] + flag + annotated[pos:]

    stats = {
        "n_quant_total": n_quant_total,
        "n_supports": n_supports,
        "n_partial": n_partial,
        "n_notsupp": n_notsupp,
        "n_missing": n_missing,
        "n_threshold": n_threshold,
        "verification_times": verification_times,
    }
    return annotated, stats


# ============================================================
# Layer 4 — Citation Accuracy Report
# ============================================================

def _pct(n: int, total: int) -> str:
    if total <= 0:
        return "0%"
    return f"{round(100.0 * n / total)}%"


def _build_report(stats: dict, model_name: str) -> str:
    total = stats.get("n_quant_total", 0)
    n_supports = stats.get("n_supports", 0)
    n_partial = stats.get("n_partial", 0)
    n_notsupp = stats.get("n_notsupp", 0)
    n_missing = stats.get("n_missing", 0)
    n_threshold = stats.get("n_threshold", 0)
    times = stats.get("verification_times", []) or []
    total_time = sum(times)
    per_avg = (total_time / len(times)) if times else 0.0

    return (
        "═══════════════════════════════════════════════════════════\n"
        "CITATION ACCURACY REPORT\n"
        "═══════════════════════════════════════════════════════════\n"
        f"Total quantitative claims detected:           {total}\n"
        f"  With direct citation support:               {n_supports} ({_pct(n_supports, total)})\n"
        f"  With partial citation support:              {n_partial} ({_pct(n_partial, total)})\n"
        f"  With non-supporting citations:              {n_notsupp} ({_pct(n_notsupp, total)})\n"
        f"  Lacking citations:                          {n_missing} ({_pct(n_missing, total)})\n"
        "\n"
        f"Threshold-relational claims (not numerically verified): {n_threshold}\n"
        "\n"
        f"Verification model used: {model_name}\n"
        f"Verification time: {total_time:.1f}s ({per_avg:.2f}s/citation avg)\n"
        "\n"
        "Flagged claims are marked inline with [bracketed tags].\n"
        "Independently verify flagged claims against primary literature.\n"
        "═══════════════════════════════════════════════════════════"
    )


# ============================================================
# Public entry point
# ============================================================

def verify_response(
    response: str,
    augmented_user_msg: Optional[str] = None,
    chunks_by_index: Optional[dict] = None,
    tier: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    """Apply Layers 1-4 to `response` and return the annotated version.

    Args:
        response:          the LLM-generated response text.
        augmented_user_msg: the user prompt used to generate the
                           response. Used to extract tier + chunk index
                           if those aren't passed explicitly.
        chunks_by_index:   optional pre-extracted {n: chunk_text} map.
        tier:              optional tier label override.
        model:             optional verifier-model override (default:
                           module-level VERIFIER_MODEL with fallback to
                           VERIFIER_FALLBACK_MODEL).

    Returns:
        The response with inline flags inserted and a Citation Accuracy
        Report appended. Returns the original response unchanged if
        verification is disabled or the tier is one of EMERGENCY /
        REFUSE / NONE.
    """
    if not ENABLE_CITATION_VERIFICATION:
        return response
    if not response or not response.strip():
        return response

    # Resolve tier
    if tier is None:
        tier = _extract_tier(augmented_user_msg or "")
    tier = (tier or "").upper().strip()
    if tier in {"EMERGENCY", "REFUSE", "NONE"}:
        return response

    # Resolve chunks
    if chunks_by_index is None:
        chunks_by_index = _extract_chunks_by_index(augmented_user_msg or "")

    # Split body / tail; only process body
    body, tail = _split_body_and_tail(response)

    annotated_body, stats = _process_body(body, chunks_by_index, model=model)

    model_used = (model or VERIFIER_MODEL)
    report = _build_report(stats, model_used)

    out = annotated_body + tail
    if not out.endswith("\n"):
        out += "\n"
    out += "\n" + report
    return out
