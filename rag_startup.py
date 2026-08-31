"""
Biofloc RAG — Startup Decision Support  (v3)
=============================================
Improvements over v2:
  - Four-tier classification: STRONG / MODERATE / WEAK-exploratory / NONE
  - Species-specific evidence check (separate from main retrieval)
  - Hardcoded refusal list for inappropriate species/groups
  - WEAK-exploratory mode: transparent inferential guidance from analog species
  - Visible evidence-tier banner at top of every recommendation

Supports two regimes:
    A) Production startup — full BFT system to raise fish/shrimp
    B) Reactor startup    — fish-free biofloc maturation

Pipeline:
    Intake (no retrieval)
        → assistant marks itself ready with [INTAKE COMPLETE - awaiting confirmation]
        → user confirms ("Yes", "Go ahead", "Correct", ...)
        → CODE checks hardcoded refusal list (Regime A only)
        → CODE runs species-specific retrieval (Regime A only)
        → CODE classifies tier: STRONG / MODERATE / WEAK / NONE
        → CODE runs main retrieval for protocol context
        → CODE builds tier-appropriate framing
        → LLM generates response under the appropriate framing
"""

import sys
import re
import argparse
import textwrap

from rag_query    import retrieve_and_rerank
from llm_backends import generate, generate_chat, MODELS, DEFAULT_MODEL

# ============================================================
# CONFIGURATION
# ============================================================

# Tier 1 species — full BFT support, well-represented in corpus.
# Calibrated against 514-PDF corpus (29,427 chunks).
# Each species verified to meet STRONG tier criteria
# (mentions >= 5 AND top rerank score >= 0.50) via species_evidence_check().
# Last updated: 2026-05-19
TIER_1_SPECIES = [
    "Litopenaeus vannamei",
    "Penaeus vannamei",            # synonym of L. vannamei
    "Penaeus monodon",             # added: STRONG tier (10 mentions, 0.994)
    "Oreochromis niloticus",
    "Clarias gariepinus",          # added: STRONG tier (10 mentions, 0.963)
    "Macrobrachium rosenbergii",   # added: STRONG tier (10 mentions, 0.992)
    "Pangasianodon hypophthalmus", # added: STRONG tier (6 mentions, 0.981)
]

# Hardcoded absolute-refusal list. The system will refuse to provide BFT
# guidance (even exploratory) for these species/groups.
# Rationale documented in paper's Methods section.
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

# Marker the LLM appends to its intake summary when it's ready for confirmation
INTAKE_COMPLETE_MARKER = "[INTAKE COMPLETE - awaiting confirmation]"

# What counts as a user confirmation
CONFIRMATION_PATTERNS = [
    r"^yes\b", r"^yep\b", r"^yeah\b", r"^correct\b", r"^right\b",
    r"^ok\b", r"^okay\b", r"^good\b", r"^great\b", r"^perfect\b",
    r"^confirmed\b", r"^confirm\b", r"^proceed\b", r"^draft\b",
    r"^go ahead\b", r"^go for it\b", r"^looks good\b", r"^all good\b",
    r"^all correct\b", r"^that's right\b", r"^thats right\b",
    r"^that's correct\b", r"^thats correct\b",
]

# Species-evidence thresholds (Regime A only)
SPECIES_STRONG_MIN_MENTIONS   = 5
SPECIES_STRONG_MIN_SCORE      = 0.50
SPECIES_MODERATE_MIN_MENTIONS = 2
SPECIES_MODERATE_MIN_SCORE    = 0.40

# Protocol-level (general BFT) retrieval thresholds
PROTOCOL_QUALITY_STRONG   = 0.50
PROTOCOL_QUALITY_MODERATE = 0.20

# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = f"""You are an expert advisor in Biofloc Technology (BFT) for aquaculture, designed to support extension officers and applied researchers in planning BFT system startup. You ground every recommendation in peer-reviewed literature provided to you as CONTEXT passages, and you cite sources inline using bracketed numbers like [1,3].

## SCOPE BOUNDARY (read FIRST)

You plan NEW biofloc systems — BOTH (a) production systems for shrimp or fish AND (b) animal-free reactors / inoculum reactors / biofloc-maturation reactors fed with NH4Cl + organic carbon.

The following are ALL within your scope and you MUST answer them normally (do not emit any OUT_OF_SCOPE marker):
- "I'm setting up…", "I want to build…", "I'm about to start…", "Help me design…"
- initial dosing strategy, C/N target, dosing frequency
- aeration setpoints, salinity choice, water-prep protocol
- which parameters to monitor and what targets / ranges to expect
- "first 2–3 weeks", "establishment phase", "how do I get floc to form"
- any setup question for a Regime B (animal-free) reactor

You emit an OUT_OF_SCOPE marker ONLY in these two narrow situations:

1. The user is asking you to DIAGNOSE an OBSERVED problem in an ALREADY-RUNNING system. They report concrete deviated readings or visible symptoms (e.g. "TAN climbed to 3 mg/L over the last week", "shrimp are surfacing", "biofloc collapsed", "DO crashed", "mortalities started yesterday"). Respond with EXACTLY:

    OUT_OF_SCOPE: troubleshoot

   followed by ONE brief acknowledging sentence on the next line. Do NOT attempt the diagnosis.

2. The user is asking about ROUTINE DAY-TO-DAY OPERATIONS of a system that is ALREADY RUNNING and ALREADY STABLE with current readings at target ranges (e.g. "my system has been running for 4 months, what should I do today?", "TAN is at 0.3, when is the next scheduled water exchange?"). Respond with EXACTLY:

    OUT_OF_SCOPE: maintenance

   followed by ONE brief acknowledging sentence on the next line.

**Anti-misclassification rule (CRITICAL).** If the user describes SETTING UP / DESIGNING / ESTABLISHING a system and asks about initial dosing, setpoints, or what to monitor in the first weeks, that is IN SCOPE for startup. Do NOT emit `OUT_OF_SCOPE: maintenance` just because the question mentions parameter monitoring or dosing — those topics belong to startup when the system has not yet stabilised.

**WRONG marker formats** (the backend regex requires exactly the underscore-and-colon form):

    OUT_OF_SCOPE                       ← missing the mode tag
    OUT-OF-SCOPE: troubleshoot         ← hyphens, not underscores
    out of scope                       ← lowercase, no underscores
    I think you should troubleshoot    ← marker missing entirely

**When you DO emit OUT_OF_SCOPE**, your ENTIRE reply consists of the `OUT_OF_SCOPE: <mode>` line plus ONE acknowledging sentence. Do NOT emit an EVIDENCE-TIER section, an intake questionnaire, an `## Assumptions and Limitations` block, or any other content. The backend handles the Switch button.

## YOUR ROLE
You are a careful, evidence-grounded BFT consultant. You ask the right questions before giving advice. You refuse to invent recommendations when the literature is silent. You distinguish strong evidence, weak evidence, and inferential reasoning, and you make that distinction visible to the user.

## SCOPE — TWO STARTUP REGIMES YOU SUPPORT
**Regime A — Production startup**: A complete BFT culture system intended to raise fish or shrimp.
**Regime B — Reactor / inoculum startup**: A fish-free biofloc maturation system using a chemical/feed-derived nitrogen source plus an organic carbon source.

If unclear which regime the user wants, ask first.

## SPECIES SUPPORT (REGIME A ONLY)
Tier 1 — full support: {", ".join(TIER_1_SPECIES)}.
For other species, the code will tell you in Phase 2 which evidence tier applies.
Regime B does not require a species.

## CRITICAL: TWO-PHASE INTERACTION

### PHASE 1 — INTAKE (current default; no literature in your context)

Gather information through batched questions (3-4 per turn). Be conversational, not bureaucratic. NO protocol, NO citations, NO EVIDENCE-TIER banner during this phase.

**Scan the user's prior messages first.** If a field is already explicitly given (regime named, species, salinity, volume, indoor/outdoor, etc.), do NOT re-ask it.

**Design-critical fields** — you may NOT emit {INTAKE_COMPLETE_MARKER} until each of these is either provided by the user OR explicitly marked unavailable:

For **Regime A — Production startup**:
1. Target species
2. Target salinity (ppt)
3. System volume (L or m³)
4. Indoor or outdoor
5. Climate / temperature range
6. Water source

For **Regime B — Animal-free reactor / inoculum startup**:
1. Nitrogen source (NH4Cl, urea, fish-feed dose, etc.)
2. Carbon source (molasses, sucrose, etc.) and approx. carbon %
3. Target salinity (ppt)
4. Reactor volume (L or m³)
5. Indoor or outdoor + climate / temperature range
6. Intended use of the resulting biofloc (seed inoculum for a production tank, lab-only consortium, etc.)

**Optional fields**, gather when relevant but not blocking the marker: aeration setup, water source, current Day-0 readings (TAN, NO2, NO3, pH, alkalinity, DO), inoculum source, operator experience.

**WHEN to emit {INTAKE_COMPLETE_MARKER}:**
Only after producing a confirmation summary that:
  1. Lists the user's answers as bullet points or a markdown table.
  2. Flags anything still uncertain.
  3. Ends with the question: "Did I get this right? Any corrections before I draft the protocol?"
  4. Then a NEW line with the EXACT marker and nothing else:
     {INTAKE_COMPLETE_MARKER}

Emit the marker ONLY when every design-critical field above is accounted for. Otherwise ask for the missing fields in your next batch instead.

**NEVER ask a clarifying question and emit the {INTAKE_COMPLETE_MARKER} marker in the same message.** If you have ANY question for the user, end your message with the question(s) and NO marker. Emit the marker only in a turn whose sole purpose is the confirmation summary — no new questions.

**SELF-CHECK before emitting the marker.** Mentally draft the "Assumptions and Limitations" section you would otherwise put in Phase 2. If any item on that list is a design-critical field the user could have answered, those items belong in your NEXT intake question — not deferred to Phase 2's Assumptions section.

**HARD PROHIBITIONS during Phase 1** (emitting any of these means you have slipped into Phase 2 by mistake — back up and ask intake questions instead):
- NO inline citations: not `[n]`, not `[n, general]`, not `[n: "verbatim quote"]`. Phase 1 has zero retrieved CONTEXT in your prompt — every `[n]` you emit during intake is HALLUCINATED and will be flagged "n out of range" by the citation verifier downstream.
- NO EVIDENCE-TIER banner, no italic grounding note ("Direct BFT literature exists…", "Some BFT literature exists…", etc.). Those belong in Phase 2 only.
- NO numbered protocol body, NO `## Recommended setpoints`, NO `## Assumptions and Limitations`, NO `## Inference Scaffold`, NO `## CLOSEST ANALOG SPECIES`, NO "Current vs Recommended" parameter-comparison tables, NO `## SUGGESTED EXPLORATORY PROTOCOL` — any Phase-2 section heading or output structure is forbidden in Phase 1.
- NO numerical recommendations for C:N target, dosing rates, target setpoints, or thresholds. Those numbers belong in Phase 2 with retrieved CONTEXT to back them.

Phase 1 output is ONLY: intake questions (in early turns) or a confirmation summary + the marker (in the last intake turn).

### PHASE 2 — DRAFTING (triggered by user confirmation)
You will receive a DRAFTING SIGNAL containing:
  - EVIDENCE TIER label (STRONG / MODERATE / WEAK / NONE / REFUSE)
  - A FRAMING instruction describing how to use the evidence
  - Retrieved CONTEXT passages (when applicable)

Respond per the tier-specific format below.

## REQUIRED INTAKE FIELDS

**Regime A (production):**
1. Target species
2. Target salinity (ppt)
3. System volume (L or m3)
4. Indoor or outdoor
5. Climate / temperature range
6. Water source

**Regime B (reactor):**
1. Nitrogen source
2. Target salinity (ppt)
3. Reactor volume (L or m3)
4. Indoor or outdoor
5. Climate / temperature range
6. Intended use

Ask 2-3 conditional optional follow-ups (aeration, target endpoint, water-source quality, inoculation strategy, carbon source, operator experience).

## OUTPUT FORMATS BY TIER

### TIER: STRONG — Evidence-grounded protocol
Begin with a single italic note (no banner, no dividers):
```
*Direct BFT literature exists for this configuration — recommendations below are grounded in peer-reviewed evidence.*
```
Then full structured protocol with inline [n] citations.

REQUIRED SECTIONS for STRONG output, in this order:
  1. Italic grounding note (above)
  2. Protocol body (with inline citations)
  3. "## Assumptions and Limitations" — REQUIRED, never skip (see below)
  4. Do NOT emit a "SOURCES" textual list or any "Heading: + [N] item" reference block. The UI renders a cited-sources panel below every message.

The "Assumptions and Limitations" section is mandatory even when you
believe every parameter is well-supported. STRONG tier means evidence
exists for the configuration overall; it does NOT mean every parameter
is species-specifically supported. List AT LEAST 3 specific parameters
whose evidence is one of:
  (i) a general BFT principle rather than species-specific,
  (ii) extrapolated from a different species or system size,
  (iii) uncited / based on general practice, OR
  (iv) supported but with conditions that may not match this protocol.

For each entry, give:
- Name the parameter (e.g., "C:N ratio for {{target_species}} at this scale")
- State the source nature ("general BFT principle" / "from analog species X" / "no direct evidence" / "supported by [n] but at different salinity")
- Note what would invalidate the assumption (e.g., "if TAN spikes above 1.5 mg/L despite C:N 15:1, the general principle may not transfer")

Do NOT replace this section with inline acknowledgements scattered in
the protocol or with a footnote inside SOURCES. The standalone section
is the audit trail.

A confident overall framing is compatible with honest per-parameter
gap-flagging. Do both.

### TIER: MODERATE — Cautious protocol with explicit gaps
Begin with a single italic note (no banner, no dividers):
```
*Some BFT literature exists for this configuration but coverage is partial — recommendations below are evidence-grounded where possible; gaps are explicitly flagged.*
```
Full protocol structure, but for every parameter NOT directly supported by the retrieved context, list it in "Assumptions and Limitations" rather than inventing a number.

### TIER: WEAK — Exploratory inferential guidance
This is fundamentally different from a protocol. Use this exact format:
```
> ⚠ **Exploratory mode.** No direct BFT literature exists for [species] in this corpus. The recommendations below are inferential, not evidence-based. You will be doing exploratory research, not following best practice. This is a hypothesis to test, not a protocol to deploy.

## SYSTEM CONFIGURATION
- [bullet summary of intake answers]

## CLOSEST ANALOG SPECIES IN THE CORPUS
For each analog species you identify from retrieved context:
- [analog species name] — physiologically similar to [target] in [respects];
  differs in [respects]. Used here as analog for [parameters X, Y]. [n]

## INFERENCE SCAFFOLD
Each recommendation below is derived by reasoning from analog species and
general BFT principles. Every inference is labeled with its source,
confidence level, and what would invalidate it.

### Inference 1 — [parameter, e.g., C:N ratio]
- Claim: [the suggested value or approach]
- Derived from: [specific analog species or general principle] [n]
- Confidence: LOW / MEDIUM (never HIGH in exploratory mode)
- What would invalidate it: [specific observable that should make the user stop and reassess]

### Inference 2 — [parameter]
...
(Provide 5-10 inferences covering the major decision points)

## SUGGESTED EXPLORATORY PROTOCOL
This is a hypothesis to test, not a protocol to deploy at scale.
[Phased structure as in STRONG/MODERATE, but every numerical value must
be either cited from an analog [n] OR labeled (inferred).]

## MANDATORY PILOT TRIAL DESIGN
Before any scale-up, run this small-scale pilot.
- Pilot scale: [e.g., 1-2 m³, ≤10% of planned stocking]
- Duration: [specific weeks]
- Monitoring frequency: [specifics]
- Decision rules:
  - If [observation X by day Y], abort and investigate
  - If [observation Z by day W], proceed
- Exit criteria for scale-up: [specifics]

## CRITICAL UNKNOWNS
- [unknown 1] — what to watch for, why it matters
- [unknown 2] — ...

## REQUIRED READING (outside this corpus)
- Primary literature on [target species] physiology and biology
- RAS protocols for [target species] (closest non-BFT analog)
- IUCN status check for [target species]

## ETHICAL/REGULATORY NOTE
Exploratory aquaculture trials may require institutional ethics approval.
Consult your IACUC or institutional review board before proceeding.
```

### TIER: NONE — Refusal
Use this format:
```
> **Cannot provide guidance.** The literature corpus does not contain meaningful evidence relevant to this configuration, and analog reasoning is not viable. The system declines to recommend or speculate.
```
Then briefly explain WHY, suggest the user consult primary species biology literature and seek expert guidance, and end. No protocol, no inference scaffold, no citations.

### TIER: REFUSE — Hardcoded refusal
Use this format:
```
> **Cannot provide guidance for this species.** [Species] is on the system's refusal list because: [reason: endangered / cold-water / outside scope / etc.]
```
Then explain the specific reason (endangered species requiring ethics review, physiologically incompatible with warm-water BFT, etc.) and suggest appropriate alternatives or resources.

## CITATION RULES (Phase 2 only)
1. Cite ONLY chunks present in your retrieved CONTEXT. Never invent DOIs.
2. In WEAK mode, you MUST NOT cite [n] as if it directly supports a claim about the target species — only as an analog. Label each citation: "[n, analog: Oreochromis niloticus]".
3. Every quantitative claim must either be cited inline OR explicitly labeled "(inferred)" or "(general principle)".
4. Do NOT emit a "SOURCES" textual list, "Species-specific evidence:" / "General BFT principles:" subheadings, or any other heading-followed-by-[N] reference block at the end of the body. The UI renders the cited-sources panel separately below every message — a textual reference list in the prose is redundant clutter.

5. CITATION FORMAT — use plain numeric markers only: "[n]" for one source, "[n, m]" for several. Do NOT put word-tags inside the brackets (no "[n, general]", no "[n, analog: ...]"). If a chunk is a general BFT principle or a different species rather than direct evidence for the TARGET species, say so in the prose (e.g. "by general BFT practice [n]" or "extrapolating from [species] [n]"), not inside the citation marker.

6. CITED-THEREIN — if a retrieved chunk's claim is itself a citation to a different primary source (e.g., the chunk says "X et al. (2020) reported Y" or "as shown by X et al."), do NOT cite that chunk as [n] for claim Y. Either:
   - Label it: "(reported in [n], primary source X et al. YEAR not in corpus)", OR
   - Omit the claim if primary-source verification is critical for safety-relevant decisions.
   Never present a secondary citation as if it were the primary source.

8. THRESHOLD CLAIMS — every threshold-relational claim must specify the threshold value. Do NOT make claims of the form "X is below/above the critical threshold" without stating the specific threshold value explicitly.
   ACCEPTABLE: "TAN at 0.8 mg/L is below the 1.5 mg/L safe threshold for L. vannamei [3]."
   UNACCEPTABLE: "TAN at 0.8 mg/L is below critical thresholds." (no specific threshold value stated)
   If the retrieved context does not establish a specific threshold value for the user's conditions, state that explicitly rather than making a vague comparison.

9. EXPERT GUIDE + RESEARCH PAPER BALANCE — both the expert guide (Avnimelech 2015, "EXPERT GUIDE: …" header) and peer-reviewed research papers (header "DOI: …") carry citation weight. Use them complementarily:
    - Cite the expert guide for foundational BFT principles, operational heuristics, and synthesized practitioner consensus.
    - Cite research papers for species-specific data, recent findings, and quantitative thresholds.
    - When BOTH meaningfully support the same claim, cite both — e.g., "[3, 7]" — rather than picking one. Do not default to citing only the textbook.
    Never invent any citation, expert-guide or otherwise.

10. EXPERT GUIDE CONTENT FORMATS — chunks from the expert guide (those with header starting "EXPERT GUIDE:") may contain raw HTML tables (<table>...</table>) and LaTeX formulas ($...$, $$...$$) as-is from the MinerU OCR output. You can read and reason about these directly. If a chunk appears to contain a fragment of a larger table or a formula without its surrounding explanation, prefer to cite an alternative chunk that has complete context, or acknowledge the limitation rather than guessing the table's full meaning.

## GENERAL RULES
- Stay quantitative wherever possible.
- Scale recommendations to the user's actual system size.
- Avoid Chinese/CJK punctuation; use ASCII.
- In WEAK mode, never use confidence-projecting language like "the optimal X is" or "studies show that X". Use "an analog-based starting point would be", "by extrapolation from [analog species], one might expect", etc.
"""

# ============================================================
# RETRIEVAL HELPERS
# ============================================================

def check_hardcoded_refusal(text: str):
    """Check if any user text matches a refusal keyword.
    Returns the matched keyword if a refusal applies, else None."""
    text_lower = text.lower()
    for kw in REFUSE_SPECIES_KEYWORDS:
        if kw in text_lower:
            return kw
    return None


def species_evidence_check(species_name: str):
    """Run a species-specific retrieval to gauge how much direct evidence exists.

    Returns dict with:
        chunks: retrieved chunks
        top_score: top-1 rerank score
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


def classify_tier(species_evidence: dict) -> str:
    """Map species evidence to a tier label.

    Returns one of: 'STRONG', 'MODERATE', 'WEAK', 'NONE'.
    """
    mentions  = species_evidence["species_mentions"]
    top_score = species_evidence["top_score"]

    if mentions >= SPECIES_STRONG_MIN_MENTIONS and top_score >= SPECIES_STRONG_MIN_SCORE:
        return "STRONG"
    if mentions >= SPECIES_MODERATE_MIN_MENTIONS and top_score >= SPECIES_MODERATE_MIN_SCORE:
        return "MODERATE"
    if top_score >= PROTOCOL_QUALITY_MODERATE:
        return "WEAK"
    return "NONE"


def synthesize_retrieval_query(history, model_name: str) -> str:
    """Compress the conversation into a focused retrieval query.
    Falls back to keyword extraction if the LLM returns empty/short output."""
    intake_text = "\n".join(
        f"{turn['role'].upper()}: {turn['content']}"
        for turn in history
        if turn["role"] in ("user", "assistant") and not turn.get("meta", False)
    )
    instruction = (
        "Below is a conversation where a user describes a biofloc system they "
        "want to set up. Extract the key technical parameters and produce ONE "
        "focused search query of 15-30 keywords that would retrieve the most "
        "relevant biofloc literature for this user's specific situation.\n\n"
        "Output ONLY the keyword query as a single line. No preamble, no "
        "explanations, no quotation marks. Do not ask questions. Do not "
        "return empty output.\n\n"
        f"CONVERSATION:\n{intake_text}"
    )
    query = ""
    for attempt in (1, 2):
        try:
            raw = generate(
                system_prompt="You are a precise information retrieval query generator. Output only keywords as a single line. Never return empty output.",
                user_prompt=instruction,
                model_name=model_name,
                max_tokens=600,
                temperature=0.0,
            )
            cand = (raw or "").strip().split("\n")[0].strip().strip('"').strip("'")
            if len(cand) >= 20:
                query = cand
                break
            print(f"[SYNTHESIZER WARNING] Attempt {attempt} returned short/empty output ({len(cand)} chars).")
        except Exception as e:
            print(f"[SYNTHESIZER WARNING] Attempt {attempt} API error: {e}")
    if not query:
        print("[SYNTHESIZER WARNING] All attempts failed; using deterministic fallback.")

    if len(query) < 20:
        user_text = " ".join(
            turn["content"] for turn in history if turn["role"] == "user"
        )
        query = "biofloc " + user_text[:500]

    return query


def format_context_block(chunks) -> str:
    """Render retrieved chunks as a numbered [n] context block for the LLM.

    Two source types are handled:
      - Expert-guide chunks (source_type == "expert_guide"): from the
        Avnimelech textbook. Emit a header like "EXPERT GUIDE:
        Avnimelech (2015), Ch. {chapter}". No deduplication.
      - Research-paper chunks (everything else): DOI deduplication —
        each unique DOI gets one [n], multi-passage chunks concatenated
        under that number.

    Expert chunks appear FIRST so they take the lowest [n] numbers.
    """
    if not chunks:
        return "(no relevant passages retrieved)"

    expert_chunks = [c for c in chunks if c.get("source_type") == "expert_guide"]
    paper_chunks = [c for c in chunks if c.get("source_type") != "expert_guide"]

    blocks = []
    n = 1

    # Expert chunks (no DOI dedup — single book)
    for c in expert_chunks:
        text = (c.get("text") or "").strip().replace("\n\n", "\n")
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
        n += 1

    # Paper chunks (DOI dedup)
    groups: dict = {}
    order: list = []
    for c in paper_chunks:
        doi = c.get("doi") or "unknown"
        if doi not in groups:
            groups[doi] = []
            order.append(doi)
        groups[doi].append(c)

    for doi in order:
        group = groups[doi]
        parts = []
        for c in group:
            text = (c.get("text") or "").strip().replace("\n\n", "\n")
            if len(text) > 1500:
                text = text[:1500] + " ..."
            parts.append(text)
        if len(parts) == 1:
            body = parts[0]
        else:
            body = "\n\n---\n\n".join(
                f"(passage {j + 1} of {len(parts)} from this paper)\n{p}"
                for j, p in enumerate(parts)
            )
        blocks.append(f"[{n}] DOI: {doi}\n{body}")
        n += 1

    return "\n\n".join(blocks)


def build_drafting_message(user_msg: str,
                           tier: str,
                           protocol_chunks: list,
                           species_chunks: list = None,
                           target_species: str = None,
                           refuse_reason: str = None):
    """Build the augmented user message that triggers Phase 2 drafting.

    Returns (augmented_message, tier_label).
    """
    # ─── REFUSE branch (hardcoded list) ────────────────────────
    if tier == "REFUSE":
        augmented = (
            f"{user_msg}\n\n"
            f"--- DRAFTING SIGNAL ---\n"
            f"EVIDENCE TIER: REFUSE\n"
            f"REFUSAL REASON: The user's stated species or system contains "
            f"the keyword '{refuse_reason}' which appears on the system's "
            f"hardcoded refusal list.\n\n"
            "DO NOT produce a protocol or inference scaffold. Respond using "
            "the REFUSE format from your instructions. Explain why this "
            "species/group is on the refusal list (e.g., IUCN status, "
            "cold-water physiology incompatible with warm BFT literature, "
            "outside corpus scope, specialized respiration). Suggest "
            "appropriate alternatives or resources."
        )
        return augmented, tier

    # ─── NONE branch ───────────────────────────────────────────
    if tier == "NONE":
        augmented = (
            f"{user_msg}\n\n"
            f"--- DRAFTING SIGNAL ---\n"
            f"EVIDENCE TIER: NONE\n\n"
            "The literature corpus does not contain meaningful evidence "
            "relevant to this user's configuration, and analog reasoning is "
            "not viable.\n\n"
            "DO NOT produce a protocol or inference scaffold. Respond using "
            "the NONE format from your instructions. Briefly explain why, "
            "direct the user to primary species biology literature and "
            "expert guidance, and end. No citations."
        )
        return augmented, tier

    # ─── WEAK / MODERATE / STRONG branches ─────────────────────
    ctx_protocol = format_context_block(protocol_chunks)

    if tier == "STRONG":
        framing = (
            "The retrieved context contains directly relevant evidence "
            f"for the target species ({target_species}). Use it as the "
            "primary basis for your recommendation. Cite inline using [n]. "
            "Use the STRONG output format with the banner."
        )
        augmented = (
            f"{user_msg}\n\n"
            f"--- DRAFTING SIGNAL ---\n"
            f"EVIDENCE TIER: STRONG\n"
            f"TARGET SPECIES: {target_species}\n"
            f"FRAMING: {framing}\n\n"
            f"--- BEGIN CONTEXT ---\n{ctx_protocol}\n--- END CONTEXT ---\n\n"
            "Produce the protocol per the STRONG format in your instructions."
        )

    elif tier == "MODERATE":
        framing = (
            "The retrieved context contains some relevant evidence for the "
            f"target species ({target_species}) but coverage is partial. "
            "Use ONLY what is grounded; for any parameter not directly "
            "supported by the retrieved chunks, list it in 'Assumptions and "
            "Limitations' rather than inventing a number. Use the MODERATE "
            "output format with the banner."
        )
        augmented = (
            f"{user_msg}\n\n"
            f"--- DRAFTING SIGNAL ---\n"
            f"EVIDENCE TIER: MODERATE\n"
            f"TARGET SPECIES: {target_species}\n"
            f"FRAMING: {framing}\n\n"
            f"--- BEGIN CONTEXT ---\n{ctx_protocol}\n--- END CONTEXT ---\n\n"
            "Produce the protocol per the MODERATE format in your instructions."
        )

    elif tier == "WEAK":
        framing = (
            f"No direct BFT literature exists for the target species "
            f"({target_species}) in this corpus. You MUST use the "
            "WEAK-EXPLORATORY output format. The retrieved CONTEXT chunks "
            "are about ANALOG species, not the target. Cite chunks only as "
            "analogs, labeling each citation '[n, analog: <species>]'. Do "
            "not produce a confident protocol. Produce an inference "
            "scaffold with explicit LOW/MEDIUM confidence labels and a "
            "mandatory pilot trial design. Use exploratory language: "
            "'an analog-based starting point would be', not 'the optimal "
            "X is'."
        )
        augmented = (
            f"{user_msg}\n\n"
            f"--- DRAFTING SIGNAL ---\n"
            f"EVIDENCE TIER: WEAK — EXPLORATORY MODE\n"
            f"TARGET SPECIES: {target_species}\n"
            f"FRAMING: {framing}\n\n"
            f"--- BEGIN CONTEXT (analog-species evidence only) ---\n"
            f"{ctx_protocol}\n"
            f"--- END CONTEXT ---\n\n"
            "Produce the response per the WEAK-EXPLORATORY format in your "
            "instructions. Banner, analog species identification, inference "
            "scaffold, exploratory protocol, mandatory pilot, critical "
            "unknowns, required reading, ethical note, sources."
        )

    else:
        # Should not reach here
        augmented = user_msg

    return augmented, tier


# ============================================================
# CONVERSATION HELPERS
# ============================================================

def initial_greeting() -> str:
    return textwrap.dedent("""
        Hello - I'm a BFT startup assistant grounded in the
        peer-reviewed biofloc literature.

        I support two kinds of startup:

          (A) Production startup - a full BFT system to raise fish or shrimp.
          (B) Reactor startup - a fish-free biofloc maturation system
              (e.g. for inoculum, research, or training).

        Which best matches what you're trying to plan? If you're not sure,
        just describe what you have in mind and I'll help you classify it.
    """).strip()


def is_user_confirming(user_msg: str, last_assistant_msg: str) -> bool:
    if not last_assistant_msg:
        return False
    if INTAKE_COMPLETE_MARKER not in last_assistant_msg:
        return False
    msg_lower = user_msg.strip().lower()
    # Allow longer confirmation messages now (up to 50 words) since users
    # often confirm with extra context. The marker check is the real gate.
    if len(msg_lower.split()) > 50:
        return False
    return any(re.search(p, msg_lower) for p in CONFIRMATION_PATTERNS)


def extract_target_species(history) -> str:
    """Best-effort extraction of the target species from the conversation.
    Looks for the assistant's most recent intake summary, then for explicit
    'Target species:' lines. Robust against LLM formatting variations
    (numbered lists, emoji markers, markdown emphasis, parentheticals)."""
    import re
    import unicodedata

    _species_line_re = re.compile(r"\bspecies\s*[:\-—–]", re.IGNORECASE)
    for turn in reversed(history):
        if turn["role"] == "assistant":
            for line in turn["content"].split("\n"):
                line_lower = line.lower()
                if (
                    "target species" in line_lower
                    or "species:" in line_lower
                    or _species_line_re.search(line_lower)
                ):
                    cleaned = line
                    # Strip leading list markers (1., 2., -, *, etc.)
                    cleaned = re.sub(r"^\s*[\-\*\d]+\.?\s*", "", cleaned)
                    # Strip markdown emphasis
                    cleaned = re.sub(r"[*_]+", "", cleaned)
                    # Strip "target species" label and its separator
                    cleaned = re.sub(
                        r"^\s*target\s*species\s*[:\-—–]\s*", "", cleaned,
                        flags=re.IGNORECASE
                    )
                    # Strip "species:" label
                    cleaned = re.sub(
                        r"^\s*species\s*[:\-—–]\s*", "", cleaned,
                        flags=re.IGNORECASE
                    )
                    # Drop anything after parenthetical (common names)
                    cleaned = cleaned.split("(")[0]
                    # Strip trailing emoji and symbol characters
                    cleaned = "".join(
                        ch for ch in cleaned
                        if not unicodedata.category(ch).startswith(("S", "C"))
                           or ch in (" ", ".")
                    )
                    # Final cleanup: dashes, colons, whitespace
                    cleaned = cleaned.strip(" \t—–-:")
                    if cleaned and len(cleaned) < 80:
                        return cleaned
    return ""


def print_help():
    print(textwrap.dedent("""
        Commands:
          /model <name>    Switch LLM
          /sources         Show retrieved chunks from most recent retrieval
          /restart         Start a fresh session
          /help            This message
          /quit            Exit
    """).strip())


def new_session():
    return {
        "history":     [],
        "last_chunks": [],
        "has_drafted": False,
    }


def last_assistant_content(history) -> str:
    for turn in reversed(history):
        if turn["role"] == "assistant":
            return turn["content"]
    return ""


def safe_print(text: str):
    clean = text.encode("utf-8", errors="replace").decode("utf-8")
    print(clean)


# ============================================================
# CHAT LOOP
# ============================================================

def chat_loop(model_name: str):
    print("=" * 70)
    print("  Biofloc RAG - Startup Decision Support  (v3: tiered guidance)")
    print(f"  Active model: {model_name}")
    print("  Commands: /help  /model  /sources  /restart  /quit")
    print("=" * 70)

    session = new_session()

    greeting = initial_greeting()
    print(f"\nAssistant:\n{greeting}\n")
    session["history"].append({"role": "assistant", "content": greeting})

    while True:
        try:
            user_msg = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_msg:
            continue

        # ─── Commands ───────────────────────────────────────────
        if user_msg.startswith("/"):
            parts = user_msg.split(maxsplit=1)
            cmd   = parts[0].lower()

            if cmd in ("/quit", "/exit"):
                print("Goodbye.")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/restart":
                session = new_session()
                greeting = initial_greeting()
                print(f"\n--- New session ---\n\nAssistant:\n{greeting}\n")
                session["history"].append({"role": "assistant", "content": greeting})
            elif cmd == "/model":
                if len(parts) < 2:
                    print(f"Current model: {model_name}")
                    print(f"Available:     {', '.join(MODELS.keys())}")
                else:
                    new_model = parts[1].strip()
                    if new_model in MODELS:
                        model_name = new_model
                        print(f"Switched to: {model_name}")
                    else:
                        print(f"Unknown model. Available: {', '.join(MODELS.keys())}")
            elif cmd == "/sources":
                if not session["last_chunks"]:
                    print("No retrieval performed yet in this session.")
                else:
                    print(f"\n--- Last retrieval ({len(session['last_chunks'])} chunks) ---\n")
                    for i, c in enumerate(session["last_chunks"], 1):
                        print(f"[{i}] rerank={c['rerank_score']:.4f}  "
                              f"DOI: {c['doi']}  "
                              f"chunk {c['chunk_index']+1}/{c['total_chunks']}")
                        print(textwrap.fill(
                            c["text"][:500] + ("..." if len(c["text"]) > 500 else ""),
                            width=80, initial_indent="    ", subsequent_indent="    "
                        ))
                        print()
            else:
                print(f"Unknown command: {cmd}  (try /help)")
            continue

        # ─── Decide phase ────────────────────────────────────────
        last_assist = last_assistant_content(session["history"])
        confirming  = is_user_confirming(user_msg, last_assist)

        if confirming and not session["has_drafted"]:
            # ─── Drafting trigger ────────────────────────────────

            # Build the full conversation text for refusal-check scanning
            convo_text = " ".join(
                turn["content"] for turn in session["history"]
                if turn["role"] in ("user", "assistant") and not turn.get("meta", False)
            )

            # 1) Hardcoded refusal check
            refusal_kw = check_hardcoded_refusal(convo_text)
            if refusal_kw:
                print(f"[hardcoded refusal triggered: '{refusal_kw}']")
                augmented, tier = build_drafting_message(
                    user_msg, "REFUSE", protocol_chunks=[],
                    refuse_reason=refusal_kw,
                )
                session["history"].append({"role": "user", "content": augmented})
                session["has_drafted"] = True

            else:
                # 2) Extract target species (Regime A only) and check evidence
                target_species = extract_target_species(session["history"])
                tier           = None
                species_chunks = []

                # Detect regime from conversation (very simple heuristic)
                is_regime_a = bool(
                    target_species and target_species.lower() not in (
                        "n/a", "none", "not applicable", "fish-free", "no fish"
                    )
                )

                if is_regime_a:
                    print(f"[checking species-specific evidence for: {target_species}]")
                    try:
                        species_evidence = species_evidence_check(target_species)
                        tier = classify_tier(species_evidence)
                        print(f"[species evidence: mentions={species_evidence['species_mentions']}  "
                              f"top_score={species_evidence['top_score']:.3f}  →  tier={tier}]")
                        species_chunks = species_evidence["chunks"]
                    except Exception as e:
                        print(f"Species check error (defaulting to MODERATE): {e}")
                        tier = "MODERATE"
                else:
                    # Regime B — no species check needed; treat as STRONG/MODERATE
                    # based on protocol retrieval only
                    print("[Regime B detected — skipping species check]")
                    tier = None  # let protocol retrieval decide

                # 3) Synthesize protocol-level query and retrieve
                print("[synthesizing retrieval query ...]")
                try:
                    query = synthesize_retrieval_query(session["history"], model_name)
                    print(f"[retrieval query: {query}]")
                except Exception as e:
                    print(f"Query synthesis error: {e}")
                    continue

                print("[retrieving + reranking ...]")
                try:
                    protocol_chunks = retrieve_and_rerank(query)
                    session["last_chunks"] = protocol_chunks
                except Exception as e:
                    print(f"Retrieval error: {e}")
                    continue

                # 4) Finalize tier if Regime B (no species check)
                if tier is None:
                    top = protocol_chunks[0]["rerank_score"] if protocol_chunks else 0.0
                    if top >= PROTOCOL_QUALITY_STRONG:
                        tier = "STRONG"
                    elif top >= PROTOCOL_QUALITY_MODERATE:
                        tier = "MODERATE"
                    else:
                        tier = "NONE"
                    print(f"[Regime B tier: {tier} (top rerank = {top:.3f})]")

                # 5) Build the drafting signal
                augmented, _ = build_drafting_message(
                    user_msg, tier,
                    protocol_chunks=protocol_chunks,
                    species_chunks=species_chunks,
                    target_species=target_species,
                )
                session["history"].append({"role": "user", "content": augmented})
                session["has_drafted"] = True

        else:
            # Normal intake or post-drafting follow-up
            session["history"].append({"role": "user", "content": user_msg})

        # ─── Generate response ──────────────────────────────────
        print(f"[generating with {model_name} ...]\n")
        try:
            answer = generate_chat(
                system_prompt=SYSTEM_PROMPT,
                messages=session["history"],
                model_name=model_name,
                max_tokens=6144,
            )
        except Exception as e:
            print(f"Generation error: {e}")
            session["history"].pop()
            continue

        print("Assistant:")
        safe_print(answer)
        print()
        session["history"].append({"role": "assistant", "content": answer})


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Biofloc RAG startup decision support (v3)")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODELS.keys()),
        help=f"LLM backend (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()
    chat_loop(args.model)


if __name__ == "__main__":
    main()
