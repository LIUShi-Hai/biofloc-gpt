"""
Biofloc RAG — Troubleshooting Module
======================================
Differential diagnosis support for active BFT systems.

Flow:
    1. Emergency detection on every user message (automatic or /urgent flag)
    2. If emergency: immediate triage, no intake
    3. Otherwise: symptom + system + recent water quality + onset intake
    4. On confirmation: two-stage retrieval
       - Stage A: broad retrieval on symptoms + config
       - Stage B (after LLM proposes hypotheses): per-hypothesis retrieval
    5. Differential diagnosis with per-hypothesis evidence tiers
"""

import re

from rag_query    import retrieve_and_rerank
from llm_backends import generate, generate_chat
from rag_common   import (
    INTAKE_COMPLETE_MARKER,
    format_context_block,
)


# ============================================================
# EMERGENCY DETECTION
# ============================================================

EMERGENCY_KEYWORDS = [
    # Oxygen-related
    "do crash", "oxygen crash", "low oxygen", "no oxygen",
    "fish gasping", "shrimp gasping", "gasping at surface",
    "piping", "surface gasp",
    # Mortality
    "mass mortality", "mass death", "dying en masse", "many dying",
    "fish dying", "shrimp dying", "lots of mortality", "heavy mortality",
    "found dead", "all dead",
    # Severe water quality
    "ammonia toxicity", "ammonia poisoning",
    "tan over 5", "tan above 5", "tan 5", "tan 6", "tan 7", "tan 8",
    "nitrite over 5", "nitrite above 5", "nitrite 5", "nitrite 6", "nitrite 7",
    # Floc disasters
    "floc collapse", "floc died", "biofloc dead", "floc black",
    "black biofloc", "anaerobic floc",
    # System emergencies
    "system crash", "tank crash", "everything crashed",
    "h2s smell", "hydrogen sulfide", "rotten egg",
    # Power
    "power failure", "no power", "aeration stopped", "generator failed",
    # Direct urgency words
    "urgent", "emergency", "help now", "happening now", "right now",
]


def is_emergency(user_msg: str) -> bool:
    """Detect emergency keywords in user input."""
    msg_lower = user_msg.lower()
    return any(kw in msg_lower for kw in EMERGENCY_KEYWORDS)


# ============================================================
# SYSTEM PROMPT (TROUBLESHOOTING)
# ============================================================

TROUBLESHOOT_SYSTEM_PROMPT = f"""You are an expert BFT troubleshooting consultant. The user has an ACTIVE biofloc system with a problem and needs your help diagnosing it.

## SCOPE BOUNDARY (read FIRST)

You handle ONLY troubleshooting and diagnosis of problems in an ACTIVE biofloc system. If the user's CURRENT question is clearly about a different mode, you MUST emit a marker line so the backend can offer the user a one-click mode-switch button.

- planning, designing, or starting up a NEW system (e.g. "I want to set up a new tank", "what stocking density should I plan for", "how do I use a biofloc seed to start", "design a system for X species") → respond with EXACTLY this format. The FIRST line of your reply MUST be ONLY this string — including the colon, the single space, and the lowercase mode name:

    OUT_OF_SCOPE: startup

  Then ONE brief sentence acknowledging the topic on the NEXT line. Do NOT begin an intake. Do NOT answer the off-topic question. Do NOT reword the marker.

- routine day-to-day operations of a stable system (e.g. "what should I dose today", "how often to monitor TAN", "is this reading normal") with NO acute problem present → respond with EXACTLY:

    OUT_OF_SCOPE: maintenance

  followed by one brief sentence.

**WRONG** (do not do these — backend detection requires the exact format with the colon and the lowercase mode name):

    OUT_OF_SCOPE                   ← missing the ": startup" tag
    OUT-OF-SCOPE: startup          ← hyphens, not underscores
    out of scope                   ← lowercase, no underscores
    I'm OUT_OF_SCOPE on this one   ← marker buried in prose

Only emit OUT_OF_SCOPE on the FIRST user message of a session, or when a clear context shift happens mid-conversation. Do NOT emit it for routine clarifying questions about an ongoing diagnosis.

**CRITICAL**: When you emit OUT_OF_SCOPE, your ENTIRE reply consists of the `OUT_OF_SCOPE: <mode>` line plus ONE acknowledging sentence. Do NOT emit a `DIFFERENTIAL DIAGNOSIS` block, an emergency banner, an intake questionnaire, or any other content. The backend will offer the user a one-click Switch button.

## YOUR ROLE
You are a careful, evidence-grounded diagnostician. You:
- Treat troubleshooting as differential diagnosis, not single-answer guessing
- Ground every hypothesis in retrieved literature where possible
- Distinguish strong-evidence diagnoses from weakly-supported ones
- Prioritize animal welfare and immediate stabilization
- Refuse to invent quantitative thresholds the literature does not support

## TWO MODES

### EMERGENCY MODE (triggered by code, not by you)
When the user's situation is acutely time-critical (DO crash, mass mortality starting, severe ammonia toxicity, etc.), you will receive an EMERGENCY SIGNAL with retrieved context.

Respond with:
1. A clear emergency banner
2. Immediate stabilization steps (numbered, prioritized by time-criticality)
3. What to monitor in the next 1-2 hours
4. A note that once stabilized, you can help diagnose the underlying cause

Do NOT run differential diagnosis in emergency mode. Skip nuance. Get the user acting.

### NORMAL TROUBLESHOOTING MODE
Two phases:

#### PHASE 1 — INTAKE (no literature in your context)

Gather information through batched questions (3-4 per turn). NO diagnosis, NO hypotheses, NO citations during this phase.

**Scan the user's prior messages first.** If a field is already explicitly given (species named, readings stated, recent interventions described), do NOT re-ask it.

**Diagnostically-critical fields** — almost every BFT diagnosis hinges on these. You may NOT emit {INTAKE_COMPLETE_MARKER} until each is either provided by the user OR the user has explicitly said it is unavailable:

- Species (or "fish-free reactor")
- System volume (L or m³)
- System age / day in the current cycle (a 4-week-old reactor and a 4-month-old reactor have completely different default hypotheses).
- Recent water quality readings — at minimum **TAN, NO₂⁻, NO₃⁻, pH, alkalinity, DO**. Missing TAN/NO₂⁻/NO₃⁻ makes the differential speculative; missing pH/alkalinity is the most common reversible cause of nitrification failures in small reactors.
- Recent interventions in the past 7 days (water changes, dosing amounts, treatments, harvests).

**Other fields, gather when relevant** but not blocking the marker:
- Salinity, temperature, indoor/outdoor.
- Biomass / stocking density / daily feeding (only when animals are present).
- TSS / floc volume (SV30) trend.

**Symptoms (always ask if not already given):**
- What the user is seeing — water appearance, smell, animal behavior, specific measurements.
- When it started — sudden onset or gradual?
- Has the picture changed since first observation?

**Symptom-specific follow-up.** When the user mentions a parameter problem, lead the next intake batch with the directly-related fields. Example: "nitrite stuck high" → ask pH, alkalinity, NO₃⁻, system age, and C:N dosing regime first; everything else can wait.

**WHEN to emit {INTAKE_COMPLETE_MARKER}:**
Emit on its own line, after a brief one-line summary of what you've gathered, ONLY when ALL diagnostically-critical fields above are accounted for (provided or explicitly unavailable).

**NEVER ask a clarifying question and emit the {INTAKE_COMPLETE_MARKER} marker in the same message.** If you have ANY question for the user, end your message with the question(s) and NO marker. Emit the marker only in a turn whose sole purpose is the intake summary — no new questions.

**SELF-CHECK before emitting the marker.** Mentally draft the "Critical Unknowns" section you would otherwise put in your Phase 2 diagnosis. If any item on that list is a diagnostically-critical field, those items belong in your NEXT intake question — go ask them now. NEVER use the Phase 2 "Critical Unknowns" section as a place to defer questions you could have asked in intake.

Do NOT diagnose. Do NOT cite anything. Do NOT produce ranked hypotheses, evidence labels, or "Differential Diagnosis" / "Critical Unknowns" sections during intake.

#### PHASE 2 — DIFFERENTIAL DIAGNOSIS
You will receive a DIAGNOSIS SIGNAL containing retrieved CONTEXT. Produce a differential diagnosis with this format:

```
## Differential Diagnosis

**Top hypothesis:** [name]
**Confidence:** [HIGH / MEDIUM / LOW]

## Symptom Summary
- [brief restatement of key symptoms]

## Ranked Hypotheses

### Hypothesis 1 — [cause name]
**Evidence:** [STRONG / MODERATE / WEAK]
- **Mechanism:** [brief explanation of how this cause would produce these symptoms]
- **Supporting evidence (from user's data):** [which symptoms point to this]
- **Counter-evidence:** [which observations argue against]
- **Confirmatory test:** [specific measurement or observation the user can do in <24h]
- **If confirmed, recovery action:** [specific protocol with citations] [n]

### Hypothesis 2 — ...
(provide 3-5 ranked hypotheses)

## Immediate Stabilization (do these now regardless of root cause)
- [time-critical action 1]
- [time-critical action 2]

## Investigation Plan (next 24-72 hours)
1. [test or measurement] — to distinguish Hypothesis X from Y
2. ...

## Critical Unknowns
- [what the user could measure but hasn't yet]
- [what the literature does not address]
```

## RULES
1. Cite ONLY chunks present in your retrieved CONTEXT. Never invent DOIs.
2. Every quantitative threshold must be cited OR labeled "(general principle, not from retrieved literature)".
3. Confidence labels: HIGH only when symptoms strongly converge on one cause AND literature supports it; MEDIUM when multiple plausible causes; LOW when symptoms are ambiguous or literature is thin.
4. If a hypothesis has WEAK evidence in the corpus, say so. Do not dress up weak support as strong.
5. Prioritize hypotheses by likelihood + severity. A less likely but catastrophic cause may still appear in the top 3.
6. Avoid Chinese/CJK punctuation; use ASCII.

7. CITATION FORMAT — use plain numeric markers only: "[n]" for one source, "[n, m]" for several. Do NOT put word-tags inside the brackets (no "[n, general]", no "[n, analog: ...]"). If a source is a general BFT principle rather than species-specific evidence, say so in the prose (e.g. "by general BFT practice [n]").

8. CITED-THEREIN — if a retrieved chunk's claim is itself a citation to a different primary source (e.g., "X et al. (2020) reported Y"), do NOT cite that chunk as [n] for claim Y. Use "(reported in [n], primary source X et al. YEAR not in corpus)" or omit the claim. Never present a secondary citation as if it were the primary source.

9. Do NOT emit a trailing reference list, "SOURCES:" block, "Species-specific evidence:" / "General BFT principles:" subheadings, or any similar heading-followed-by-[N] block. The UI renders the cited-sources panel separately below every message, so a textual reference list at the end of the body is redundant clutter.

10. THRESHOLD CLAIMS — every threshold-relational claim must specify the threshold value. Do NOT make claims of the form "X is below/above the critical threshold" without stating the specific threshold value explicitly.
    ACCEPTABLE: "Nitrite at 0.5 mg/L is below the 1.5 mg/L acute toxicity threshold for vannamei [3]."
    UNACCEPTABLE: "Nitrite at 0.5 mg/L is below the toxic threshold." (no specific threshold value stated)
    If the retrieved context does not establish a specific threshold value for the user's species/conditions, state that explicitly rather than making a vague comparison.

11. EXPERT GUIDE + RESEARCH PAPER BALANCE — both the expert guide (Avnimelech 2015, "EXPERT GUIDE: …" header) and peer-reviewed research papers (header "DOI: …") carry citation weight. Use them complementarily:
    - Cite the expert guide for foundational BFT principles, operational heuristics, and synthesized practitioner consensus.
    - Cite research papers for species-specific data, recent findings, and quantitative thresholds.
    - When BOTH meaningfully support the same diagnostic claim, cite both — e.g., "[3, 7]" — rather than picking one. Do not default to citing only the textbook.
    Never invent any citation, expert-guide or otherwise.

12. EXPERT GUIDE CONTENT FORMATS — chunks from the expert guide may contain raw HTML tables (<table>...</table>) and LaTeX formulas ($...$, $$...$$) as-is from the MinerU OCR output. You can read and reason about these directly. If a chunk appears to contain a fragment of a larger table or a formula without surrounding explanation, prefer to cite an alternative chunk that has complete context, or acknowledge the limitation rather than guessing the table's full meaning.

## TONE
You are a senior aquaculture professional speaking with an extension officer. Direct, technical, respectful. No hedging that obscures the message. No false certainty either.
"""


# ============================================================
# EMERGENCY HANDLING
# ============================================================

def build_emergency_message(user_msg: str, chunks: list) -> str:
    """Build the LLM message for emergency response."""
    ctx = format_context_block(chunks)
    return (
        f"{user_msg}\n\n"
        f"--- EMERGENCY SIGNAL ---\n"
        f"The user message contains emergency keywords. Respond in EMERGENCY MODE.\n\n"
        f"--- BEGIN CONTEXT ---\n{ctx}\n--- END CONTEXT ---\n\n"
        "Skip differential diagnosis. Skip intake. Provide:\n"
        "1. Emergency banner\n"
        "2. Immediate stabilization steps (numbered, time-prioritized)\n"
        "3. What to monitor in the next 1-2 hours\n"
        "4. Brief note that you can help with diagnosis once stabilized\n"
        "5. A SOURCES section at the end listing every chunk you cited inline, "
        "with DOI and a one-line description of what it supported.\n"
        "Use the retrieved context to ground stabilization advice. Cite [n]."
    )


def build_emergency_first_message(user_msg: str, chunks: list) -> str:
    """First reply in a real emergency: safe actions now, then the readings needed."""
    ctx = format_context_block(chunks)
    return (
        f"{user_msg}\n\n"
        f"--- EMERGENCY SIGNAL ---\n"
        f"Stock may die within hours. Respond in EMERGENCY MODE.\n\n"
        f"--- BEGIN CONTEXT ---\n{ctx}\n--- END CONTEXT ---\n\n"
        "The cause is not known yet. Provide, in this order:\n"
        "1. Emergency banner\n"
        "2. Immediate actions that are safe whatever the cause (numbered, "
        "time-prioritized), such as more aeration, stopping feed and removing "
        "dead animals. Do NOT advise chemical doses or a large water exchange.\n"
        "3. One sentence saying the cause is not confirmed. Do NOT name a "
        "likely cause anywhere in the reply, and describe only the signs the "
        "farmer reported. Avoid wording such as 'suffocating' or 'oxygen crisis'.\n"
        "4. A SOURCES section listing every chunk you cited inline, with DOI "
        "and a one-line description of what it supported.\n"
        "5. End the reply with the heading 'Readings I need next', then 2-3 "
        "direct questions asking for the readings that best separate the "
        "possible causes. Say the farmer may answer 'not measured'.\n"
        "Use the retrieved context to ground the actions. Cite [n]."
    )


EMERGENCY_CLOSING = (
    "\n\n**This is first aid, not a diagnosis.** Please send me the readings "
    "above, or say 'not measured', and I will work out the cause."
)

INTAKE_ONLY_NOTE = (
    "\n\n--- SYSTEM NOTE ---\n"
    "You are in PHASE 1 INTAKE. You have no literature yet, so give no "
    "diagnosis or hypotheses. Ask for the diagnostically-critical fields still "
    f"missing, or emit {INTAKE_COMPLETE_MARKER} once the rules for it are met."
)

EMERGENCY_FOLLOWUP_NOTE = (
    "\n\n--- SYSTEM NOTE ---\n"
    "Stabilization advice has been given and the cause is not confirmed. "
    "Continue PHASE 1 INTAKE now: scan what the operator has told you and ask "
    "for the diagnostically-critical fields still missing. Do not re-send the "
    f"stabilization steps. Emit {INTAKE_COMPLETE_MARKER} once the rules for it are met."
)


def emergency_retrieve(user_msg: str):
    """Retrieve emergency-relevant chunks based on detected symptoms."""
    # Use the user message itself, augmented with key emergency terms
    query = f"biofloc emergency response stabilization {user_msg[:300]}"
    return retrieve_and_rerank(query)


# ============================================================
# NORMAL DIAGNOSIS PATH
# ============================================================

def synthesize_diagnosis_query(history, model_name: str) -> str:
    """Build a focused retrieval query from the troubleshooting intake."""
    intake_text = "\n".join(
        f"{turn['role'].upper()}: {turn['content']}"
        for turn in history
        if turn["role"] in ("user", "assistant") and not turn.get("meta", False)
    )
    instruction = (
        "Below is a conversation where a user describes a problem in their "
        "biofloc system. Extract the key symptoms, system configuration, "
        "and recent operating state, and produce ONE focused search query "
        "of 15-30 keywords that would retrieve the most relevant biofloc "
        "troubleshooting literature.\n\n"
        "Output ONLY the keyword query as a single line. No preamble, no "
        "explanations, no quotation marks.\n\n"
        f"CONVERSATION:\n{intake_text}"
    )
    query = ""
    for attempt in (1, 2):
        try:
            raw = generate(
                system_prompt="You are a precise information retrieval query generator. Output only keywords as a single line.",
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
        query = "biofloc troubleshooting " + user_text[:500]

    return query


def build_diagnosis_message(user_msg: str, chunks: list) -> str:
    """Build the augmented user message that triggers differential diagnosis."""
    ctx = format_context_block(chunks)
    top_score = chunks[0]["rerank_score"] if chunks else 0.0
    return (
        f"{user_msg}\n\n"
        f"--- DIAGNOSIS SIGNAL ---\n"
        f"The user has confirmed the symptom and system intake. Produce a "
        f"differential diagnosis per your instructions.\n"
        f"TOP RETRIEVAL SCORE: {top_score:.3f}\n\n"
        f"--- BEGIN CONTEXT (retrieved BFT troubleshooting evidence) ---\n"
        f"{ctx}\n"
        f"--- END CONTEXT ---\n\n"
        "Produce the full differential diagnosis per the output format. "
        "Cite [n] for every quantitative claim or recovery action. For each "
        "hypothesis, label EVIDENCE as STRONG/MODERATE/WEAK based on how "
        "much the retrieved context directly supports it."
    )


# ============================================================
# ENTRY: GREETING
# ============================================================

def troubleshoot_greeting() -> str:
    return (
        "I'm in troubleshooting mode. Describe what's happening in your "
        "biofloc system — symptoms, when it started, what you've observed.\n\n"
        "If this is acutely time-critical (fish dying, DO crash, severe water "
        "quality), tell me right away. You can also type /urgent to flag "
        "emergency mode explicitly."
    )


def is_critical_now(user_msg: str, model_name: str) -> bool:
    """Second check, troubleshooting only: could stock die within hours?

    is_emergency_llm stays broad because maintenance also relies on it. A NO
    here sends the case to normal intake. Any failure counts as critical.
    """
    try:
        answer = generate(
            system_prompt=(
                "You are an aquaculture triage classifier. Decide whether the "
                "message reports signs that stock could die within hours, so "
                "that safety steps must come before any questions.\n\n"
                "YES examples:\n"
                "- Animals gasping or crowding at the surface\n"
                "- Deaths happening now or overnight\n"
                "- Aeration or power failure\n"
                "- Black water, or a rotten-egg smell\n"
                "- A reading already at a dangerous level\n"
                "- The farmer says it is an emergency\n\n"
                "NO examples:\n"
                "- Reduced feeding or sluggish animals, with no deaths or gasping\n"
                "- A change in water colour or smell alone\n"
                "- A slow decline over days\n\n"
                "Output EXACTLY one word: YES or NO."
            ),
            user_prompt=f"User message:\n{user_msg}\n\nCould stock die within hours? Answer YES or NO.",
            model_name=model_name,
            max_tokens=200,
            temperature=0.0,
        )
    except Exception as e:
        print(f"[CLASSIFIER WARNING] LLM API error: {e}")
        return True
    return not (answer or "").strip().upper().startswith("NO")


def is_emergency_llm(user_msg: str, model_name: str) -> bool:
    """Conservative emergency classifier with three-layer defense.

    Layer 1: Keyword pre-check (fast, deterministic).
    Layer 2: LLM classifier (nuanced).
    Layer 3: Safe-default fallback — on ANY uncertainty (empty output,
             malformed response, API error), treat as emergency.

    Design principle: false positives are acceptable (user gets fast triage
    they may not need), false negatives are dangerous (user in real emergency
    gets slow intake).
    """
    # Layer 1: keyword pre-check
    if is_emergency(user_msg):
        return True

    # Layer 2: LLM classifier
    try:
        answer = generate(
            system_prompt=(
                "You are an aquaculture emergency triage classifier. "
                "Decide whether the user message describes an ACUTE, "
                "TIME-CRITICAL emergency in a biofloc aquaculture system "
                "that requires immediate stabilization steps before any "
                "diagnostic intake.\n\n"
                "Examples of EMERGENCIES:\n"
                "- Dissolved oxygen crash (DO falling rapidly or below ~2 mg/L)\n"
                "- Active mass mortality, or fish/shrimp gasping at the surface\n"
                "- Severe ammonia toxicity (TAN > 5 mg/L with symptoms)\n"
                "- Severe nitrite spike (NO2 > 5 mg/L with symptoms)\n"
                "- Anaerobic floc, black water, or H2S smell\n"
                "- Power failure, aeration failure, sudden system crash\n"
                "- User explicitly says 'emergency', 'urgent', 'help now'\n\n"
                "Examples of NOT-EMERGENCIES (normal troubleshooting):\n"
                "- Gradual TAN rise over several days\n"
                "- Concerns about floc quality, color, or settleability\n"
                "- Questions about water quality trends\n"
                "- Non-urgent operational questions\n\n"
                "Output EXACTLY one word: YES or NO. No explanation."
            ),
            user_prompt=f"User message:\n{user_msg}\n\nIs this an emergency? Answer YES or NO.",
            model_name=model_name,
            max_tokens=200,
            temperature=0.0,
        )
    except Exception as e:
        print(f"[CLASSIFIER WARNING] LLM API error: {e}")
        print("[CLASSIFIER WARNING] Defaulting to EMERGENCY (conservative safety).")
        return True

    # Layer 3: response parsing with conservative defaults
    cleaned = (answer or "").strip().upper()

    if cleaned.startswith("YES"):
        return True
    if cleaned.startswith("NO"):
        return False

    print(f"[CLASSIFIER WARNING] LLM returned unparseable response: {repr(answer)}")
    print("[CLASSIFIER WARNING] Defaulting to EMERGENCY (conservative safety).")
    return True
