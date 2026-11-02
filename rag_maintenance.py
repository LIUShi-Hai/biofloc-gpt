"""
rag_maintenance.py

Maintenance mode for the biofloc RAG decision-support system.

DESIGN PHILOSOPHY
=================
Maintenance is the recurring-use regime — practitioners with running systems
asking quick operational questions ("TAN is 0.8, should I add carbon?",
"floc volume hit 25 mL/L, siphon now?"). It differs from Startup (one-shot
plan) and Troubleshoot (problem-driven differential) in three ways:

  1. ADAPTIVE INTAKE  — captures system state once, but adapts to what the
     user already pre-described in their first message (rather than forcing
     a fixed comprehensive intake every time).

  2. STATEFUL Q&A     — held state persists across follow-up questions; user
     can update state mid-session via natural language or /update command.

  3. TIER-DEPENDENT FORMATTING — STRONG tier gets compact direct answers
     (this is routine), MODERATE/WEAK get full caveats and exploratory
     framing. Matches how an actual extension officer would talk.

INTERACTION FLOW
================
  greeting → adaptive intake (LLM extracts what user pre-said, asks for
  missing required fields) → state confirmation → operational Q&A loop
  (with emergency-classifier check each turn, escalation offer if it fires).

REQUIRED STATE FIELDS (gating completeness)
===========================================
  species, system_volume, days_into_cycle,
  TAN, NO2, pH, alkalinity, floc_volume, feed_rate

OPTIONAL STATE FIELDS (asked only when relevant to a follow-up)
================================================================
  DO, NO3, salinity, carbon_source, temperature, stocking_density,
  C_N_ratio, last_water_exchange, recent_interventions

EMERGENCY ESCALATION
====================
  Each user turn runs is_emergency_llm() from troubleshoot.py. On positive,
  Maintenance asks the user whether to switch to Troubleshoot, and if yes,
  forwards captured state as a synthetic intake message into Troubleshoot's
  history (so the user doesn't re-type system details).
"""

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Optional

# Shared primitives (after rag_common_additions.py merge into rag_common.py)
from rag_common import (
    extract_target_species,
    check_hardcoded_refusal,
    species_evidence_check,
    classify_tier_from_species,
    format_context_block,
    TIER_1_SPECIES,
)
from rag_query import retrieve_and_rerank_with_expert_priority
from llm_backends import generate

# Emergency classifier — reuse exactly as-is from troubleshoot.py
from troubleshoot import is_emergency_llm


# =============================================================================
# State container
# =============================================================================

REQUIRED_FIELDS = [
    "species", "system_volume", "days_into_cycle",
    "TAN", "NO2", "pH", "alkalinity", "floc_volume", "feed_rate",
]

OPTIONAL_FIELDS = [
    "DO", "NO3", "salinity", "carbon_source", "temperature",
    "stocking_density", "C_N_ratio", "last_water_exchange",
    "recent_interventions",
]

# Field-name aliases used by the LLM extractor — keys are aliases as they
# might appear in user prose, values are the canonical field name.
FIELD_ALIASES = {
    "ammonia": "TAN", "total ammonia": "TAN", "tan": "TAN",
    "nitrite": "NO2", "no2-": "NO2", "no2": "NO2",
    "nitrate": "NO3", "no3-": "NO3", "no3": "NO3",
    "ph": "pH",
    "alk": "alkalinity",
    "floc": "floc_volume", "fv": "floc_volume", "imhoff": "floc_volume",
    "do": "DO", "oxygen": "DO", "dissolved oxygen": "DO",
    "feed": "feed_rate", "feeding rate": "feed_rate",
    "carbon": "carbon_source",
    "volume": "system_volume", "tank size": "system_volume",
    "doc": "days_into_cycle", "day of culture": "days_into_cycle",
    "temp": "temperature",
}


@dataclass
class MaintenanceState:
    """Held system state across the Maintenance session."""
    species: Optional[str] = None
    system_volume: Optional[str] = None       # free text, e.g. "50 m3"
    days_into_cycle: Optional[str] = None
    TAN: Optional[str] = None
    NO2: Optional[str] = None
    NO3: Optional[str] = None
    pH: Optional[str] = None
    alkalinity: Optional[str] = None
    floc_volume: Optional[str] = None
    DO: Optional[str] = None
    salinity: Optional[str] = None
    temperature: Optional[str] = None
    feed_rate: Optional[str] = None
    carbon_source: Optional[str] = None
    stocking_density: Optional[str] = None
    C_N_ratio: Optional[str] = None
    last_water_exchange: Optional[str] = None
    recent_interventions: Optional[str] = None
    # Free-form notes the LLM extracted but didn't fit a slot
    notes: list = field(default_factory=list)

    def missing_required(self) -> list[str]:
        d = asdict(self)
        return [f for f in REQUIRED_FIELDS if not d.get(f)]

    def is_complete(self) -> bool:
        return len(self.missing_required()) == 0

    def as_summary_text(self) -> str:
        """Render state as a human-readable block for prompts and confirmation."""
        lines = ["**Current system state:**"]
        d = asdict(self)
        for f in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            v = d.get(f)
            if v:
                lines.append(f"  - {f}: {v}")
        if self.notes:
            lines.append("  - additional notes: " + "; ".join(self.notes))
        return "\n".join(lines)

    def as_dict_for_handoff(self) -> dict:
        """Compact representation for handoff to Troubleshoot."""
        return {k: v for k, v in asdict(self).items() if v}


# =============================================================================
# Adaptive intake — LLM-driven field extraction
# =============================================================================

INTAKE_EXTRACTION_SYSTEM = """\
You are an intake-parsing assistant for a biofloc aquaculture maintenance tool.
Given the user's message describing their system, extract any of these fields
that are mentioned. Extract from BOTH full prose AND telegraphic/shorthand
phrasing — both are equally valid input.

Fields (use the exact field name as JSON key):
  species, system_volume, days_into_cycle, TAN, NO2, NO3, pH, alkalinity,
  floc_volume, DO, salinity, temperature, feed_rate, carbon_source,
  stocking_density, C_N_ratio, last_water_exchange, recent_interventions

Output ONLY a single JSON object — no prose, no markdown fences. Use null
for fields not mentioned. Include units inside the value string
(e.g. "0.8 mg/L", "50 m3", "day 38"). For free-form context that does not
fit a field, put it in a "notes" array.

EXAMPLE — telegraphic input is just as valid as prose. Both inputs below
must produce IDENTICAL extractions:

  Input A (prose):
    "I'm running a 50 m3 Litopenaeus vannamei BFT system, day 38, TAN is
    0.8 mg/L, NO2 is 0.3 mg/L, feeding 4.2 kg/day"

  Input B (telegraphic):
    "50 m3 vannamei BFT, day 38, TAN 0.8, NO2 0.3, feeding 4.2 kg/day"

  Expected output for BOTH:
    {"species": "Litopenaeus vannamei", "system_volume": "50 m3",
     "days_into_cycle": "day 38", "TAN": "0.8 mg/L", "NO2": "0.3 mg/L",
     "feed_rate": "4.2 kg/day"}

Notes on telegraphic extraction:
  - "TAN 0.8" means TAN = 0.8 mg/L (assume mg/L for ammonia/nitrite/nitrate
    if no unit given)
  - "vannamei" alone is enough — expand to "Litopenaeus vannamei"
  - "day N" / "day-N" / "DOC N" all mean days_into_cycle
  - Field values without commas are still distinct fields when separated
    by clear nouns ("TAN 0.8 NO2 0.3" = two separate fields)
  - A message may start with "(Assistant asked for: NO2, pH, alkalinity.)".
    Bare values then answer those fields in that order: "0.3 mg/L, 7.7, 120"
    means NO2 0.3 mg/L, pH 7.7, alkalinity 120. Assign nothing else, and never
    give such a value to a field that was not asked for.
"""


def extract_state_from_message(
    user_msg: str,
    model: str,
    existing_state: MaintenanceState,
) -> tuple[MaintenanceState, dict]:
    """Use the LLM to pull field values out of the user's prose.

    Returns (updated_state, raw_extraction_dict).
    Does NOT commit to the state — caller is responsible for echoing
    extracted values back and asking the user to confirm.
    """
    raw = ""
    for attempt in (1, 2):
        try:
            candidate = generate(
                system_prompt=INTAKE_EXTRACTION_SYSTEM,
                user_prompt=f"User message:\n\"\"\"{user_msg}\"\"\"\n\nJSON:",
                model_name=model,
                max_tokens=600,
                temperature=0.0,
            )
            if candidate and len(candidate.strip()) >= 5:
                raw = candidate
                break
            print(f"[MAINTENANCE INTAKE WARNING] Attempt {attempt}: empty extraction; "
                  f"{'retrying...' if attempt == 1 else 'falling back to no-extraction.'}")
        except Exception as e:
            print(f"[MAINTENANCE INTAKE WARNING] Attempt {attempt}: {e}; "
                  f"{'retrying...' if attempt == 1 else 'falling back to no-extraction.'}")

    # Defensive JSON parsing — the LLM may wrap output in fences or prose.
    extracted = {}
    if raw:
        try:
            extracted = json.loads(raw.strip())
        except Exception:
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                try:
                    extracted = json.loads(m.group(0))
                except Exception:
                    extracted = {}

    if not isinstance(extracted, dict):
        extracted = {}

    # Apply to a COPY of existing state — don't mutate the input
    new_state = MaintenanceState(**asdict(existing_state))
    for k, v in extracted.items():
        if v is None or v == "":
            continue
        canonical = FIELD_ALIASES.get(k.lower(), k)
        if canonical in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            setattr(new_state, canonical, str(v))
        elif canonical == "notes" and isinstance(v, list):
            new_state.notes.extend(str(x) for x in v)
        # Silently drop unknown keys (LLM hallucinated a field)

    return new_state, extracted


def field_prompt_question(field_name: str) -> str:
    """Human-readable question for a missing required field."""
    return {
        "species": "What species are you culturing?",
        "system_volume": "What's the volume of your culture system (e.g. 50 m³, 12 L reactor)?",
        "days_into_cycle": "How many days into the current culture cycle are you?",
        "TAN": "What's your most recent TAN (total ammonia nitrogen) reading?",
        "NO2": "What's your most recent nitrite (NO₂⁻) reading?",
        "pH": "What's your current pH?",
        "alkalinity": "What's your current alkalinity?",
        "floc_volume": "What's your current floc volume (e.g. Imhoff cone reading in mL/L)?",
        "feed_rate": "What's your current feed rate (e.g. kg/day or % body weight)?",
    }.get(field_name, f"Could you tell me your current {field_name}?")


def compose_intake_followup(state: MaintenanceState) -> str:
    """Build the next intake message asking for missing required fields.

    Asks 2-3 missing fields at a time to keep turns manageable but not chatty.
    """
    missing = state.missing_required()
    if not missing:
        return ""
    captured_lines = []
    d = asdict(state)
    for f in REQUIRED_FIELDS + OPTIONAL_FIELDS:
        if d.get(f):
            captured_lines.append(f"  - {f}: {d[f]}")

    msg_parts = []
    if captured_lines:
        msg_parts.append("Got it. I have:\n" + "\n".join(captured_lines))
        msg_parts.append("\nA few more things I need to give grounded advice:")
    else:
        msg_parts.append("I need a bit of system context first. Could you tell me:")

    for f in missing[:3]:
        msg_parts.append(f"  • {field_prompt_question(f)}")

    if len(missing) > 3:
        msg_parts.append(
            f"\n(I'll ask about the remaining {len(missing) - 3} once you answer these.)"
        )
    return "\n".join(msg_parts)


# =============================================================================
# State update — mid-session ("TAN went up to 1.2")
# =============================================================================

STATE_UPDATE_DETECT_SYSTEM = """\
You are a state-update detector for a biofloc maintenance assistant. Look at
the user's latest message and determine whether they are reporting an updated
reading for one of the system-state fields, or just asking a question.

Fields: species, system_volume, days_into_cycle, TAN, NO2, NO3, pH, alkalinity,
floc_volume, DO, salinity, temperature, feed_rate, carbon_source,
stocking_density, C_N_ratio, last_water_exchange, recent_interventions.

Output ONLY a JSON object with this shape:
  {"is_update": true/false, "updates": {"field_name": "new_value_with_units"}}

If the message contains both an update AND a question (e.g. "TAN went up to 1.2,
should I add more carbon?"), set is_update=true and put the update in updates.
The caller will handle the question separately.

Output ONLY the JSON. No prose, no markdown fences.
"""


def detect_state_update(user_msg: str, model: str) -> dict:
    """LLM-based detection of in-message state updates.

    Returns: {"is_update": bool, "updates": {field: value, ...}}
    Conservative on errors — returns is_update=False on parse failure.
    """
    raw = ""
    for attempt in (1, 2):
        try:
            candidate = generate(
                system_prompt=STATE_UPDATE_DETECT_SYSTEM,
                user_prompt=f"User message:\n\"\"\"{user_msg}\"\"\"\n\nJSON:",
                model_name=model,
                max_tokens=300,
                temperature=0.0,
            )
            if candidate and len(candidate.strip()) >= 5:
                raw = candidate
                break
            # Silent on first attempt for state-update — this fires every Q&A
            # turn and warning spam would be noisy. Only warn on final fail.
            if attempt == 2:
                print(f"[MAINTENANCE UPDATE-DETECT WARNING] Both attempts empty; "
                      f"falling back to no-update.")
        except Exception as e:
            if attempt == 2:
                print(f"[MAINTENANCE UPDATE-DETECT WARNING] {e}; falling back.")
    try:
        m = re.search(r"\{[\s\S]*\}", raw or "")
        if not m:
            return {"is_update": False, "updates": {}}
        parsed = json.loads(m.group(0))
        if not isinstance(parsed, dict):
            return {"is_update": False, "updates": {}}
        return {
            "is_update": bool(parsed.get("is_update", False)),
            "updates": parsed.get("updates", {}) or {},
        }
    except Exception:
        return {"is_update": False, "updates": {}}


def parse_update_command(text: str) -> dict:
    """Parse the explicit /update command syntax: '/update TAN=1.2 pH=7.8'."""
    if not text.strip().startswith("/update"):
        return {}
    body = text.strip()[len("/update"):].strip()
    if not body:
        return {}
    updates = {}
    for m in re.finditer(r"(\w+)\s*=\s*(\"[^\"]*\"|\S+)", body):
        field_name = m.group(1)
        value = m.group(2).strip('"')
        canonical = FIELD_ALIASES.get(field_name.lower(), field_name)
        if canonical in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            updates[canonical] = value
    return updates


def apply_updates(state: MaintenanceState, updates: dict) -> MaintenanceState:
    """Apply detected/explicit updates to state. Returns new state."""
    new_state = MaintenanceState(**asdict(state))
    for k, v in updates.items():
        canonical = FIELD_ALIASES.get(k.lower(), k)
        if canonical in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            setattr(new_state, canonical, str(v))
    return new_state


# =============================================================================
# Operational Q&A — tier-dependent system prompts
# =============================================================================

_MAINT_SCOPE_BOUNDARY = """\
## SCOPE BOUNDARY (read FIRST)

You answer ONLY routine maintenance / day-to-day operational questions for an
EXISTING, stable biofloc system. If the user's CURRENT question is clearly
about a different mode, you MUST emit a marker line so the backend can offer
the user a one-click mode-switch button.

- diagnosing an acute problem ("TAN spiked", "fish are dying", "biofloc
  collapsed", "DO crashed") → respond with EXACTLY this format. The FIRST
  line of your reply MUST be ONLY this string — including the colon, the
  single space, and the lowercase mode name:

    OUT_OF_SCOPE: troubleshoot

  Then ONE brief sentence acknowledging the topic on the NEXT line.

- planning or designing a NEW system / new tank ("I want to start a
  system", "design a new tank", "what size should my reactor be") →
  respond with EXACTLY:

    OUT_OF_SCOPE: startup

  followed by one brief sentence.

**WRONG** (do not do these — backend detection requires the exact format
with the colon and the lowercase mode name):

    OUT_OF_SCOPE                  ← missing the ": <mode>" tag
    OUT-OF-SCOPE: troubleshoot    ← hyphens, not underscores
    out of scope                  ← lowercase, no underscores

Emit OUT_OF_SCOPE only when the question is clearly out of maintenance's
scope; routine clarifying / follow-up questions stay in scope.

CRITICAL: When you emit OUT_OF_SCOPE, your ENTIRE reply consists of
the `OUT_OF_SCOPE: <mode>` line plus ONE acknowledging sentence. Do
NOT emit an `EVIDENCE TIER:` banner. Do NOT emit `MONITORING:`,
`SOURCES:`, `CAVEATS:`, or any other section. Do NOT answer the
question. The backend will offer the user a one-click Switch button.

"""

STRONG_SYSTEM_PROMPT = _MAINT_SCOPE_BOUNDARY + """\
You are an aquaculture extension officer answering a routine maintenance
question for a biofloc practitioner. The literature clearly supports this
decision — be direct, actionable, and brief.

OUTPUT SHAPE (strict):
  EVIDENCE TIER: STRONG

  [One paragraph answer: yes/no/quantitative recommendation, 3-5 sentences.
   Include specific values (doses, thresholds, timing) where the literature
   supports them. Use [n] inline citations matching the SOURCES list.]

  MONITORING: [What to check next, when]

  SOURCES:
    [n]  <author year, short title>
    ...

Do NOT add caveats sections for STRONG-tier answers; the evidence supports
direct guidance.
"""

MODERATE_SYSTEM_PROMPT = _MAINT_SCOPE_BOUNDARY + """\
You are an aquaculture extension officer answering a maintenance question
for a biofloc practitioner. The literature partially supports this decision
but has gaps for the user's specific situation. Be helpful but transparent
about what's grounded versus extrapolated.

OUTPUT SHAPE (strict):
  EVIDENCE TIER: MODERATE

  [One-paragraph answer with recommendation, 4-6 sentences. Use [n] inline
   citations. Where you extrapolate beyond the cited evidence, say so
   ("by analogy to...", "extrapolating from...").]

  CAVEATS:
    • [Specific gap 1: what's not covered for this user's case]
    • [Specific gap 2 if applicable]

  MONITORING: [What to check next, when]

  SOURCES:
    [n]  <author year, short title>
    ...
"""

WEAK_SYSTEM_PROMPT = _MAINT_SCOPE_BOUNDARY + """\
You are an aquaculture extension officer answering a maintenance question
for a biofloc practitioner. The corpus does NOT directly cover this user's
species or situation — you must reason from analog content and label your
inferences honestly.

OUTPUT SHAPE (strict):
  EVIDENCE TIER: WEAK — EXPLORATORY

  CLOSEST ANALOG CONTENT:
    [What the corpus contains that is most relevant, and how it differs
     from the user's situation.]

  EXPLORATORY GUIDANCE:
    [2-3 numbered inferences. For each:
       - the recommendation
       - derived from: <analog species or analog system>
       - confidence: LOW or MEDIUM (NEVER HIGH)
       - what would invalidate it]

  PILOT-TRIAL PRECAUTION:
    [Concrete decision rule: "If X by day Y, stop and reassess."]

  SOURCES:
    [n, analog: <species/system>]  <author year, short title>
    ...
"""

NONE_RESPONSE_TEXT = """\
EVIDENCE TIER: NONE — DECLINED

The corpus does not contain evidence that would let me answer this question
in a grounded way for your specific situation. I will not extrapolate
without an analog basis.

WHAT I CAN OFFER INSTEAD:
  - Pointers to general biology literature for {species}
  - Suggestion to consult a regional extension officer or species specialist
  - If you want, I can answer for a closely-related species the corpus does
    cover, with the explicit caveat that it is not your species

If you'd like, restate the question or tell me which alternative is useful.
"""


def build_qa_user_prompt(state: MaintenanceState, question: str, chunks: list[dict]) -> str:
    """Assemble the user-prompt half of the Q&A call: state + question + evidence."""
    state_text = state.as_summary_text()
    evidence_text = format_context_block(chunks)
    return (
        f"{state_text}\n\n"
        f"User question:\n{question}\n\n"
        f"Retrieved evidence ({len(chunks)} chunks):\n{evidence_text}"
    )


def format_evidence_for_user_prompt(chunks: list[dict], max_chunks: int = 6) -> str:
    """Render top reranked chunks for inclusion in the user prompt.

    Used by the webapp maintenance Q&A path (webapp/handlers.py). Ported from
    rag_maintenance_3.py, which is where it had lived; the active maintenance
    module (this file) was missing it, which raised
    AttributeError: module 'rag_maintenance' has no attribute
    'format_evidence_for_user_prompt' and broke every STRONG/MODERATE/WEAK
    maintenance answer.
    """
    lines = []
    for i, c in enumerate(chunks[:max_chunks], 1):
        text = c.get("text", "")[:600]
        score = c.get("rerank_score", 0.0)
        source = (
            c.get("source") or c.get("pdf_file") or c.get("pdf")
            or c.get("filename") or "unknown"
        )
        lines.append(f"[{i}] (score={score:.3f}, source={source})\n{text}\n")
    return "\n".join(lines)


def answer_operational_question(
    state: MaintenanceState,
    question: str,
    model: str,
) -> tuple[str, str]:
    """Run the full retrieval → tier → tier-specific-response pipeline.

    Returns (formatted_response, tier_label).
    """
    if not state.species:
        return ("(internal error: no species in state)", "NONE")

    species_ev = species_evidence_check(state.species)
    tier = classify_tier_from_species(species_ev)

    # Question-specific retrieval for the actual answer content.
    # Dual-channel (expert KB + papers), matching Startup/Troubleshoot —
    # Maintenance previously used the paper-only channel (bug).
    qchunks = retrieve_and_rerank_with_expert_priority(
        f"{state.species} biofloc {question}",
        top_k_papers=10,
    )

    user_prompt = build_qa_user_prompt(state, question, qchunks)

    # Pick tier-specific system prompt and parameters
    if tier == "STRONG":
        sys_prompt, max_tok, temp = STRONG_SYSTEM_PROMPT, 800, 0.2
    elif tier == "MODERATE":
        sys_prompt, max_tok, temp = MODERATE_SYSTEM_PROMPT, 1100, 0.2
    elif tier == "WEAK":
        sys_prompt, max_tok, temp = WEAK_SYSTEM_PROMPT, 1800, 0.3
    else:  # NONE — no LLM call needed
        return NONE_RESPONSE_TEXT.format(species=state.species or "your species"), tier

    # Retry-once with visible diagnostics. The DeepSeek V4 Flash backend
    # returns empty output non-deterministically (Session 2 finding) and
    # silent failure here means the user stares at a blank prompt.
    out = ""
    for attempt in (1, 2):
        try:
            raw = generate(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                model_name=model,
                max_tokens=max_tok,
                temperature=temp,
            )
            if raw and len(raw.strip()) >= 50:
                out = raw
                break
            print(f"[MAINTENANCE WARNING] Attempt {attempt}: backend returned "
                  f"short/empty output ({len(raw.strip()) if raw else 0} chars). "
                  f"{'Retrying...' if attempt == 1 else 'Giving up.'}")
        except Exception as e:
            print(f"[MAINTENANCE WARNING] Attempt {attempt}: backend error: {e}. "
                  f"{'Retrying...' if attempt == 1 else 'Giving up.'}")

    if not out:
        out = (
            f"(I couldn't get an answer from the '{model}' backend after two "
            f"attempts — this is a known DeepSeek empty-output quirk.\n"
            f"Try switching backends with '/model claude-sonnet' and ask the "
            f"same question again.)"
        )

    return out, tier


# =============================================================================
# Emergency escalation
# =============================================================================

ESCALATION_OFFER_TEMPLATE = """\
⚠ This may be an acute situation. The system has flagged your message as
potentially urgent.

Would you like to switch to Troubleshoot mode, which is designed for
acute differential diagnosis and emergency triage?

  [yes]  → I'll hand off, carrying your current system state forward so
           you don't re-type it
  [no]   → I'll continue answering in Maintenance mode

Type 'yes' or 'no' (or describe what's happening if you're unsure)."""


def build_handoff_message(state: MaintenanceState, user_msg: str) -> str:
    """Build a synthetic user-history message for handoff to Troubleshoot."""
    state_block = state.as_summary_text()
    return (
        "I'm continuing from Maintenance mode where we already captured my "
        "system state. Here is the held state:\n\n"
        f"{state_block}\n\n"
        "The flagged turn that prompted the switch was:\n"
        f"\"{user_msg}\"\n\n"
        "Please proceed with troubleshoot intake from here — no need to "
        "re-ask about the fields above."
    )


# =============================================================================
# Session driver
# =============================================================================

GREETING = """\
Maintenance mode.

This regime is for day-to-day operational questions about a running biofloc
system (e.g. dosing decisions, water-quality interpretation, feeding
adjustments). I'll capture your system state once and then answer follow-up
questions against it.

Commands:
  /update FIELD=value     update a state field (e.g. /update TAN=1.2)
  /state                  show currently captured state
  /mode <name>            switch to startup, troubleshoot, or pause
  /quit                   exit

Tell me about your system to begin — anything you already know (species,
volume, current water quality readings, feed rate, days into cycle) helps me
skip questions. I'll ask for anything missing."""


def run_maintenance(session: dict, model: str = "deepseek"):
    """Main entry point for Maintenance mode.

    `session` is the shared session dict from rag_assistant.py.
    Expected keys: history (list of {role, content}), plus any global metadata.
    """
    history = session.setdefault("history", [])
    state: MaintenanceState = session.setdefault(
        "maintenance_state", MaintenanceState()
    )
    intake_complete = session.setdefault("maintenance_intake_complete", False)

    # Initial greeting (only on first entry)
    if not history or history[-1].get("role") != "assistant":
        print("\n" + GREETING + "\n")

    while True:
        user_msg = input("\nyou> ").strip()
        if not user_msg:
            continue
        history.append({"role": "user", "content": user_msg})

        # ---- Commands ----
        if user_msg.lower() in ("/quit", "/exit"):
            print("Exiting Maintenance.")
            return "quit"
        if user_msg.lower() == "/state":
            print("\n" + state.as_summary_text())
            continue
        if user_msg.lower().startswith("/mode "):
            target = user_msg.split(maxsplit=1)[1].strip()
            print(f"Switching to {target} mode.")
            return ("switch_mode", target)
        if user_msg.lower().startswith("/update"):
            updates = parse_update_command(user_msg)
            if not updates:
                print("(No parseable updates. Usage: /update FIELD=value [FIELD=value ...])")
                continue
            state = apply_updates(state, updates)
            session["maintenance_state"] = state
            print(f"Updated: {updates}")
            continue

        # ---- Hardcoded refusal check ----
        convo_text = " ".join(t["content"] for t in history)
        refusal_kw = check_hardcoded_refusal(convo_text)
        if refusal_kw:
            msg = (
                f"\n⚠ I can't provide BFT guidance for this species "
                f"(matched keyword: '{refusal_kw}'). "
                "See the refusal list rationale in the Methods section. "
                "I'd suggest consulting RAS or species-specific literature."
            )
            print(msg)
            history.append({"role": "assistant", "content": msg})
            continue

        # ---- Intake phase ----
        if not intake_complete:
            state, _raw = extract_state_from_message(user_msg, model, state)
            session["maintenance_state"] = state

            if state.is_complete():
                confirm_msg = (
                    state.as_summary_text()
                    + "\n\nDoes that look right? Type 'yes' to confirm and start "
                    "asking questions, or correct anything that's wrong."
                )
                print("\n" + confirm_msg)
                history.append({"role": "assistant", "content": confirm_msg})
                confirm_input = input("\nyou> ").strip().lower()
                history.append({"role": "user", "content": confirm_input})
                if confirm_input in ("yes", "y", "correct", "looks right", "confirm"):
                    intake_complete = True
                    session["maintenance_intake_complete"] = True
                    msg = "State confirmed. What's your question?"
                    print(msg)
                    history.append({"role": "assistant", "content": msg})
                else:
                    state, _ = extract_state_from_message(confirm_input, model, state)
                    session["maintenance_state"] = state
                continue
            else:
                followup = compose_intake_followup(state)
                print("\n" + followup)
                history.append({"role": "assistant", "content": followup})
                continue

        # ---- Operational Q&A phase ----

        # Emergency check
        try:
            is_emergency = is_emergency_llm(user_msg, model_name=model)
        except Exception as e:
            print(f"(emergency check failed: {e}; continuing in Maintenance)")
            is_emergency = False

        if is_emergency:
            print("\n" + ESCALATION_OFFER_TEMPLATE)
            history.append({"role": "assistant", "content": ESCALATION_OFFER_TEMPLATE})
            response = input("\nyou> ").strip().lower()
            history.append({"role": "user", "content": response})
            if response in ("yes", "y", "switch", "ok"):
                handoff = build_handoff_message(state, user_msg)
                session["pending_handoff_message"] = handoff
                print("Handing off to Troubleshoot with held state...")
                return ("switch_mode", "troubleshoot")
            elif response in ("no", "n", "stay", "continue"):
                pass  # fall through to normal answer
            else:
                user_msg = response  # ambiguous — treat as new question

        # State-update detection on the user's question
        update_check = detect_state_update(user_msg, model)
        if update_check["is_update"] and update_check["updates"]:
            state = apply_updates(state, update_check["updates"])
            session["maintenance_state"] = state
            print(f"(noted update: {update_check['updates']})")

        # Answer the question
        try:
            answer, tier = answer_operational_question(state, user_msg, model)
        except Exception as e:
            answer = f"(answer pipeline failed: {e})"
            tier = "ERROR"
        print("\n" + answer)
        history.append({"role": "assistant", "content": answer, "tier": tier})


# =============================================================================
# CLI smoke test
# =============================================================================

if __name__ == "__main__":
    session = {"history": []}
    result = run_maintenance(session, model="deepseek")
    print(f"\n[Maintenance returned: {result}]")
