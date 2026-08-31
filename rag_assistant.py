"""
Biofloc RAG — Unified Assistant
=================================
Single entry point for all BFT decision-support regimes.

Modes:
    (1) startup       — startup (production or reactor)
    (2) maintenance   — day-to-day operational advice for a running system
    (3) troubleshoot  — differential diagnosis for active systems

(Pause/seed-biofloc-storage was originally scoped as a fourth regime;
see PAUSE_SCOPING_AND_REMOVAL.md for the rationale for its removal:
the BFT corpus does not document between-cycle preservation as an
operational stage.)

Usage:
    python rag_assistant.py                          # default DeepSeek
    python rag_assistant.py --model claude-sonnet
    python rag_assistant.py --mode troubleshoot      # skip the greeting menu
"""

import sys
import argparse
import textwrap

from rag_query    import retrieve_and_rerank, retrieve_and_rerank_with_expert_priority
from llm_backends import generate_chat, MODELS, DEFAULT_MODEL
from rag_common import (
    INTAKE_COMPLETE_MARKER,
    is_user_confirming,
    new_session,
    last_assistant_content,
    safe_print,
    print_help,
    print_sources,
)
import citation_verifier

# Import regime-specific modules
import rag_startup as startup_mod          # existing v3
import troubleshoot as ts_mod
import rag_maintenance as maint_mod        # new — runs as a sub-loop


# ============================================================
# MODE REGISTRY
# ============================================================

AVAILABLE_MODES = {
    "1": "startup",
    "2": "maintenance",
    "3": "troubleshoot",
    "startup":      "startup",
    "maintenance":  "maintenance",
    "troubleshoot": "troubleshoot",
}

UNIFIED_GREETING = textwrap.dedent("""
    Hello - I'm your BFT decision-support assistant, grounded in the
    peer-reviewed biofloc literature.

    What can I help you with today?

      (1) Startup           — plan a new BFT system or reactor
      (2) Day-to-day maintenance     — operational advice for a running system
      (3) Troubleshooting            — diagnose a problem in an active system

    Reply with the number, the name (e.g. "troubleshoot"), or describe
    what you need and I'll route you.
""").strip()


# ============================================================
# MODE-SPECIFIC DISPATCH
# ============================================================

def get_system_prompt(mode: str) -> str:
    if mode == "startup":
        return startup_mod.SYSTEM_PROMPT
    elif mode == "troubleshoot":
        return ts_mod.TROUBLESHOOT_SYSTEM_PROMPT
    # Note: maintenance is a self-contained sub-loop, doesn't use this path
    return ""


def get_mode_greeting(mode: str) -> str:
    if mode == "startup":
        return startup_mod.initial_greeting()
    elif mode == "troubleshoot":
        return ts_mod.troubleshoot_greeting()
    elif mode == "maintenance":
        # Maintenance prints its own greeting when run_maintenance() starts.
        # Return a brief handoff message here for the dispatcher's history.
        return ("Switching you to Maintenance mode for operational questions "
                "about a running biofloc system.")
    return UNIFIED_GREETING


def parse_mode_from_message(text: str) -> str:
    text_lower = text.strip().lower()
    if text_lower in AVAILABLE_MODES:
        return AVAILABLE_MODES[text_lower]
    if "startup" in text_lower or "start" in text_lower or "plan" in text_lower:
        return "startup"
    if "troubleshoot" in text_lower or "diagnos" in text_lower or "problem" in text_lower:
        return "troubleshoot"
    if "maintenance" in text_lower or "maintain" in text_lower or "daily" in text_lower:
        return "maintenance"
    return None


# ============================================================
# STARTUP-MODE TURN HANDLER
# ============================================================

def handle_startup_turn(session, user_msg, model_name):
    """Handle one user turn in startup mode."""

    last_assist = last_assistant_content(session["history"])

    if is_user_confirming(user_msg, last_assist) and not session["has_drafted"]:
        convo_text = " ".join(
            turn["content"] for turn in session["history"]
            if turn["role"] in ("user", "assistant")
        )

        refusal_kw = startup_mod.check_hardcoded_refusal(convo_text)
        if refusal_kw:
            print(f"[hardcoded refusal triggered: '{refusal_kw}']")
            augmented, _ = startup_mod.build_drafting_message(
                user_msg, "REFUSE", protocol_chunks=[],
                refuse_reason=refusal_kw,
            )
            session["has_drafted"] = True
            return augmented

        target_species = startup_mod.extract_target_species(session["history"])
        tier = None
        species_chunks = []
        is_regime_a = bool(
            target_species and target_species.lower() not in (
                "n/a", "none", "not applicable", "fish-free", "no fish"
            )
        )

        if is_regime_a:
            print(f"[checking species-specific evidence for: {target_species}]")
            try:
                species_evidence = startup_mod.species_evidence_check(target_species)
                tier = startup_mod.classify_tier(species_evidence)
                print(f"[species evidence: mentions={species_evidence['species_mentions']}  "
                      f"top_score={species_evidence['top_score']:.3f}  →  tier={tier}]")
                species_chunks = species_evidence["chunks"]
            except Exception as e:
                print(f"Species check error (defaulting to MODERATE): {e}")
                tier = "MODERATE"
        else:
            print("[Regime B detected — skipping species check]")
            tier = None

        print("[synthesizing retrieval query ...]")
        try:
            query = startup_mod.synthesize_retrieval_query(session["history"], model_name)
            print(f"[retrieval query: {query}]")
        except Exception as e:
            print(f"Query synthesis error: {e}")
            return None

        print("[retrieving + reranking (dual-channel: expert KB + papers) ...]")
        try:
            # Dual-channel: expert chunks (Avnimelech textbook) first,
            # then research-paper chunks. Each is tagged with source_type
            # so format_context_block + the LLM prompt can distinguish.
            protocol_chunks = retrieve_and_rerank_with_expert_priority(query)
            session["last_chunks"] = protocol_chunks
        except Exception as e:
            print(f"Retrieval error: {e}")
            return None

        if tier is None:
            top = protocol_chunks[0]["rerank_score"] if protocol_chunks else 0.0
            if top >= startup_mod.PROTOCOL_QUALITY_STRONG:
                tier = "STRONG"
            elif top >= startup_mod.PROTOCOL_QUALITY_MODERATE:
                tier = "MODERATE"
            else:
                tier = "NONE"
            print(f"[Regime B tier: {tier} (top rerank = {top:.3f})]")

        augmented, _ = startup_mod.build_drafting_message(
            user_msg, tier,
            protocol_chunks=protocol_chunks,
            species_chunks=species_chunks,
            target_species=target_species,
        )
        session["has_drafted"] = True
        return augmented

    return user_msg


# ============================================================
# TROUBLESHOOT-MODE TURN HANDLER
# ============================================================

def handle_troubleshoot_turn(session, user_msg, model_name, urgent_flag=False):
    """Handle one user turn in troubleshoot mode."""

    last_assist = last_assistant_content(session["history"])

    is_first_user_msg = not any(t["role"] == "user" and not t.get("meta", False) for t in session["history"])
    emergency = is_first_user_msg and (urgent_flag or ts_mod.is_emergency_llm(user_msg, model_name))

    if emergency and not session.get("emergency_handled"):
        print("[EMERGENCY MODE TRIGGERED — bypassing intake]")
        try:
            chunks = ts_mod.emergency_retrieve(user_msg)
            session["last_chunks"] = chunks
            top_score = chunks[0]["rerank_score"] if chunks else 0.0
            print(f"[emergency context retrieved (top rerank = {top_score:.3f})]")
        except Exception as e:
            print(f"Emergency retrieval error: {e}")
            chunks = []

        augmented = ts_mod.build_emergency_message(user_msg, chunks)
        session["emergency_handled"] = True
        return augmented

    if is_user_confirming(user_msg, last_assist) and not session["has_drafted"]:
        print("[synthesizing diagnosis query ...]")
        try:
            query = ts_mod.synthesize_diagnosis_query(session["history"], model_name)
            print(f"[diagnosis query: {query}]")
        except Exception as e:
            print(f"Query synthesis error: {e}")
            return None

        print("[retrieving + reranking (dual-channel: expert KB + papers) ...]")
        try:
            # Dual-channel for the diagnosis-drafting path. Emergency
            # retrieval (ts_mod.emergency_retrieve) still uses the
            # paper-only path for latency.
            chunks = retrieve_and_rerank_with_expert_priority(query)
            session["last_chunks"] = chunks
            top_score = chunks[0]["rerank_score"] if chunks else 0.0
            print(f"[top retrieval score: {top_score:.3f}]")
        except Exception as e:
            print(f"Retrieval error: {e}")
            return None

        augmented = ts_mod.build_diagnosis_message(user_msg, chunks)
        session["has_drafted"] = True
        return augmented

    return user_msg


# ============================================================
# MAINTENANCE-MODE SUB-LOOP HANDLER
# ============================================================

def handle_maintenance_subloop(session, model_name):
    """Hand control to Maintenance's self-contained sub-loop.

    Maintenance runs its own input loop until the user types /quit or
    /mode <name>. The sub-loop returns one of:
        "quit"                          — user wants to exit the assistant
        ("switch_mode", target_mode)    — user wants to switch regimes
    """
    print()  # blank line before maintenance greeting
    result = maint_mod.run_maintenance(session, model=model_name)

    # Maintenance's emergency-escalation path sets this key in the session
    # to forward held state into Troubleshoot's history.
    handoff = session.pop("pending_handoff_message", None)

    if result == "quit":
        return ("exit_assistant", None)

    if isinstance(result, tuple) and result[0] == "switch_mode":
        target = result[1]
        target_canon = parse_mode_from_message(target)
        if target_canon is None:
            print(f"Unknown mode '{target}'. Returning to mode menu.")
            return ("switch_mode", None)

        # If switching to Troubleshoot and we have a handoff message,
        # inject it as a synthetic first user turn so Troubleshoot's
        # intake sees the held state.
        if target_canon == "troubleshoot" and handoff:
            print("[forwarding held Maintenance state to Troubleshoot]")
            session["pending_first_msg"] = handoff

        return ("switch_mode", target_canon)

    # Defensive fallback — shouldn't happen
    return ("switch_mode", None)


# ============================================================
# MAIN CHAT LOOP
# ============================================================

def chat_loop(model_name: str, initial_mode: str = None):
    print("=" * 70)
    print("  Biofloc RAG — Unified Assistant")
    print(f"  Active model: {model_name}")
    print("  Commands: /help  /model  /sources  /mode  /restart  /urgent  /quit")
    print("=" * 70)

    session = new_session()

    if initial_mode:
        session["mode"] = initial_mode
        greeting = get_mode_greeting(initial_mode)
        print(f"\n[Mode: {initial_mode}]")
    else:
        greeting = UNIFIED_GREETING

    # Maintenance prints its own greeting from inside run_maintenance,
    # so we only print/store the greeting here for non-maintenance modes.
    if session["mode"] != "maintenance":
        print(f"\nAssistant:\n{greeting}\n")
        session["history"].append({"role": "assistant", "content": greeting})

    # If the assistant was started directly in maintenance mode, hand off
    # to the sub-loop immediately.
    if session["mode"] == "maintenance":
        result = handle_maintenance_subloop(session, model_name)
        if result[0] == "exit_assistant":
            return
        if result[0] == "switch_mode":
            if result[1] is None:
                session["mode"] = None
                print(f"\n{UNIFIED_GREETING}\n")
            else:
                session = new_session()
                session["mode"] = result[1]
                greeting = get_mode_greeting(result[1])
                print(f"\n--- Switched to mode: {result[1]} ---\n\nAssistant:\n{greeting}\n")
                session["history"].append({"role": "assistant", "content": greeting})

    while True:
        # Synthetic pre-filled first message (e.g. from Maintenance handoff)
        pending = session.pop("pending_first_msg", None)
        if pending:
            print(f"\n[Pre-filled context from previous mode:]\n{pending}\n")
            user_msg = pending
        else:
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
                old_mode = session["mode"]
                session = new_session()
                session["mode"] = old_mode
                greeting = get_mode_greeting(old_mode) if old_mode else UNIFIED_GREETING
                print(f"\n--- New session ---\n")
                if old_mode:
                    print(f"[Mode: {old_mode}]")
                print(f"\nAssistant:\n{greeting}\n")
                session["history"].append({"role": "assistant", "content": greeting})
                # If restarted into maintenance, hand off to sub-loop
                if old_mode == "maintenance":
                    result = handle_maintenance_subloop(session, model_name)
                    if result[0] == "exit_assistant":
                        break
                    if result[0] == "switch_mode":
                        if result[1] is None:
                            session["mode"] = None
                            print(f"\n{UNIFIED_GREETING}\n")
                        else:
                            session = new_session()
                            session["mode"] = result[1]
                            greeting = get_mode_greeting(result[1])
                            print(f"\n--- Switched to mode: {result[1]} ---\n\nAssistant:\n{greeting}\n")
                            session["history"].append({"role": "assistant", "content": greeting})

            elif cmd == "/mode":
                if len(parts) < 2:
                    print(f"Current mode: {session['mode'] or 'not selected'}")
                    print("Available: startup, maintenance, troubleshoot")
                else:
                    new_mode = parse_mode_from_message(parts[1])
                    if new_mode:
                        session = new_session()
                        session["mode"] = new_mode
                        greeting = get_mode_greeting(new_mode)
                        if new_mode != "maintenance":
                            print(f"\n--- Switched to mode: {new_mode} ---\n\nAssistant:\n{greeting}\n")
                            session["history"].append({"role": "assistant", "content": greeting})
                        else:
                            print(f"\n--- Switched to mode: {new_mode} ---")
                            # Hand off to maintenance sub-loop
                            result = handle_maintenance_subloop(session, model_name)
                            if result[0] == "exit_assistant":
                                break
                            if result[0] == "switch_mode":
                                if result[1] is None:
                                    session["mode"] = None
                                    print(f"\n{UNIFIED_GREETING}\n")
                                else:
                                    session = new_session()
                                    session["mode"] = result[1]
                                    greeting = get_mode_greeting(result[1])
                                    print(f"\n--- Switched to mode: {result[1]} ---\n\nAssistant:\n{greeting}\n")
                                    session["history"].append({"role": "assistant", "content": greeting})
                    else:
                        print(f"Unknown mode: {parts[1]}")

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
                print_sources(session["last_chunks"])

            elif cmd == "/urgent":
                session["urgent_next"] = True
                print("Flagged: next message will be treated as urgent.")

            else:
                print(f"Unknown command: {cmd}  (try /help)")

            continue

        # ─── Mode selection (only if no mode set yet) ────────────
        if session["mode"] is None:
            chosen = parse_mode_from_message(user_msg)
            if chosen:
                session["mode"] = chosen
                greeting = get_mode_greeting(chosen)
                if chosen != "maintenance":
                    print(f"\n[Mode: {chosen}]\n\nAssistant:\n{greeting}\n")
                    session["history"].append({
                        "role": "user", "content": user_msg, "meta": True
                    })
                    session["history"].append({
                        "role": "assistant", "content": greeting, "meta": True
                    })
                else:
                    print(f"\n[Mode: {chosen}]")
                    # Hand off to maintenance sub-loop
                    result = handle_maintenance_subloop(session, model_name)
                    if result[0] == "exit_assistant":
                        break
                    if result[0] == "switch_mode":
                        if result[1] is None:
                            session["mode"] = None
                            print(f"\n{UNIFIED_GREETING}\n")
                        else:
                            session = new_session()
                            session["mode"] = result[1]
                            greeting = get_mode_greeting(result[1])
                            print(f"\n--- Switched to mode: {result[1]} ---\n\nAssistant:\n{greeting}\n")
                            session["history"].append({"role": "assistant", "content": greeting})
                continue
            else:
                print("\nI didn't catch which mode you want. Please reply with one of:\n"
                      "  1 (startup), 2 (maintenance), 3 (troubleshoot)\n"
                      "or the name of the mode.\n")
                continue

        # ─── Dispatch to mode-specific handler ──────────────────
        mode = session["mode"]

        if mode == "startup":
            augmented = handle_startup_turn(session, user_msg, model_name)
        elif mode == "troubleshoot":
            urgent_flag = session.pop("urgent_next", False)
            augmented = handle_troubleshoot_turn(session, user_msg, model_name,
                                                urgent_flag=urgent_flag)
        else:
            print(f"Unknown mode: {mode}")
            continue

        if augmented is None:
            continue

        session["history"].append({"role": "user", "content": augmented})

        # ─── Generate response ──────────────────────────────────
        print(f"[generating with {model_name} ...]\n")
        try:
            system_prompt = get_system_prompt(mode)
            answer = generate_chat(
                system_prompt=system_prompt,
                messages=session["history"],
                model_name=model_name,
                max_tokens=6144,
            )
        except Exception as e:
            print(f"Generation error: {e}")
            session["history"].pop()
            continue

        # ─── Citation verification ─────────────────────────────
        # Run the 4-layer post-processor over the response, inserting
        # missing-cite / wrong-cite / threshold flags and appending a
        # Citation Accuracy Report. Skips REFUSE / NONE / EMERGENCY
        # tiers (no quantitative claims to verify). Disable via
        # citation_verifier.ENABLE_CITATION_VERIFICATION = False.
        if citation_verifier.ENABLE_CITATION_VERIFICATION:
            try:
                answer = citation_verifier.verify_response(
                    response=answer,
                    augmented_user_msg=augmented,
                )
            except Exception as e:
                print(f"[CITATION VERIFIER] error: {e}; skipping verification")

        print("Assistant:")
        safe_print(answer)
        print()
        session["history"].append({"role": "assistant", "content": answer})


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Biofloc RAG unified assistant")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODELS.keys()),
        help=f"LLM backend (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=["startup", "maintenance", "troubleshoot"],
        help="Skip the mode selector and start directly in the given mode",
    )
    args = parser.parse_args()
    chat_loop(args.model, initial_mode=args.mode)


if __name__ == "__main__":
    main()
