"""
Biofloc RAG — LLM Backends
==========================
Unified interface for multiple LLMs:
    - DeepSeek V4 Flash    (default, cheap, fast)
    - Claude Sonnet 4.6    (balanced)
    - Claude Opus 4.7      (most capable)

Each backend exposes:
    generate(system_prompt: str, user_prompt: str) -> str
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import anthropic

load_dotenv()

# ============================================================
# MODEL REGISTRY
# ============================================================

MODELS = {
    # The "deepseek" picker entry now resolves to V4-flash. V3
    # (deepseek-chat) and V4-pro were exercised across the full
    # T1-T10 walkthrough; V4-flash passed every site (scope
    # classifier, relevance judge, intake extractor, state-update
    # detector, emergency classifier, diagnosis-query synth, retrieval-
    # query synth, switch-mode summarizer, per-mode answer LLM) and
    # is the cheapest / fastest of the three. The
    # `_deepseek_extra_body` helper keeps Thinking-Mode disabled for
    # this V4 model_id so it behaves like V3 — no reasoning_content
    # eats the max_tokens budget.
    "deepseek":      {"provider": "deepseek", "model_id": "deepseek-v4-flash"},
    "claude-sonnet": {"provider": "claude",   "model_id": "claude-sonnet-4-6"},
    "gpt-mini":      {"provider": "openai",   "model_id": "gpt-5.4-mini"},
}

DEFAULT_MODEL = "deepseek"

# ============================================================
# CLIENTS  (lazy-init so we only auth what's actually used)
# ============================================================

_deepseek_client = None
_claude_client   = None
_openai_client   = None

def _get_deepseek():
    global _deepseek_client
    if _deepseek_client is None:
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY not found in .env")
        # Per-request timeout so a hung DeepSeek call (V4 series can hang
        # on the long Q&A prompt before returning empty) doesn't block
        # the answer pipeline for the OpenAI SDK's default 10 minutes.
        # Configurable via DEEPSEEK_TIMEOUT env var; default 30 seconds —
        # long RAG prompts routinely take 8–15 s and the previous 12 s
        # default was silently truncating legitimate generations into
        # the "empty" bucket.
        timeout_s = float(os.getenv("DEEPSEEK_TIMEOUT", "30.0"))
        _deepseek_client = OpenAI(
            api_key=key,
            base_url="https://api.deepseek.com",
            timeout=timeout_s,
        )
    return _deepseek_client

def _get_claude():
    global _claude_client
    if _claude_client is None:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not found in .env")
        _claude_client = anthropic.Anthropic(api_key=key)
    return _claude_client

def _get_openai():
    global _openai_client
    if _openai_client is None:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not found in .env")
        _openai_client = OpenAI(api_key=key)
    return _openai_client

# ============================================================
# UNIFIED GENERATE FUNCTION
# ============================================================

def _deepseek_extra_body(model_id: str) -> dict:
    """V4 ships with Thinking Mode default-ON, which silently eats the
    entire `max_tokens` budget into `reasoning_content` and leaves
    `content` empty (finish_reason='length'). The Phase-0 diagnostic
    captured this signal across V4-flash and V4-pro. Disable thinking
    for V4 model IDs so they behave like V3 — emit answer text
    directly. V3 (deepseek-chat) doesn't have Thinking Mode in the
    first place, so we don't pass the flag there.
    """
    if model_id.startswith("deepseek-v4"):
        return {"thinking": {"type": "disabled"}}
    return {}


def _extract_deepseek_content(response, model_id: str, caller: str) -> str:
    """Pull the assistant text out of a DeepSeek response object AND
    log diagnostic detail about the raw API result.

    Phase 0 of the V4 hypothesis-sweep: we don't yet know whether
    V4 empties are caused by Thinking-Mode-default-on (H2 — content
    is empty but reasoning_content is populated), missing
    reasoning_content round-trip in multi-turn (H1 — content empty,
    reasoning empty, finish='stop'), or aggressive attention
    compression (H3 — content empty, finish='length' or
    'content_filter'). Capturing finish_reason + content_len +
    reasoning_len + usage every call lets the next plan phase be
    selected from real evidence.
    """
    try:
        choice = response.choices[0]
        msg = choice.message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or ""
        finish = getattr(choice, "finish_reason", None)
        usage = getattr(response, "usage", None)
    except (AttributeError, IndexError) as e:
        print(
            f"[deepseek raw] {caller} model={model_id} "
            f"FAILED to unpack response: {type(e).__name__}: {e}"
        )
        return ""

    print(
        f"[deepseek raw] {caller} model={model_id} "
        f"finish={finish!r} content_len={len(content)} "
        f"reasoning_len={len(reasoning)} usage={usage}"
    )
    # H2 signal: content empty, reasoning_content has substance →
    # V4's Thinking Mode emitted the trace and our SDK didn't see
    # the answer.
    if not content and reasoning:
        print(
            f"[deepseek raw] H2 SIGNAL: content EMPTY but "
            f"reasoning_content has {len(reasoning)} chars; "
            f"first 200: {reasoning[:200]!r}"
        )
    return content


def generate(system_prompt: str,
             user_prompt: str,
             model_name: str = DEFAULT_MODEL,
             max_tokens: int = 2048,
             temperature: float = 0.2) -> str:
    """
    Generate an LLM response using the chosen backend.

    Args:
        system_prompt: Instructions for the LLM (role, behavior, format).
        user_prompt:   The actual user-facing query (with RAG context inside).
        model_name:    "deepseek" | "claude-sonnet" | "claude-opus"
        max_tokens:    Max tokens to generate.
        temperature:   0.0 = deterministic, higher = more creative.

    Returns:
        The model's text response.
    """
    if model_name not in MODELS:
        valid = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Valid: {valid}")

    spec = MODELS[model_name]
    provider = spec["provider"]
    model_id = spec["model_id"]

    if provider == "deepseek":
        client = _get_deepseek()
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=_deepseek_extra_body(model_id),
        )
        return _extract_deepseek_content(response, model_id, "generate")

    elif provider == "claude":
        client = _get_claude()
        kwargs = {
            "model":       model_id,
            "max_tokens":  max_tokens,
            "system":      system_prompt,
            "messages":    [{"role": "user", "content": user_prompt}],
        }
        # Claude Opus 4.7 deprecated the temperature parameter
        if "opus" not in model_id:
            kwargs["temperature"] = temperature
        response = client.messages.create(**kwargs)
        return response.content[0].text
        client = _get_claude()
        response = client.messages.create(
            model=model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text

    elif provider == "openai":
        client = _get_openai()
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_completion_tokens=max_tokens,
        )
        return response.choices[0].message.content
        

    else:
        raise ValueError(f"Unsupported provider: {provider}")

def generate_chat(system_prompt: str,
                  messages: list,
                  model_name: str = DEFAULT_MODEL,
                  max_tokens: int = 2048,
                  temperature: float = 0.2) -> str:
    """
    Multi-turn version of generate(). Takes a list of conversation messages
    instead of a single user_prompt.

    Args:
        system_prompt: Instructions for the LLM (role, behavior, format).
        messages:      List of {"role": "user"|"assistant", "content": str}
        model_name:    "deepseek" | "claude-sonnet" | "claude-opus" | "gpt" | "gpt-mini"
        max_tokens:    Max tokens to generate.
        temperature:   0.0 = deterministic, higher = more creative.
    """
    if model_name not in MODELS:
        valid = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Valid: {valid}")

    spec     = MODELS[model_name]
    provider = spec["provider"]
    model_id = spec["model_id"]

    if provider == "deepseek":
        client = _get_deepseek()
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        response = client.chat.completions.create(
            model=model_id,
            messages=full_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=_deepseek_extra_body(model_id),
        )
        return _extract_deepseek_content(response, model_id, "generate_chat")

    elif provider == "claude":
        client = _get_claude()
        kwargs = {
            "model":       model_id,
            "max_tokens":  max_tokens,
            "system":      system_prompt,
            "messages":    messages,
        }
        if "opus" not in model_id:
            kwargs["temperature"] = temperature
        response = client.messages.create(**kwargs)
        return response.content[0].text

    elif provider == "openai":
        client = _get_openai()
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        response = client.chat.completions.create(
            model=model_id,
            messages=full_messages,
            max_completion_tokens=max_tokens,
        )
        return response.choices[0].message.content

    else:
        raise ValueError(f"Unsupported provider: {provider}")
# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL

    print(f"Testing model: {model}\n")
    answer = generate(
        system_prompt="You are a helpful aquaculture researcher. Be concise.",
        user_prompt="In one sentence, what is biofloc technology?",
        model_name=model,
    )
    print("ANSWER:", answer)
