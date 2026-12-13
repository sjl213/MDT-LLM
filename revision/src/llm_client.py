"""
Unified LLM client (v2)
=======================
Same dispatch as src/multi_agent_mdt._call_llm, but returns the served model
identity, token usage (incl. reasoning tokens), finish reason and latency,
and supports per-call temperature / max_tokens overrides, retries with
back-off, and DeepSeek V4 thinking-mode controls.

Model registry = config.MODELS + EXTRA_MODELS below (revision-time models).
"""
import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from openai import OpenAI
import anthropic

EXTRA_MODELS = {
    # DeepSeek V4 (post-April-2026 lineup). The `deepseek-reasoner` alias used in the
    # original study resolved to DeepSeek-V3.2 (thinking mode) at run time (April 2026);
    # it now resolves to V4.1-Flash and max_tokens now *includes* reasoning tokens.
    "deepseek-v4-pro": {"provider": "openai", "model_id": "deepseek-v4-pro", "api_key_var": "DEEPSEEK_API_KEY",
                        "base_url": "https://api.deepseek.com/v1", "max_tokens": 8192, "thinking": True},
    "deepseek-v4-pro-nothink": {"provider": "openai", "model_id": "deepseek-v4-pro", "api_key_var": "DEEPSEEK_API_KEY",
                                "base_url": "https://api.deepseek.com/v1", "max_tokens": 2048, "thinking": False},
    "deepseek-flash": {"provider": "openai", "model_id": "deepseek-flash", "api_key_var": "DEEPSEEK_API_KEY",
                       "base_url": "https://api.deepseek.com/v1", "max_tokens": 8192, "thinking": True},
    "deepseek-flash-nothink": {"provider": "openai", "model_id": "deepseek-flash", "api_key_var": "DEEPSEEK_API_KEY",
                               "base_url": "https://api.deepseek.com/v1", "max_tokens": 2048, "thinking": False},
    # OpenAI frontier tier (optional, addresses tier-asymmetry comment)
    "gpt-4.1": {"provider": "openai", "model_id": "gpt-4.1-2025-04-14", "api_key_var": "OPENAI_API_KEY",
                "base_url": "https://api.openai.com/v1"},
    # Independent third judge candidates (vendors not among the evaluated models)
    "qwen3-235b": {"provider": "openai", "model_id": "Qwen/Qwen3-235B-A22B-Instruct-2507-tput",
                   "api_key_var": "TOGETHER_API_KEY", "base_url": "https://api.together.xyz/v1"},
    "claude-haiku-4-5": {"provider": "anthropic", "model_id": "claude-haiku-4-5-20251001", "api_key_var": "ANTHROPIC_API_KEY",
                         "base_url": None},
}
MODELS = {**config.MODELS, **EXTRA_MODELS}
_clients = {}


def _client(name):
    if name in _clients: return _clients[name]
    m = MODELS[name]
    key = os.environ.get(m["api_key_var"], "") or getattr(config, m["api_key_var"], "")
    if not key:
        raise RuntimeError(f"missing API key {m['api_key_var']} for {name}")
    c = anthropic.Anthropic(api_key=key) if m["provider"] == "anthropic" else OpenAI(api_key=key, base_url=m["base_url"])
    _clients[name] = c
    return c


def call_llm(name, system, user, temperature=None, max_tokens=None, retries=5):
    """Returns dict(text, reasoning, served_model, finish_reason, usage{input,output,reasoning}, latency_s, error)."""
    m = MODELS[name]
    temperature = config.EXPERIMENT["temperature"] if temperature is None else temperature
    max_tokens = max_tokens or m.get("max_tokens") or config.EXPERIMENT["max_tokens"]
    out = dict(model=name, text="", reasoning="", served_model=None, finish_reason=None,
               usage=dict(input=None, output=None, reasoning=None), latency_s=None, error=None)
    for attempt in range(retries):
        t0 = time.time()
        try:
            c = _client(name)
            if m["provider"] == "anthropic":
                r = c.messages.create(model=m["model_id"], max_tokens=max_tokens, temperature=temperature,
                                      system=system, messages=[{"role": "user", "content": user}])
                out.update(text="".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip(),
                           served_model=r.model, finish_reason=r.stop_reason,
                           usage=dict(input=r.usage.input_tokens, output=r.usage.output_tokens, reasoning=None))
            else:
                kw = {}
                if "thinking" in m:
                    kw["extra_body"] = {"thinking": {"type": "enabled" if m["thinking"] else "disabled"}}
                r = c.chat.completions.create(model=m["model_id"], temperature=temperature, max_tokens=max_tokens,
                                              messages=[{"role": "system", "content": system},
                                                        {"role": "user", "content": user}], **kw)
                msg = r.choices[0].message
                u = r.usage
                rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None) if u else None
                out.update(text=(msg.content or "").strip(), reasoning=(getattr(msg, "reasoning_content", None) or ""),
                           served_model=r.model, finish_reason=r.choices[0].finish_reason,
                           usage=dict(input=u.prompt_tokens if u else None, output=u.completion_tokens if u else None, reasoning=rt))
            out["latency_s"] = round(time.time() - t0, 2)
            if not out["text"]:
                # thinking models can exhaust the whole budget in reasoning: retry once or twice with a larger budget
                if out["finish_reason"] == "length" and m.get("thinking") and max_tokens < 32768:
                    max_tokens = min(32768, max_tokens * 2); out["error"] = None
                    continue
                out["error"] = f"empty content (finish={out['finish_reason']})"
            return out
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            if "402" in out["error"] or "Insufficient Balance" in out["error"] or "no credits" in out["error"]:
                return out          # billing errors are not transient: do not retry
            wait = min(60, (2 ** attempt) + random.random() * 2)
            time.sleep(wait)
    return out


def call_llm_text(name, system, user, **kw):
    r = call_llm(name, system, user, **kw)
    return r["text"] if not r["error"] else f"[ERROR] {r['error']}"


if __name__ == "__main__":
    for n in sys.argv[1:] or ["claude-sonnet"]:
        r = call_llm(n, "You are a helpful assistant.", "Reply with the single word OK.", max_tokens=200)
        print(n, {k: v for k, v in r.items() if k != "text"}, repr(r["text"][:40]))
