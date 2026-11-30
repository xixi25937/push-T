import base64
import io
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import requests

_PRINT_LOCK = threading.Lock()

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_CODE_MODEL = "gemini-4-neon"
DEFAULT_VDM_MODEL = "claude-haiku-5-5"
DEFAULT_THINKING_EFFORT = "medium"


def _get_config():
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing API key: set LLM_API_KEY.")
    code_model = os.environ.get("CODE_MODEL", DEFAULT_CODE_MODEL)
    vdm_model = os.environ.get("VDM_MODEL", DEFAULT_VDM_MODEL)
    return base_url, api_key, code_model, vdm_model


def to_data_url(image) -> str:
    """Convert a file path, PIL Image, or HxWx3 uint8 array to a PNG data URL."""
    if isinstance(image, (str, Path)):
        img = Image.open(image)
    elif isinstance(image, Image.Image):
        img = image
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image.astype(np.uint8))
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _to_anthropic_messages(messages, system):
    sys_parts, out = [], []
    for m in messages:
        if m.get("role") == "system":
            sys_parts.append(m["content"])
            continue
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "image_url":
                    header, b64 = p["image_url"]["url"].split(";base64,", 1)
                    media_type = header.split(":", 1)[1]
                    parts.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}})
                else:
                    parts.append(p)
            out.append({"role": m["role"], "content": parts})
        else:
            out.append({"role": m["role"], "content": content})
    sys_prompt = "\n\n".join(sys_parts) if sys_parts else (system or "You are a helpful robotics coding assistant.")
    return sys_prompt, out


def _post_stream(
    url: str, headers: dict, payload: dict, timeout: int, label: str, is_anthropic: bool, log_prefix: str = "llm"
) -> str:
    body = {**payload, "stream": True}
    t0 = time.monotonic()
    eff = (payload.get("output_config") or {}).get("effort") or payload.get("reasoning_effort")
    tag = f"{payload.get('model')}({eff})" if eff else str(payload.get("model"))
    print(f"[{log_prefix}] {tag} ", end="", flush=True)
    backoffs = [3, 6, 12, 20]
    for attempt in range(5):
        stream_started = False
        try:
            with requests.post(url, headers=headers, json=body, timeout=(30, timeout), stream=True) as resp:
                if resp.status_code != 200:
                    retryable = resp.status_code == 429 or resp.status_code >= 500 or (
                        resp.status_code == 400 and "请求无效" in resp.text
                    )
                    blocked = resp.status_code == 403 or any(
                        tok in resp.text.lower() for tok in ("access denied", "forbidden", "waf", "guard")
                    )
                    err = RuntimeError(f"{label} HTTP {resp.status_code}: {resp.text[:300]}")
                    if not retryable or blocked or attempt >= len(backoffs):
                        print(" failed", flush=True)
                        raise err
                    time.sleep(backoffs[attempt])
                    continue

                stream_started = True
                chunks, ev_count, in_tok, out_tok, cache_tok = [], 0, "?", "?", 0
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    data_str = raw[5:].strip()
                    if data_str == "[DONE]":
                        break
                    ev = json.loads(data_str)
                    if ev.get("type") == "error":
                        print(" error", flush=True)
                        raise RuntimeError(f"{label} stream error: {ev}")
                    ev_count += 1
                    if ev_count % 20 == 0:
                        sys.stdout.write(".")
                        sys.stdout.flush()
                    if is_anthropic:
                        u = (ev.get("message") or {}).get("usage") or ev.get("usage") or {}
                        if "input_tokens" in u:
                            in_tok = u["input_tokens"]
                        if "cache_read_input_tokens" in u:
                            cache_tok = u["cache_read_input_tokens"]
                        if "output_tokens" in u:
                            out_tok = u["output_tokens"]
                        if ev.get("type") == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                            chunks.append(ev["delta"].get("text", ""))
                    else:
                        u = ev.get("usage") or {}
                        if "prompt_tokens" in u:
                            in_tok = u["prompt_tokens"]
                        details = u.get("prompt_tokens_details") or {}
                        if "cached_tokens" in details:
                            cache_tok = details["cached_tokens"]
                        if "completion_tokens" in u:
                            out_tok = u["completion_tokens"]
                        if ev.get("choices"):
                            chunks.append((ev["choices"][0].get("delta") or {}).get("content") or "")
                text = "".join(chunks)
                if not text.strip() and attempt < (2 if log_prefix == "vdm" else 1):
                    time.sleep(2 * (attempt + 1))
                    continue
                cache_str = f", cache={cache_tok}" if cache_tok else ""
                with _PRINT_LOCK:
                    print(f"\n[{log_prefix}] {tag} done (in={in_tok}{cache_str}, out={out_tok}, {time.monotonic() - t0:.1f}s)", flush=True)
                return text
        except requests.RequestException as exc:
            if not stream_started and attempt < len(backoffs):
                time.sleep(backoffs[attempt])
                continue
            if attempt < len(backoffs):
                print(" retry", flush=True)
                time.sleep(backoffs[attempt])
                continue
            print(" aborted", flush=True)
            raise RuntimeError(f"{label} request failed: {exc}") from exc
    raise RuntimeError(f"{label} failed after retries")


def chat(
    messages, model=None, system=None, max_tokens=2048, timeout=120, effort=None, log_prefix="llm", base_url=None, api_key=None
) -> str:
    """Send a streaming chat request (Anthropic /messages for Claude/Gemini, OpenAI otherwise)."""
    cfg_url, cfg_key, code_model, _ = _get_config()
    base_url = (base_url or cfg_url).rstrip("/")
    api_key = api_key or cfg_key
    chosen = model or code_model
    eff = (os.environ.get("THINKING_EFFORT", DEFAULT_THINKING_EFFORT) if effort is None else effort).strip().lower()
    if chosen.lower().startswith(("claude", "gemini")):
        sys_prompt, ant_msgs = _to_anthropic_messages(messages, system)
        # Thinking blocks count toward max_tokens; raise floor on high/xhigh/max so code output is not truncated.
        min_tok = 8192 if eff in ("high", "xhigh", "max") else 1024
        ant_max = max(int(max_tokens), min_tok)
        payload = {"model": chosen, "max_tokens": ant_max, "system": sys_prompt, "messages": ant_msgs}
        if eff in ("low", "medium", "high", "xhigh", "max"):
            payload["output_config"] = {"effort": eff}
        return _post_stream(
            f"{base_url}/messages",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
            payload,
            timeout,
            "Anthropic",
            True,
            log_prefix=log_prefix,
        )

    payload_msgs = list(messages)
    # Ensure a leading system message for strict OpenAI-compatible endpoints.
    if not payload_msgs or payload_msgs[0].get("role") != "system":
        sys_prompt = system or "You are a helpful robotics coding assistant."
        payload_msgs.insert(0, {"role": "system", "content": sys_prompt})

    min_tok = 32768 if "reasoner" in chosen.lower() else (8192 if eff in ("high", "xhigh", "max") else 1024)
    oai_max = max(int(max_tokens), min_tok)
    payload = {
        "model": chosen,
        "messages": payload_msgs,
        "max_tokens": oai_max,
        "stream_options": {"include_usage": True},
    }
    if eff in ("low", "medium", "high", "xhigh", "max") and not ("reasoner" in chosen.lower()):
        payload["reasoning_effort"] = eff

    return _post_stream(
        f"{base_url}/chat/completions",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload,
        timeout,
        "LLM",
        False,
        log_prefix=log_prefix,
    )


def chat_vision(prompt, images, model=None, system=None, max_tokens=1024, timeout=120) -> str:
    """Send a text prompt plus one or more images to a VLM and return text."""
    _, _, _, vdm_model = _get_config()
    chosen_vdm = model or vdm_model
    default_vdm_eff = "" if chosen_vdm.lower().startswith(("claude", "gemini")) else "low"
    vdm_eff = os.environ.get("VDM_THINKING_EFFORT", default_vdm_eff).strip().lower()
    vdm_base = os.environ.get("VDM_BASE_URL", "").rstrip("/") or None
    vdm_key = os.environ.get("VDM_API_KEY") or None
    imgs = list(images) if isinstance(images, (list, tuple)) else [images]
    content = [{"type": "text", "text": prompt}]
    content.extend({"type": "image_url", "image_url": {"url": to_data_url(img)}} for img in imgs)
    return chat(
        [{"role": "user", "content": content}],
        model=chosen_vdm,
        system=system or "You are an objective visual observer. Do not write code.",
        max_tokens=max_tokens,
        timeout=timeout,
        effort=vdm_eff,
        log_prefix="vdm",
        base_url=vdm_base,
        api_key=vdm_key,
    )


if __name__ == "__main__":
    s, am = _to_anthropic_messages(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}],
        None,
    )
    assert s == "sys" and am[0]["content"][1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}

    text_reply = chat(
        [{"role": "user", "content": "Write one Python comment line saying ready."}],
        max_tokens=512,
    )
    assert isinstance(text_reply, str) and text_reply.strip(), f"Empty text reply: {text_reply!r}"
    print("[text]", text_reply.strip())

    smoke_dir = Path(__file__).resolve().parent / "outputs" / "step2_smoke"
    vision_reply = chat_vision(
        "Compare these two robot tabletop images (before and after). In 2 short sentences, describe how the T-block moved.",
        [
            smoke_dir / "smoke_before.png",
            smoke_dir / "smoke_after.png",
        ],
        max_tokens=512,
    )
    assert isinstance(vision_reply, str) and vision_reply.strip(), f"Empty vision reply: {vision_reply!r}"
    print("[vision]", vision_reply.strip())
