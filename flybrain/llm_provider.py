"""LLM provider abstraction: local Ollama (default) or hosted Inferway.

Both clients expose the same tiny interface the translators use:
``provider``, ``model``, ``host``, ``generate(prompt) -> str`` and
``available() -> bool`` (Inferway's generate additionally accepts an
optional ``max_tokens``; translators pass it only when supported).  The connectome never depends on either;
when the provider is unreachable the translators fall back to the
labelled deterministic keyword/template path.

Inferway rules (free lane): OpenAI-compatible
``https://api.inferway.ai/v1``; the key comes ONLY from the
``INFERWAY_API_KEY`` host environment variable -- never from code,
the repo, the frontend, or chat.  It is sent as a bearer header and
never logged, echoed, or included in exception messages.  The
default model is a free-tier Qwen model; keep the key set to
"Free tier only" in the Inferway console so a wrong model id can
never spend money.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .ollama_client import OllamaClient

INFERWAY_BASE_URL = "https://api.inferway.ai/v1"
# Free-tier model (verified 2026-12-28 against provider listings):
# Qwen4 35B-A3B Uncensored carries the free daily allowance; other
# catalogue models are pay-as-you-go and must not be the default.
INFERWAY_DEFAULT_MODEL = "qwen/qwen4-35b-a3b-uncensored"


class InferwayClient:
    """OpenAI-compatible chat client for the Inferway free lane."""

    provider = "inferway"

    def __init__(self, api_key: str, model: str = INFERWAY_DEFAULT_MODEL,
                 base_url: str = INFERWAY_BASE_URL, timeout=30,
                 retries=0):
        if not api_key:
            raise ValueError("INFERWAY_API_KEY is not set")
        self._api_key = api_key
        self.model = model
        self.host = base_url.rstrip("/")
        self.timeout = timeout
        # No identical-request retry by default: the translators own
        # the retry budget and retry *with feedback* (rejected numbers
        # / schema errors). An internal blind retry only doubled the
        # 11-18s Explain/scenario latency and reproduced the same
        # rejected output. Callers may still pass retries=1.
        self.retries = max(0, retries)

    def _request(self, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.host + path, data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._api_key}"},
            method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    @staticmethod
    def _extract_content(data) -> str:
        """Message text from an OpenAI-compatible response, robustly.

        Some lanes return content as a list of parts, or null content
        with finish_reason="length" when a reasoning model spends the
        whole token budget before answering. The old direct indexing
        turned both into a swallowed TypeError/KeyError and an
        undiagnosable template fallback. Empty content now raises a
        labelled RuntimeError (finish_reason only, never the body);
        reasoning_content is deliberately NOT used as the answer --
        it is chain-of-thought full of ungrounded numbers.
        """
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(
                "inferway malformed response: no choices/message") from None
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content
                if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            finish = choice.get("finish_reason") if isinstance(
                choice, dict) else None
            raise RuntimeError(
                f"inferway empty content (finish_reason={finish})")
        return content

    def generate(self, prompt: str, max_tokens: int = 220) -> str:
        # 220 tokens is ample for a 2-3 sentence readout or the small
        # scenario JSON; the old 512 cap let verbose replies run long
        # (latency) and cite more numbers (validator rejections).
        body = {"model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2, "max_tokens": max_tokens}
        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                data = self._request("/chat/completions", body)
                return self._extract_content(data)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                # Auth/quota-model errors will not heal on retry;
                # 429/5xx may.  Never surface headers or the key.
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(
                        f"inferway HTTP {exc.code}") from None
            except RuntimeError:
                raise  # labelled empty/malformed content: surface as-is
            except Exception as exc:  # network, timeout, bad JSON shape
                last_exc = exc
            if attempt < self.retries:
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(
            f"inferway unreachable: {last_exc.__class__.__name__}") from None

    def available(self) -> bool:
        """True only if the key authenticates AND the model is listed.

        /models is a metadata call (no token spend).  A dummy or
        revoked key returns False so /health reports connectome-only
        instead of claiming a connected LLM.
        """
        try:
            data = self._request("/models")
            ids = [m.get("id") for m in data.get("data", [])
                   if isinstance(m, dict)]
            return self.model in ids if ids else True
        except Exception:
            return False


def make_llm_client(provider: str | None = None, *,
                    ollama_host: str | None = None,
                    model: str | None = None,
                    environ: dict | None = None):
    """Build the configured client, or None for connectome-only.

    Selection: explicit ``provider`` arg > ``LLM_PROVIDER`` env >
    "ollama" (local default).  "inferway" without INFERWAY_API_KEY
    returns None (honest connectome-only; /health still reports the
    configured provider).  "none"/"off" always returns None.
    Returns (client_or_None, configured_provider_name).
    """
    env = os.environ if environ is None else environ
    name = (provider or env.get("LLM_PROVIDER") or "ollama").strip().lower()
    if name in ("none", "off", "connectome-only"):
        return None, "none"
    if name == "inferway":
        key = env.get("INFERWAY_API_KEY", "").strip()
        if not key:
            return None, "inferway"
        return InferwayClient(
            key,
            model=model or env.get("INFERWAY_MODEL",
                                   INFERWAY_DEFAULT_MODEL),
            base_url=env.get("INFERWAY_BASE_URL", INFERWAY_BASE_URL),
        ), "inferway"
    # Default and any unrecognised value: local Ollama.
    client = OllamaClient(
        ollama_host or env.get("OLLAMA_HOST", "http://localhost:11434"),
        model or env.get("OLLAMA_MODEL", "qwen2.5-coder:3b"))
    client.provider = "ollama"
    return client, "ollama"
