"""Helpers for the agent-demo integration tests: replay setups, an independent reading of
each cassette's usage (parsed from the wire format here, not by the adapters), and a fake
Ollama HTTP endpoint for CLI paths no cassette covers.

Whether a cassette is a live recording or was written by hand from documentation is read
from the file's own ``source`` (never assumed per provider), and every replay is listed in
the terminal summary (``conftest.py``).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2

from kit.llm.factory import ModelSetup, build_model
from kit.llm.ledger import TokenCounts
from kit.llm.retry import RetryPolicy
from kit.testing.cassettes import Cassette, CassetteTransport
from serve.cli import REPLAY_API_KEY, cassette_path

DEMO_PROVIDERS = ("anthropic", "gemini", "openai", "ollama")

#: (provider, source, recorded_at) of every demo cassette replayed in this session; printed
#: in the terminal summary so a replay is never mistaken for a live run.
REPLAYED: list[tuple[str, str, str]] = []


def replay_id(provider: str) -> str:
    """Test id: says "replay" so ``-v`` output alone is unambiguous."""
    return f"replay-{provider}"


def load_cassette(provider: str, path: Path | None = None) -> Cassette:
    return Cassette.load(path or cassette_path(provider))


def is_authored(provider: str, path: Path | None = None) -> bool:
    """From the cassette's own ``source`` (a live re-record flips it)."""
    return load_cassette(provider, path).source == "authored-from-docs"


@dataclass
class Replay:
    provider: str
    path: Path
    transport: CassetteTransport
    http: httpx2.AsyncClient
    setup: ModelSetup

    @property
    def source(self) -> str:
        return self.transport.source

    async def close(self) -> None:
        """Close the setup and the client, then fail on any mismatch / unplayed call."""
        await self.setup.close()
        await self.http.aclose()
        self.transport.finish()


def replay(provider: str, path: Path | None = None, **options: Any) -> Replay:
    """The real stack (factory → route → adapter) for ``provider`` over its cassette."""
    path = path or cassette_path(provider)
    transport = CassetteTransport(path, mode="replay")
    http = httpx2.AsyncClient(transport=transport)
    setup = build_model(
        provider,
        http_client=http,
        api_keys={provider: REPLAY_API_KEY},
        retry=RetryPolicy(max_attempts=1),
        env={},
        **options,
    )
    cassette = transport.cassette
    REPLAYED.append((provider, cassette.source, cassette.recorded_at or ""))
    return Replay(provider, path, transport, http, setup)


def cassette_usage(provider: str, cassette: Cassette | None = None) -> list[TokenCounts]:
    """Token counts per interaction, read straight from the response bodies."""
    cassette = cassette or load_cassette(provider)
    out = []
    for interaction in cassette.interactions:
        assert interaction.response is not None
        assert isinstance(interaction.response.body, dict)
        out.append(_usage(provider, interaction.response.body))
    return out


def _usage(provider: str, body: dict[str, Any]) -> TokenCounts:
    if provider == "anthropic":  # Messages API Usage
        u = body["usage"]
        split = u.get("cache_creation") or {}
        return TokenCounts(
            input=u["input_tokens"],
            cache_read=u.get("cache_read_input_tokens") or 0,
            cache_write=split.get("ephemeral_5m_input_tokens", 0),
            cache_write_long=split.get("ephemeral_1h_input_tokens", 0),
            output=u["output_tokens"],
            reasoning=(u.get("output_tokens_details") or {}).get("thinking_tokens", 0),
        )
    if provider == "gemini":  # usageMetadata: candidates exclude thoughts
        u = body["usageMetadata"]
        cached = u.get("cachedContentTokenCount", 0)
        thoughts = u.get("thoughtsTokenCount", 0)
        return TokenCounts(
            input=u["promptTokenCount"] - cached,
            cache_read=cached,
            output=u.get("candidatesTokenCount", 0) + thoughts,
            reasoning=thoughts,
        )
    # Chat Completions (OpenAI, Ollama): prompt_tokens include cached tokens
    u = body["usage"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return TokenCounts(
        input=u["prompt_tokens"] - cached,
        cache_read=cached,
        output=u["completion_tokens"],
        reasoning=reasoning,
    )


# --------------------------------------------------------------- a fake Ollama endpoint


def ollama_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "index": 0,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def ollama_completion(
    *,
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    finish: str | None = None,
    prompt_tokens: int = 400,
    completion_tokens: int = 40,
) -> dict[str, Any]:
    """A chat.completion body in the shape the bundled live Ollama recording shows."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1795633368,
        "model": "qwen3:8b",
        "system_fingerprint": "fp_ollama",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish or ("tool_calls" if tool_calls else "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    }


LOOKUPS = ollama_completion(
    tool_calls=[
        ollama_call("call_a", "lookup_item", {"sku": "A-100"}),
        ollama_call("call_b", "lookup_item", {"sku": "B-200"}),
    ]
)
CONVERT = ollama_completion(
    tool_calls=[
        ollama_call("call_c", "convert_units", {"value": 4.0, "from_unit": "kg", "to_unit": "lb"})
    ]
)


@dataclass
class FakeOllama:
    """Answers each request with the next body; records the request bodies. A response
    may be the string ``"cancel"``: the call then cancels ``cancel_target`` (Ctrl-C)."""

    responses: list[Any]
    requests: list[dict[str, Any]] = field(default_factory=list)
    cancel_target: asyncio.Task[Any] | None = None

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        body = self.responses[len(self.requests) - 1]
        if body == "cancel":
            assert self.cancel_target is not None
            self.cancel_target.cancel()
            await asyncio.sleep(1)  # cancelled here
        return httpx2.Response(200, json=body)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))
