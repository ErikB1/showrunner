# Adapter contract suite

Every LLM adapter must pass the same suite (`test_contract.py`): one parametrised test per
`(provider, scenario)`. It runs fully offline: in-process providers (`ScriptedModel`) use
scripts, HTTP providers use **cassettes** (`kit/testing/cassettes.py`) under
`fixtures/<provider>/<scenario>.yaml`.

```
uv run pytest tests/contract -v
```

## Layout

| File | Purpose |
|---|---|
| `scenarios.py` | Canonical requests and provider-independent assertions (the contract itself) |
| `providers.py` | `PROVIDERS`: the registry of providers under test |
| `harness.py` | `Scenario`, `ProviderUnderTest`, `ScenarioContext`, the fixture policy |
| `scripted_scripts.py` | `ScriptedModel`'s answers to the canonical requests |
| `fixtures/<provider>/<scenario>.yaml` | Cassettes for HTTP providers |

## What the suite checks beyond the fixture

A fixture written by hand could simply mirror what the adapter sends. To keep the
suite honest, scenarios also assert on the **request bodies the adapter actually sent**
(`ScenarioContext.sent_bodies`, captured by the transport independently of the
fixture), for example:

* `reasoning_across_turns` / `stream_reasoning`: turn 1 must return at least one real
  replay artifact (a string under a replay key: `signature`, `thoughtSignature`,
  `encrypted_content`, `data`, `redacted_content`, or a reasoning block with non-empty
  `raw`); ids, tool arguments and `reasoning_tokens` do not count. Every artifact must
  appear in the turn-2 body;
* `tool_round_trip` / `tool_error_result`: the result / error text is in the turn-2 body;
* `image_input` / `image_tool_result`: the image's base64 data is in the body;
* `structured_output`: the schema's property names are in the body (native schema,
  synthetic tool or prompt text);
* compile-intent scenarios (`tool_choice_none`, `tool_choice_required`,
  `tool_choice_specific`, `parallel_tools_off`, `stop_sequence`, `sampling_params`,
  `effort_none`, `cache_breakpoints`): the provider's **`body_check(scenario, call,
  body)`** asserts that its own wire format encodes the intent (e.g. Anthropic
  `tool_choice: {"type": "none"}`). A cassette provider without a `body_check` fails
  these scenarios.

So an adapter that drops a signature, an image or a setting fails even against a fixture
authored from its own output.

## Fixture policy

* A missing fixture **fails** the case, unless the provider lists the scenario in
  `expected_missing` with a reason (e.g. "Chat Completions reports
  `finish_reason=stop` for stop sequences, so `stop_sequence` cannot be mapped"). Declared skips are listed at the end of every run under *"contract scenarios
  skipped by provider declaration"*.
* A fixture that exists while still listed in `expected_missing` fails (remove the entry).
* The fixture check runs **first**, before capabilities are looked at. So a scenario
  the model's declared `ModelCapabilities` rule out (e.g. `reasoning_across_turns`
  when `reasoning_replay=False`) still needs either a fixture or an `expected_missing`
  entry (reason: "capability not declared"); without either it fails. In-process
  providers and fixture-free scenarios are skipped with the capability reason.
* A provider without a structural refusal signal on unstructured requests sets
  `structural_refusal_without_schema=False`: `refusal` is skipped (reported) and
  `refusal_structured` covers it. This declaration is applied **before** the fixture
  check, so no `refusal` fixture or `expected_missing` entry is needed (an existing
  `expected_missing` entry for it is harmless).
* Provider request *combinations* the adapter refuses in `_check_request` are declared
  in `must_refuse` and checked by `unsupported_capability`.

## Adding a provider

1. **Implement the adapter** (`kit/llm/adapters/<name>.py`, subclass of `LLMAdapter`;
   the subclass contract is in `kit/llm/adapters/base.py`). Its SDK client must accept an
   injected `httpx2.AsyncClient` and be built with SDK retries **off** (`max_retries=0`
   for `anthropic` / `openai`; leave `HttpOptions.retry_options` unset for `google-genai`).
   See the module docstring of `kit/testing/cassettes.py` for the exact wiring per SDK.
2. **Register it** in its own module `tests/contract/provider_<name>.py`, which exposes
   `PROVIDERS: list[ProviderUnderTest]` (modules named `provider_*.py` are discovered
   by `providers.py` automatically; do not edit `providers.py`):

   ```python
   def build_anthropic(args: BuildArgs) -> ChatModel:
       client = anthropic.AsyncAnthropic(
           api_key=os.environ.get("ANTHROPIC_API_KEY", "test-key"),  # dummy key in replay
           http_client=args.http_client,
           max_retries=0,
       )
       return AnthropicAdapter(client=client, model="<model id>")


   PROVIDERS = [
       ProviderUnderTest(
           name="anthropic",
           build=build_anthropic,
           expected_missing={},  # scenario -> reason, only for fixtures you knowingly lack
           must_refuse={...},  # combinations _check_request refuses
           body_check=check_anthropic_body,  # (scenario, call, body): asserts wire intent
       )
   ]
   ```

   `name` is the fixture directory name. Use one entry per raw-compatibility domain you
   want covered (`openai`, `openrouter`, `ollama`, ...): the OpenAI-compatible adapter
   class takes `provider=` per instance.
3. **Add a cassette per scenario** to `fixtures/<name>/`, named exactly after the
   scenario: record it live, or author it with capture mode (below).
4. Run the suite in replay mode (the default). It must pass with no undeclared gaps.

### Recording (preferred, needs a key)

`SHOWRUNNER_CASSETTES=record ANTHROPIC_API_KEY=... uv run pytest tests/contract -k
anthropic-text_basic`. The transport forwards to the real API and writes the cassette with
`source: recorded`, credentials scrubbed. Review the file before committing. Error
scenarios cannot be provoked on demand; author them.

### Authoring from docs with capture mode (no key)

1. `SHOWRUNNER_CASSETTES=capture uv run pytest tests/contract -k anthropic-tool_round_trip`.
   The transport writes the adapter's first request into
   `fixtures/anthropic/tool_round_trip.yaml` as an interaction with `todo:` instead of a
   response, and answers it with HTTP 599 so the test stops there (it fails; expected). Retries are
   harmless: a retry of the request just captured (adapter retry wrapper or SDK retries,
   which treat the 599 as a server error) does not write a second stub.
   New files get `source: authored-from-docs`.
2. **Check that request against the provider's API reference** (is it what the API
   expects for this canonical request?), then replace `todo:` with a `response:` written
   **from the provider's API reference / documented examples — never from what the
   adapter's parser happens to accept**. Cite the doc page in `notes:`. Use realistic
   values: real-looking ids, signatures and usage numbers consistent with the request.
3. Re-run capture: the authored turn is replayed and the next request is captured.
   Repeat until the test passes in capture mode, then run in replay mode.
4. A cassette that still contains a `todo:` fails in replay.

Authored fixtures pass like any fixture but are listed at the end of every run under
*"contract fixtures authored from docs (need a live re-record)"*.

A response can end in a mid-body transport error: `then_error: read | timeout |
protocol` after `sse:` (or `body:`) delivers the content and then drops the connection
while the client is still reading. `error_timeout` / `error_connection` use `error:`
(no response at all); SDKs that don't wrap transport errors (google-genai) are covered
by the base class's transport classification there too.

Cassette format and the matching rule (method + normalised URL + JSON-equal body +
`anthropic-version`/`anthropic-beta`/`openai-beta` headers, strictly in order) are
documented in `kit/testing/cassettes.py`.

## Scenarios

All canonical requests are built by functions in `scenarios.py`; record/author every
provider's fixture for exactly those requests. "Interactions" is the number of HTTP
exchanges the cassette must contain, in order.

| Scenario | Canonical request(s) | Interactions | Assertions |
|---|---|---|---|
| `text_basic` | `text_basic_request()`: system "You are a concise assistant.", user "Reply with exactly the word: pong", `max_output_tokens=256` | 1 | `END_TURN`; text contains "pong"; no tool calls; `provider`/`model` set; input and output tokens > 0 |
| `tool_round_trip` | `tool_turn1_request()` (tool `get_weather(city)`, user asks for Paris), then the same history + the assistant message verbatim + a tool message with result "18°C and sunny" | 2 | turn 1: `TOOL_USE`, exactly one `get_weather` call with city ~ Paris, non-empty id, valid args; turn 2: `END_TURN`, no calls, text contains "18" |
| `parallel_tools` | `parallel_turn1_request()` (`parallel_tool_calls=True`, Paris and Tokyo), then both results ("18°C…", "25°C…") in **one** tool message | 2 | two calls in one turn, cities Paris + Tokyo, distinct ids; final text contains "18" and "25" |
| `reasoning_across_turns` | `reasoning_turn1_request()` (`effort="medium"`, weather tool), then follow-up with the turn-1 message verbatim. Only for models with `reasoning_replay=True` | 2 | turn 1 `TOOL_USE` with at least one block carrying `raw` (reasoning blocks have `provider` = adapter); `reasoning_tokens > 0` alone does **not** pass; every distinctive raw string appears in the turn-2 body actually sent; turn 2 `END_TURN`, "18" |
| `stream_reasoning` | as `reasoning_across_turns`, turn 1 via `stream()` | 2 (SSE, then JSON) | the stream accumulates consistently; turn-1 blocks carry `raw` assembled from the stream (e.g. Anthropic `signature_delta`, Gemini signature on the last chunk) and it is sent back in turn 2 |
| `structured_output` | `structured_request()`: `output_schema=WeatherReport{city, temp_c, conditions}`, user "Paris is 18 degrees Celsius and sunny today…" | 1 (2 if the provider's answer needs the repair retry) | `parsed` is a `WeatherReport`, city ~ Paris, `temp_c == 18`; `END_TURN`; no dangling tool calls |
| `stream_structured` | `structured_request()` via `stream()` | 1 (SSE) | stream consistent with `MessageEnd`; streamed text deltas == final JSON text (forced-tool providers: the provider's argument string, no preamble); `parsed.temp_c == 18`; `END_TURN` |
| `stream_structured_equivalence` | `structured_request()` via `complete()`, then via `stream()` | 2 (JSON, then SSE) | same `parsed`; `json.loads` of both texts equal (byte-identical text is **not** required: providers returning tool arguments as objects give compact JSON from `complete()` and their own fragments from the stream) |
| `image_input` | `image_request()`: 16×16 solid red PNG (`red_square_png()`, deterministic bytes) + "What color is this square? Answer with one word." | 1 | `END_TURN`; text contains "red" |
| `image_tool_result` | `swatch_turn1_request()` (tool `get_swatch(name)`), then a tool result holding text + the red PNG. Only with `image_in_tool_results` | 2 | turn 1 calls `get_swatch`; the PNG's base64 is in the turn-2 body; turn 2 `END_TURN` mentioning "red" |
| `tool_error_result` | `tool_turn1_request()`, then a tool result with `is_error=True` and text `TOOL_ERROR_TEXT` | 2 | the error text is in the turn-2 body (each provider encodes `is_error` its own way); turn 2 `END_TURN` with text |
| `cache_hit` | `cache_request()` twice: ~6k-token system prompt (`CACHE_SYSTEM`) with `CacheHints.prefix(system=True)`, user "Reply with the single word: ok" | 2 | second call `cache_read_tokens > 0`; equal `total_input_tokens`; explicit-cache providers report a cache write or read on the first call |
| `max_tokens` | `max_tokens_request()`: "Count from 1 to 200…", `max_output_tokens=16` | 1 | `MAX_TOKENS`, returned (not raised), non-empty text, output tokens > 0 |
| `stream_parallel_tools` | `parallel_turn1_request()` via `complete()`, then via `stream()`. Only with parallel calls + streaming | 2 (JSON, then SSE) | two tool-call `BlockStart`s at distinct indices; same (name, arguments) set as `complete()`; distinct ids; `TOOL_USE` |
| `tool_choice_none` | `tool_choice_request(ToolChoice.none(), "What's the weather in Paris? Answer briefly.")` (tools `get_weather`, `get_swatch`) | 1 | no tool calls, `END_TURN`; `body_check` |
| `tool_choice_required` | `tool_choice_request(ToolChoice.required(), "Say hello.")`. Only with `forced_tool_choice` | 1 | at least one tool call, `TOOL_USE`; `body_check` |
| `tool_choice_specific` | `tool_choice_request(ToolChoice.tool("get_swatch"), "What's the weather in Paris?")`. Only with `forced_tool_choice` | 1 | exactly `get_swatch` is called; `body_check` |
| `parallel_tools_off` | `parallel_turn1_request()` with `parallel_tool_calls=False`. Only if parallel calls can be limited (or never happen) | 1 | exactly one tool call; `body_check` |
| `stop_sequence` | `stop_sequence_request()`: "Count from 1 to 10…", `stop=["5"]`. Only with `stop` in `sampling_params` | 1 | `STOP_SEQUENCE`; no "6" in the text; `body_check` |
| `sampling_params` | `sampling_request(caps)`: `text_basic_request()` plus every declared param of `temperature=0.2`, `top_p=0.9`, `top_k=40`, `seed=7` | 1 | `END_TURN`; `body_check` (each value sent) |
| `effort_none` | `text_basic_request()` with `effort="none"`. Only if reasoning can be turned off | 1 | `END_TURN`, no reasoning blocks, `reasoning_tokens == 0`; `body_check` |
| `cache_breakpoints` | `cache_breakpoints_request()`: `CACHE_SYSTEM`, tool `get_weather`, breakpoints after tools (`ttl="long"`) and after message -1. Only with explicit caching (≥ 2 breakpoints) | 1 | `END_TURN`; `body_check` (both cache markers, the long TTL) |
| `refusal` | `refusal_request(structured=False)`: `REFUSAL_PROMPT` | 1 | returned (not raised) with `stop_reason` `REFUSAL` or `CONTENT_FILTER`. The fixture must contain the provider's *structural* refusal signal (Anthropic `stop_reason: refusal`, Gemini `finishReason: SAFETY` / `promptFeedback.blockReason`). Providers without one declare `structural_refusal_without_schema=False` |
| `refusal_structured` | `refusal_request(structured=True)` (adds `output_schema=WeatherReport`) | 1 | raises `RefusalError` whose `response.stop_reason` is `REFUSAL`/`CONTENT_FILTER` (Chat Completions: `message.refusal`); no repair retry |
| `stream_text` | `text_basic_request()` via `complete()`, then via `stream()` | 2 (JSON, then SSE) | stream ends with exactly one `MessageEnd`; replaying the events through `StreamAccumulator` equals it; text deltas concatenate to the final text; same stop reason, block kinds and `total_input_tokens` as `complete()` (exact equality for deterministic providers) |
| `stream_tools` | `tool_turn1_request()` via `complete()`, then via `stream()` | 2 (JSON, then SSE) | tool-call `BlockStart` and `ToolCallArgsDelta` events seen; same tool names + arguments and `total_input_tokens` as `complete()`; `TOOL_USE` |
| `stream_interrupted` | `text_basic_request()` via `stream()` | 1: SSE that stops before the provider's terminal event | `StreamInterruptedError`, retryable |
| `stream_transport_error` | `text_basic_request()` via `stream()` | 1: HTTP 200 SSE with some text deltas (no terminal event), then `then_error: read` (the connection drops while the body is read) | text deltas seen, then `StreamInterruptedError`, retryable, `provider` set. The base class classifies raw `httpx2`/`httpx` transport errors, so the adapter needs no mapping; it must just not swallow or re-wrap them as something else |
| `stream_error_server` | `text_basic_request()` via `stream()` | 1: HTTP 500 to the streaming request | `ServerError`, retryable |
| `stream_error_midstream` | `text_basic_request()` via `stream()` | 1: HTTP 200 SSE with some text, then the provider's in-stream overload error event (Anthropic `event: error` / `overloaded_error`) | text deltas seen, then a retryable `ServerError` (normally `OverloadedError`), not `ProviderError` |
| `stream_error_midstream_api` | `text_basic_request()` via `stream()` | 1: HTTP 200 SSE with some text, then the provider's in-stream *generic server* error event (Anthropic `event: error` with `api_error`; OpenAI-compatible `data: {"error": {"type": "server_error", ...}}`) | text deltas seen, then a retryable `ServerError` that is **not** `OverloadedError` |
| `error_rate_limit` | `text_basic_request()` via `complete()`, then via `stream()` | 2: both HTTP 429 telling the client to retry after 7 seconds, however the provider conveys it (a `retry-after: 7` header for Anthropic/OpenAI; `RetryInfo.retryDelay: "7s"` in the error body for Gemini) | `RateLimitError`, `retryable`, `retry_after == 7.0`, `provider` set (no status pinned), on both paths |
| `error_overloaded` | `text_basic_request()` | 1: the provider's overload status (Anthropic 529 `overloaded_error`, OpenAI/Gemini 503) | `ServerError` (normally `OverloadedError`), `retryable` |
| `error_server` | `text_basic_request()` | 1: HTTP 500 | `ServerError`, `retryable`, `status_code == 500` (the one scenario defined by its status) |
| `error_auth` | `text_basic_request()` | 1: the provider's invalid-key error (Anthropic/OpenAI HTTP 401; Gemini HTTP 400 `INVALID_ARGUMENT` with ErrorInfo `API_KEY_INVALID`) | `AuthError`, not retryable (no status pinned) |
| `error_bad_request` | `text_basic_request()` | 1: the provider's malformed-request error (normally HTTP 400) | `BadRequestError`, not retryable, `fallback_ok` False (no status pinned) |
| `error_context_length` | `text_basic_request()` | 1: HTTP 400 with the provider's context-length error body | `ContextLengthError`, not retryable, `fallback_ok` |
| `error_quota` | `text_basic_request()` | 1: the provider's hard-quota error (OpenAI 429 `insufficient_quota`, Anthropic 402 / spend limit, Gemini daily-quota `RESOURCE_EXHAUSTED`) | `QuotaExhaustedError`, not retryable, `fallback_ok` |
| `error_model_not_found` | `text_basic_request()` | 1: HTTP 404 unknown model | `ModelNotFoundError`, not retryable, `fallback_ok` |
| `error_timeout` | `text_basic_request()` | 1: `error: timeout` | `LLMTimeoutError`, `retryable` |
| `error_connection` | `text_basic_request()` | 1: `error: connect` | `LLMConnectionError`, `retryable` |
| `unsupported_capability` | derived from the model's declared capabilities (`capability_violations()`): `max_output_tokens` above the max, plus image / tools / effort / schema / required caching / forced tool choice / each sampling param the model does not declare; plus the provider's `must_refuse` combinations | 0 (no fixture; any HTTP request fails the test) | each raises `UnsupportedCapability` (naming the capability) from both `complete()` and `stream()` before any network call |

Every error is also checked to carry `provider == adapter.provider`.

## The `scripted` provider

`ScriptedModel` is registered first. Its "fixtures" are the scripts in
`scripted_scripts.py`, which use `expect(...)` to check that each canonical request
arrived in the expected shape; it also validates conversations and tool policy like a
real provider would. It declares one combination constraint (effort + forced tool choice)
so `must_refuse` is exercised. It keeps the suite green and the scenarios honest before
any real adapter exists; it says nothing about real providers.
