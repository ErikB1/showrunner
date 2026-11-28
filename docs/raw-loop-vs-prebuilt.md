# Raw loop vs LangGraph prebuilt

The project writes its own agent loop (`kit/agents/loop.py`) on a LangGraph `StateGraph`
instead of using LangGraph's prebuilt ReAct agent (PLAN.md, "Two decisions that frame
everything"). This note compares the two on the same agent and the same scripted
scenarios, so the choice can be judged on evidence.

```
uv run python -m examples.raw_loop_vs_prebuilt            # the table below, offline, ~8 s
uv run pytest -q tests/integration/test_raw_loop_vs_prebuilt.py
```

**Versions:** langgraph 1.2.24, langgraph-prebuilt 1.1.3, langchain-core 1.8.4 (installed
with langgraph; the `langchain` package is not installed). In this version
`create_react_agent` is deprecated: it warns *"create_react_agent has been moved to
`langchain.agents`. Please update your import to `from langchain.agents import
create_agent`. Deprecated in LangGraph V1.0 to be removed in V2.0."* Its successor,
`langchain.agents.create_agent` with its middleware, is **not** evaluated here.

## Set-up

- **The same agent.** The agent demo (`examples/agent_demo.py`): a shop assistant with
  `lookup_item` and `convert_units`, the same system prompt and task, and the same tool
  function bodies on both sides (the kit tool's own async function, wrapped once as a
  LangChain `StructuredTool`; the kit's `ToolError` becomes LangChain's `ToolException`).
  An `order_item` tool that needs approval is added for the approval scenario.
- **The same model.** A scripted chat model on each side plays the same turns with the
  same token counts (300 in / 30 out per turn): `kit.testing.ScriptedModel` and a small
  LangChain `BaseChatModel` (`ScriptedChatModel`, whose `bind_tools` binds OpenAI-format
  schemas as provider integrations do). Unparsable tool arguments become
  `invalid_tool_calls`, built with langchain-core's own `parse_tool_call` /
  `make_invalid_tool_call`. No live model was run.
- **Three columns.** *kit*: `Agent` as the demo builds it (8-turn budget, cost ledger,
  the kit's retry wrapper). *prebuilt, defaults*: `create_react_agent(model, tools,
  prompt=...)` and nothing else (a checkpointer where the scenario pauses, since
  `interrupt()` needs one). *prebuilt, configured*: the documented knobs for each
  concern: `handle_tool_error=True` on the tools, the model chosen by a callable that
  returns `model.bind_tools(tools).with_retry(stop_after_attempt=3)`, and
  `recursion_limit=16` (two graph steps per allowed model turn). Both prebuilt columns
  count tokens with langchain-core's `UsageMetadataCallbackHandler`.

## Results (from the command above)

| scenario | kit | prebuilt, defaults | prebuilt, configured |
|---|---|---|---|
| happy path: two parallel lookups, a conversion, the answer | completed, 8.82 lb, 3 calls | answered, 3 calls | answered, 3 calls |
| malformed tool call: the conversion's arguments are broken JSON, the model would resend | the call gets an error result, the model resends, completed, 4 calls | **returned with an empty answer** after 2 calls: the invalid call is dropped and the graph ends | same as defaults |
| arguments fail the schema (`from_unit: "kilograms"`) | error result to the model, completed | error result to the model, answered | same |
| the tool raises (unknown SKU) | error result to the model, completed | **raised `ToolException`**, run lost | error result, answered |
| the provider returns 429 once | retried, completed | raised: the scripted model has no SDK under it (real LangChain integrations retry a 429 through their provider SDK by default; not run here) | retried, answered |
| loop: the same lookup every turn | stop `loop_detected` after 4 calls (one nudge) | no limit reached: the script's 200 turns all ran, 201 calls | a plain message "Sorry, need more steps to process this request." after 8 calls |
| step limit: a new conversion every turn | stop `max_turns` after 8 calls | 201 calls, as above | the same "Sorry" message after 8 calls |
| approval: the model orders an item | paused, approved, resumed, completed | paused (`interrupt()` in the tool), resumed with `Command(resume=...)`, answered | same |
| tokens / dollars | ledger: tokens and dollars per call (fictional price for the scripted model), checked against the dollar ceiling before each call | tokens from the callback; no prices, no ceiling | same |

Two more facts, both in the test file: passing `model.with_retry()` itself as the model
fails (`AttributeError: 'RunnableRetry' object has no attribute 'bind_tools'`), which is
why the configured column uses a model callable; and with an odd `recursion_limit` (17)
the endless run raises `GraphRecursionError` instead of ending on the "Sorry" message
(18). LangGraph's default `recursion_limit` is 10007 steps
(`langgraph/_internal/_config.py`), about 5,000 model turns; the scripted model gives up
after 200 so the command stays fast.

## What you write

- **Prebuilt:** the tools, `create_react_agent(...)`, and then one setting per concern
  from the table: tool error handling, a retrying model callable, a recursion limit, a
  usage callback, an `interrupt()` in each tool that needs approval, a checkpointer. In
  the example that is 91 lines (`_lc_tool`, `_lc_order_item`, `run_prebuilt`), about a
  third of them measuring the outcome for the table. Malformed tool calls, a typed stop reason, dollars and a dollar
  ceiling would each need more code (a `post_model_hook` or a custom graph, a pricing
  table); none of it is written here.
- **Kit:** the tools and `Agent(...)` (`examples/agent_demo.py`, 282 lines with its tools
  and its answer check). But the loop itself is ours to maintain: `kit/agents/` is 3,333
  lines and the whole kit 28,338 (`find kit -name '*.py' | xargs cat | wc -l`, docstrings
  and comments included), against about 3,700 lines of `langgraph/prebuilt` and 72,000
  of `langchain-core` that someone else maintains.

## What the prebuilt agent gives for free

The ReAct loop and its routing; parallel tool calls through `ToolNode`; argument
validation with the error sent back to the model (the schema scenario, the same as the
kit); `interrupt()` and checkpointers (the same LangGraph machinery the kit uses);
streaming (`stream_mode`, `astream_events`); `response_format` for structured output;
`pre_model_hook` / `post_model_hook` for history trimming or checks; a store; and
LangChain's provider integrations (none installed here, so not compared).

## What is missing or different

- **Malformed tool calls.** The prebuilt routing looks only at `tool_calls`, so a turn
  with only `invalid_tool_calls` ends the run with an empty answer and no error. The
  kit answers every call, also a broken one ("a turn never ends on unanswered tool calls",
  `kit/agents/loop.py`).
- **Stop reasons.** The kit ends every run with a typed `StopReason` (`completed`,
  `max_turns`, `loop_detected`, `budget_dollars`, `max_tokens`, `model_error`, ...). The
  prebuilt agent either returns state (a real answer and the "need more steps" message
  look the same to the caller) or raises.
- **Loop detection.** The kit detects repeated calls and cycles and nudges before it
  stops; the prebuilt agent has only the recursion limit, counted in graph steps.
- **Cost.** The kit's ledger prices every call at the adapter boundary with a dated price
  table and enforces per-run and per-stage ceilings on turns, tokens, dollars and time
  before each call. The prebuilt side reports tokens (`usage_metadata`); prices and
  ceilings are the caller's.
- **Retries.** The kit turns the provider SDKs' own retries off (`max_retries=0` in
  `kit/llm/adapters/anthropic.py` and `openai_compat.py`) and owns them: only errors
  classified as retryable, backoff with jitter, `retry-after` honoured, fallback routes
  and a circuit breaker (`kit/llm/retry.py`, `kit/llm/router.py`). On the LangChain side
  the provider integrations use the SDK's retries (the installed `openai` 3.59.0 and
  `anthropic` 2.14.0 SDKs default to `max_retries=2`; the LangChain integration packages
  are not installed, so this is documented behaviour, not run), and `with_retry`, if
  added, stacks on top and retries every `Exception` by default
  (`retry_if_exception_type=(Exception,)`). In the table the defaults column fails on a
  429 only because the scripted model has no SDK.
- **Approval.** Both pause and resume through LangGraph. The kit's approval is declared on
  the tool (`side_effect="irreversible"`), asked once per batch before anything runs, and
  its answer is validated and bound to the call's arguments and idempotency key. On the
  prebuilt side the `interrupt()` payload and the check of the answer are code you write
  in each tool.
- **Durability.** Both use LangGraph checkpointers. The kit adds in-flight markers so a
  side-effecting call runs at most once across a process kill, repair of dangling calls
  when a dead run is continued, and a run lease (tests in
  `tests/unit/agents/test_loop_durability.py`). Not exercised by the scenarios above.
- **Events.** The kit emits one typed event stream (`kit/runtime/events.py`) that the UI,
  the traces and the trajectory evals all read; the prebuilt agent offers LangGraph's
  stream modes and LangChain callbacks.

## Reading this fairly

Configured as its documentation describes, the prebuilt agent handles five of the eight
scenarios as well as the kit, in far less code. What it lacks is what this project needed
first: a provider-neutral message model (the reason in PLAN.md), typed stop reasons,
dollars and dollar ceilings, and handling of malformed tool calls, which small local
models produce. For an agent on LangChain's chat models without those needs, the prebuilt
agent (or its successor `create_agent`) is the cheaper choice. The comparison is on a
scripted model only; a live run on Ollama through a LangChain chat-model wrapper was not
done.
