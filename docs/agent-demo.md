# Run the agent demo

One small tool-using agent (`examples/agent_demo.py`: a catalogue lookup and a unit
converter; the answer is 8.82 lb) runs unchanged on every provider and prints the answer,
the tool calls, the typed stop reason and a cost/latency summary from the ledger.

```
uv run showrunner providers                              # defaults, API keys, prices
uv run showrunner agent-demo --provider ollama           # LIVE, local Ollama (qwen3:8b), $0
uv run showrunner agent-demo --provider ollama --stream  # same, streaming the text
```

Ollama must be serving `qwen3:8b` at `http://127.0.0.1:11434` (override with
`--base-url` or `SHOWRUNNER_OLLAMA_URL`). Small local models are non-deterministic: a run
can end with `max_tokens` (it thought past its output budget; raise it with
`--max-output-tokens N`, applied the same way to every provider) or skip a tool and do the
arithmetic itself; the CLI reports that with the stop reason, a failed `Check:` line and a
non-zero exit code. Measured: with the adapter's earlier 1,024-token default about one
live run in four stopped on `max_tokens` (4 of 16); with today's 2,048-token default, 2 of
6 runs stopped instead on the adapter's context guard (replayed reasoning plus the reserved
output no longer fit the 4,096-token window; a lower `--max-output-tokens` trades one
failure for the other).

**Replays (no network, no keys).** `--replay` answers from the bundled cassette in
`tests/integration/fixtures/agent_demo/` (part of the repository checkout, not of an
installed package; elsewhere pass `--cassette PATH`) and says so at the top of the output:

```
uv run showrunner agent-demo --provider anthropic --replay
uv run showrunner agent-demo --provider gemini --replay
uv run showrunner agent-demo --provider openai --replay
uv run showrunner agent-demo --provider ollama --replay
```

The Anthropic, Gemini and OpenAI cassettes are **written by hand from the providers' API
documentation** (`source: authored-from-docs`): no API keys existed, so these runs have
never touched the real APIs and prove only that our stack handles the documented wire
format. The Ollama cassette is a live recording (`source: recorded`).

**Live hosted runs** (real money, a fraction of a cent; `--max-dollars` caps each run,
default $0.05):

```
ANTHROPIC_API_KEY=... uv run showrunner agent-demo --provider anthropic
GEMINI_API_KEY=...    uv run showrunner agent-demo --provider gemini
OPENAI_API_KEY=...    uv run showrunner agent-demo --provider openai
```

Options: `--model ID`, `--task TEXT`, `--stream`, `--max-dollars X`,
`--max-output-tokens N`, `--ledger PATH` (append the run's priced calls to a JSONL ledger;
the summary shows this run only). Exit codes: 0 completed and the demo's check passed, 2
configuration error (e.g. a missing key), 3 budget stop, 4 other stop (e.g. `max_tokens`)
or model error, 5 replay mismatch (a request differed, or a completed run left recorded
calls unplayed), 6 completed but the check failed (wrong number or a missing tool call),
130 interrupted (Ctrl-C; the cost of the calls already made is printed first).
`showrunner providers` also lists the client-side requests-per-minute caps: conservative
guesses, not the providers' published limits.

**Re-record a cassette with a real key** (replaces the hand-authored one; it is saved
only if the run looks up both items, converts kg to lb and answers 8.82):

```
ANTHROPIC_API_KEY=... uv run showrunner agent-demo --provider anthropic --record
uv run pytest tests/integration -q    # the replays now use the live recording
```

The tests read each cassette's own `source`, turns and token counts, so a live
re-recording keeps them green (`test_suite_survives_a_live_rerecord` simulates one).

**Tests.** `uv run pytest tests/integration` replays all four cassettes through the real
stack (the terminal summary lists which ones were hand-authored). Live versions, opt-in:

```
SHOWRUNNER_LIVE_OLLAMA=1 uv run pytest tests/integration/live -v -s
SHOWRUNNER_LIVE_HOSTED=1 ANTHROPIC_API_KEY=... GEMINI_API_KEY=... OPENAI_API_KEY=... \
    uv run pytest tests/integration/live -v -s
```
