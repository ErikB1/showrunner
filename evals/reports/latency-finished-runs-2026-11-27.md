# Cost and latency per finished short

- **date**: 2026-11-27 22:12 UTC
- **runs searched**: evals/datasets/finished-runs
- **finished shorts**: 6 on real models, 0 offline (left out)
- **code**: sha256:cc651dbd205e over evals/latency.py

## Seconds per stage, per finished short (first pass)

Denominator: 6 finished shorts on real models (0 offline test-model runs left out). Stage times leave out the human's waits (below); p95 is by nearest rank, so with fewer than 20 runs it is the slowest run.

| stage | runs | p50 s | p95 s |
|---|---|---|---|
| interview | 6 | 10.9 | 17.6 |
| research | 6 | 1.5 | 1.6 |
| plot | 6 | 3.7 | 4.5 |
| script | 6 | 25.9 | 45.3 |
| storyboard | 6 | 42.6 | 58.1 |
| keyframes | 6 | 145.9 | 232.8 |
| audio | 6 | 11.5 | 262.6 |
| clips | 6 | 9.5 | 9.8 |
| assemble | 6 | 5.6 | 6.2 |
| machine time (no human waits) | 6 | 292.5 | 514.7 |
| wall time (with human waits) | 6 | 296.5 | 516.0 |

## Human waits (not in the machine time)

| wait | runs | p50 s | p95 s |
|---|---|---|---|
| interview answers | 6 | 0.2 | 2.1 |
| script approval | 6 | 0.0 | 0.4 |
| storyboard approval | 6 | 0.1 | 0.5 |

## Cost per finished short

The ledger's dollars for the first pass: LLM calls and media jobs.

| metric | runs | p50 | p95 |
|---|---|---|---|
| dollars per short (ledger) | 6 | $0.0000 | $0.0000 |

## LLM tokens per stage, per finished short (first pass)

From the ledger: every pass-1 LLM call, by the stage label it carries. Input counts every prompt token: uncached plus what Ollama reported as read from its prompt cache (shown apart); output includes reasoning. These are the local model's (qwen3:8b on Ollama) token counts, by its own tokenizer. Percentiles by nearest rank, of 6 runs; a stage's p50 and the whole short's p50 can come from different runs, so the stage rows do not add up to the whole-short row.

| stage | runs | calls p50 | input p50 | input p95 | output p50 | output p95 | input, all runs | of which cache read | output, all runs |
|---|---|---|---|---|---|---|---|---|---|
| interview | 6 | 7 | 2,044 | 3,991 | 280 | 502 | 13,331 | 6,434 | 1,870 |
| plot | 6 | 1 | 1,023 | 1,161 | 138 | 162 | 6,306 | 24 | 845 |
| script | 6 | 3 | 4,995 | 6,792 | 978 | 1,871 | 33,641 | 14,090 | 7,221 |
| storyboard | 6 | 7 | 4,908 | 6,346 | 1,786 | 2,378 | 31,096 | 10,561 | 11,767 |
| keyframes | 6 | 2 | 339 | 2,768 | 16 | 287 | 5,411 | 122 | 516 |
| whole short | 6 | 23 | 14,805 | 16,459 | 3,362 | 4,423 | 89,785 | 31,231 | 22,219 |

## PROJECTION, not a measurement: these token counts at hosted prices

What the LLM calls of these runs would cost if each call, with the same input and output token counts, had been billed by a hosted chat model of kit/llm/prices.yaml (standard tier, prices in effect on the report date; every input token at the uncached rate, the cache reads Ollama reported included, since a hosted cache would need its own hints and would hit differently). No hosted model ran: a hosted model tokenizes differently, writes answers of other lengths and would need other numbers of calls (interview questions, writer/critic rounds, continuity rounds, repairs), so the real cost can be well above or below this. Media is left out: the price table has no hosted image, video, speech or music prices (every media job here ran locally at $0).

| model | $ per 1M input / output | price effective from | LLM $ per short p50 | LLM $ per short p95 | LLM $, all 6 runs |
|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | $0.10 / $0.50 | 2026-10-07 (checked 2026-11-25) | $0.0032 | $0.0038 | $0.0201 |
| anthropic/claude-sonnet-5-5 | $2 / $10 | 2026-09-28 (checked 2026-11-25) | $0.0631 | $0.0765 | $0.4018 |
| gemini/gemini-3.5-flash-lite | $0.30 / $2.50 | 2026-07-21 (checked 2026-11-25) | $0.0128 | $0.0159 | $0.0825 |
| gemini/gemini-3.1-flash-lite | $0.25 / $1.50 | 2026-05-07 (checked 2026-11-25) | $0.0087 | $0.0107 | $0.0558 |
| openai/gpt-6.2-sol | $2 / $10 | 2026-11-17 (checked 2026-11-25) | $0.0631 | $0.0765 | $0.4018 |
| openai/gpt-6-sol | $2 / $10 | 2026-09-22 (checked 2026-11-25) | $0.0631 | $0.0765 | $0.4018 |
| openai/gpt-6-luna | $0.10 / $0.50 | 2026-09-22 (checked 2026-11-25) | $0.0032 | $0.0038 | $0.0201 |

## Runs counted

| run | LLM | machine s | wall s | dollars | LLM calls | LLM tokens in / out | media jobs | folder |
|---|---|---|---|---|---|---|---|---|
| run-45296206883b468d | ollama/qwen3:8b | 282.8 | 286.7 | $0.0000 | 24 | 16,138 / 4,423 | 29 | evals/datasets/finished-runs/check-c-live/runs |
| run-7cbe4599c916427f | ollama/qwen3:8b | 248.5 | 250.4 | $0.0000 | 29 | 16,459 / 3,820 | 26 | evals/datasets/finished-runs/repo/runs |
| run-5f8682ab990b4a4a | ollama/qwen3:8b | 514.7 | 516.0 | $0.0000 | 17 | 15,345 / 4,082 | 26 | evals/datasets/finished-runs/batch-c-live1/runs |
| run-cad5042fb0074bb6 | ollama/qwen3:8b | 296.4 | 297.6 | $0.0000 | 16 | 12,358 / 3,181 | 30 | evals/datasets/finished-runs/batch-c-live2/runs |
| run-1b09a1743ca340fc | ollama/qwen3:8b | 339.6 | 341.2 | $0.0000 | 23 | 14,680 / 3,362 | 36 | evals/datasets/finished-runs/batch-c2-live/runs |
| run-dddb82917a65481f | ollama/qwen3:8b | 292.5 | 296.5 | $0.0000 | 25 | 14,805 / 3,351 | 30 | evals/datasets/finished-runs/batch-d-live/runs |

## Notes

- Times start at the run's first event (the first interview call) and end at its last (the assembly), so process start-up before the first model call (loading the retriever and the corpus index; about 10 s on one run timed by the clock) is not counted; the model loads that happen between stages are.
- A revise at a gate puts the human's time at that revise inside the script or storyboard stage time (logs before 2026-11-27 do not mark gate decisions).
