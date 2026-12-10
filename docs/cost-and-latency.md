# Cost and latency per finished short

Source: `evals/reports/latency-finished-runs-2026-11-27.md` (and `.json`), computed by
`evals/latency.py` from the event logs and ledgers of 6 finished shorts. Regenerate it with:

```
uv run python -m evals.run latency          # the committed archive, evals/datasets/finished-runs
uv run python -m evals.run latency --runs runs/ [DIR ...]   # other run folders
```

The first form (the same as `--runs evals/datasets/finished-runs`) rewrites the committed
report; any other folder writes `latency-run-folders-<date>.md` and never overwrites it.
The report is also gathered into the results table (`evals/results/stage-cheap.md`).

## What was measured

All 6 runs are `showrunner run --provider ollama` on this machine (qwen3:8b on Ollama, local
FLUX.2 klein 4B, Kokoro, ACE-Step 1.5, ffmpeg; RTX 4060 Laptop 8 GB), 2026-11-27, first
pass only. 1 run was in `runs/` and 5 in build scratch folders that a cleanup will remove;
their event logs and ledgers (not the videos) are copied to `evals/datasets/finished-runs/`
(`uv run python -m evals.latency archive DEST DIR ...`, a `finished.json` in place of each
mp4). 7 runs on the offline test model were found and left out (fictional prices, fake
media).

| | p50 | p95 (= the slowest of 6) |
|---|---|---|
| machine time per short (no human waits) | 292.5 s | 514.7 s |
| of which keyframes | 145.9 s | 232.8 s |
| of which audio (narration + music) | 11.5 s | 262.6 s |
| dollars per short (ledger) | $0.0000 | $0.0000 |
| LLM calls per short | 23 | 29 |
| LLM tokens per short, input / output | 14,805 / 3,362 | 16,459 / 4,423 |

- Stage times leave the human's waits out (the interview's answer time, the time at each
  approval); these are listed apart in the report. All 6 runs answered the interview and
  the approvals from a pipe, so their human waits are under 3 s.
- The cost is $0 because every model ran locally. It is the ledger's number, not an
  estimate: the ledger prices every call, and a local model is priced free in
  `kit/llm/prices.yaml` (electricity is not modelled).
- The times start at the run's first event (the first interview call): the process
  start-up before it (loading the retriever and the corpus index) is not in them, about
  10 s on the run [pipeline.md](pipeline.md) timed by the clock (most likely
  run-cad5042fb0074bb6: 5 min 7 s there, 297.6 s here).
- The slowest run, run-5f8682ab990b4a4a (514.7 s), is the one whose music job failed with
  CUDA out of memory and was retried (its event log); its audio stage took 262.6 s, the
  other runs' 11.2-12.9 s. See [FAILURES.md](FAILURES.md).
- p95 of 6 runs is the slowest run (nearest rank). Per-stage p50s come from different
  runs, so they do not add up to the whole short's p50.
- Input tokens count every prompt token: 31,231 of the 89,785 input tokens of the 6 runs
  were reported by Ollama as read from its prompt cache. Interview calls per run range from
  3 to 15 (a request that already says most of the brief needs fewer questions).

## PROJECTION, not a measurement: the same token counts at hosted prices

No hosted model has run this pipeline to a finished short; three cheap
hosted models ran only the matrix's 13 cases each ([evals.md](evals.md#cross-provider-matrix)),
whose dollars are not per short. The report's projection table
prices each of these runs' LLM calls, with the local model's token counts, at the
standard prices of the hosted chat models in `kit/llm/prices.yaml` (checked 2026-11-25),
call by call, every input token at the uncached rate:

| model | $ per 1M input / output | projected LLM $ per short, p50 | p95 |
|---|---|---|---|
| anthropic/claude-haiku-5-5 | $0.10 / $0.50 | $0.0032 | $0.0038 |
| openai/gpt-6-luna | $0.10 / $0.50 | $0.0032 | $0.0038 |
| gemini/gemini-3.1-flash-lite | $0.25 / $1.50 | $0.0087 | $0.0107 |
| gemini/gemini-3.5-flash-lite | $0.30 / $2.50 | $0.0128 | $0.0159 |
| anthropic/claude-sonnet-5-5 | $2 / $10 | $0.0631 | $0.0765 |
| openai/gpt-6-sol, gpt-6.2-sol | $2 / $10 | $0.0631 | $0.0765 |

Why this is not what a hosted run would cost:

- **Token counts are qwen3:8b's**, by its own tokenizer. A hosted model tokenizes the same
  text differently and writes answers of other lengths.
- **The number of calls would differ.** Interview questions, writer/critic rounds,
  storyboard continuity rounds and structured-output repairs all depend on the model's
  answers.
- **Media is left out.** The price table has no hosted image, video, speech or music
  prices; every media job here ran locally at $0. The plan's estimate of $0.50-1.50 per
  30-second short assumed hosted image-to-video (about $0.005-0.025 per second in the
  plan's model table); no hosted video model is wired (clips are animated stills).
- **No caching** is assumed, and no batch discount.

What it does say: at these token counts, the LLM part of a short is a few tenths of a cent
on the cheap tier and a few cents on the writing tier, far under the run's default dollar
ceiling (`--max-dollars`, $2.00), which the kit enforces from the ledger before every call.
