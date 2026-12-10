# Evals: the results table and the CI gate

```
uv run showrunner eval --suite stage --tier cheap   # replay from cassettes: no model, $0, ~seconds
uv run showrunner gate                              # compare with the baseline; exit 1 on a regression
```

`showrunner eval --suite stage --tier cheap` runs the Layer-2 stage evals that need only a
language model (interview, script rubric + faithfulness, storyboard continuity) on a fixed,
versioned subset of the brief dataset (`evals/datasets/stage-subset.yaml`, `stage-cheap@v1`:
interview on all 21 cases, script on every second case by id (11), storyboard on those of
at most 20 s (4)) and writes the **results table**, `evals/results/stage-cheap.md` and
`.json` (`--out DIR` elsewhere): one row per metric with its denominator, the model, the
dataset and subset versions, every prompt version and the code hash; then the latest
committed report of each eval it does not run (retrieval, keyframes, the scorer
validation, the VLM judge, pairwise, security, the matrix and cost / latency; the judges
report once the labels exist), with its file and date; then what is not done yet and what it needs (hand labels, hosted API keys).

**Replay.** By default every model call is answered from the eval's cassette
(`evals/cassettes/stage-cheap/{interview,script,storyboard}.json`, recorded on Ollama
qwen3:8b): the real adapter, retry stack, ledger and stages run, over an HTTP transport that
never touches the network, so the same cassettes give the same table, byte for byte. The
script eval's retrieval is replayed as well (the passages each search returned when it was
recorded are kept in its cassette), so CI needs no embedding model, reranker or database.
A recorded call is matched by its whole request (the rendered prompt, the schema, the
settings), in any order (the storyboard's per-scene calls run concurrently).

**A changed prompt** cannot be answered from an old cassette. Each cassette records the
version (content hash) of every prompt its eval uses; the replay compares them with the
prompt files first and stops (exit 3) naming each changed prompt, its recorded and current
version, and the command that re-records that eval:

```
uv run --extra ml showrunner eval --suite stage --tier cheap --record --only script   # live, local model
uv run showrunner gate                                                                # new scores vs the baseline
```

`--record` without `--only` re-records every eval (about 14 minutes on qwen3:8b with
Ollama to itself before the research agent became the default; the script eval alone,
with the agent choosing each case's passages, now takes about 12; Ollama at `SHOWRUNNER_OLLAMA_URL` or 127.0.0.1:11434; the script eval
needs the `ml` extra and the Postgres index at `SHOWRUNNER_DATABASE_URL`); evals not named
by `--only` are replayed. The cassettes take 3.3 MB as JSON (interview 1.3 MB, script 1.9
MB, storyboard 0.2 MB; about 180 KB compressed, as git stores them).
A request missing from a cassette although no prompt changed (stage code, schemas, the
subset, the storyboard's input scripts), or recorded calls never requested, stop the
replay the same way. `--live --model provider[/model]` runs every eval live and records
nothing (the CI tag job).

**The gate and the baseline.** `evals/baseline/stage-cheap.json` holds every gated
metric's count, denominator and tolerance in cases. A replay reproduces it exactly, so the
tolerance is for re-recordings: the model samples, so an unchanged prompt re-recorded gives
somewhat different counts. Tolerance = `ceil(2 * sqrt(2 * n * p * (1 - p)))` cases with
`p = (k + 1) / (n + 2)` (two standard deviations of the difference of two binomial
samples; at least one case); a change by more than that is a regression (fails, printing
the metric, baseline -> now and the tolerance) or an improvement (reported). A metric
missing from the run, or a fixed denominator that changed, fails too. What it can detect
is set by the denominators: a drop of more than 3 of the 21 interview cases for a metric
near 100%, 7 for one near half; 3-4 of the 11 script cases; pooled counts are finer (10 of
168 brief fields, 7 of 102 questions, 9 of 44 first-draft code checks, 5 of the 12
storyboard scenes). A metric that could never fail at this size (its worst value is within
its tolerance) is not gated, and the table and the baseline say so: today the per-case
first-draft rate of the script eval (1/11) and both per-storyboard continuity rates (1/4,
2/4); storyboard continuity is gated only through the per-scene counts. Uncalibrated
critic scores and metrics true by construction are shown, not gated.

**The exit check, as it went (2026-11-28).** Bad change 1, the script writer's duration
rule removed from `studio/prompts/script/write.j2`: the replay stopped with the changed
prompt's versions and the re-record command; after re-recording, first drafts missing the
duration went from 2 to 6 of 11, first-draft code checks from 35/44 to 29/44 and "first
draft passed every code check" from 4/11 to 1/11, but the code check and the writer/critic feedback repaired the durations before a
script was offered (10/11 still fit), so every metric stayed inside its tolerance and the
**gate passed: not caught**. Bad change 2, chosen from the code before running (a missed
delegation is repaired by nothing), the interview's "client leaves it to you" instruction
removed from `studio/prompts/interview/extract.j2`: the model then marked ordinary answers
as delegated, brief fields fell from 157/168 to 136/168 and cases with all 8 fields from
10/21 to 2/21, and the **gate failed**. Both prompts and cassettes were restored and the
gate passes. A re-recording of interview and script with unchanged prompts moved no metric
by more than one case. Commands, prompt diffs and the gate's output for each step:
`evals/reports/gate-exit-check-2026-11-28.md`. After a real change
(not noise: re-record once more if in doubt), make it the baseline:

```
uv run showrunner gate --update-baseline    # from evals/results/stage-cheap.json
```

**CI** (`.github/workflows/ci.yml`): every push and pull request runs Layer 1 (lint, types,
the unit and contract tests) and the `eval-gate` job (the replay above, then the gate);
tags run the suite live on Claude Haiku 5.5 (`eval-live`, needs the `ANTHROPIC_API_KEY`
secret; skipped with a warning without it). The `test` and `eval-gate` jobs pass on GitHub;
the tag-only `eval-live` job has never run (no API key secret yet).

## Datasets and the other stage evals (live)

The brief dataset (`evals/datasets/briefs.yaml`) is `interview-briefs@v2`: 21 cases, none
longer than 60 seconds. The reports in `evals/reports/` stamped v1 ran on its 30 cases,
nine of them videos of 90 to 180 seconds (the earlier limit), removed in v2.

Storyboard eval: `uv run python -m evals.run storyboard --model ollama/qwen3:8b` runs the
storyboard stage on each brief's approved script from the script eval report and writes
`evals/reports/storyboard-*.md` (continuity pass rate before and after the validator's
feedback, rounds, shots per storyboard, duration fit, the largest prompt per call kind).

Keyframes eval: `uv run --extra media python -m evals.run keyframes --model ollama/qwen3:8b
--max-seconds 60 --per-duration 1` (media extra, GPU) runs the keyframes stage on each chosen brief's
storyboard from the storyboard eval report (`--max-seconds S`: briefs of at most S
seconds; `--per-duration K`: the first K cases of each brief length; `--limit N`), all
cases in lockstep by phase, and writes `evals/reports/keyframes-*.md` (gate pass rate
per shot before and after the retries, first-attempt failures a revision fixed, which
checks failed, scores of the accepted keyframes, seconds per image, the cases left out
and why). `--compare REPORT.json` adds a table of the same numbers from an earlier run.
`uv run --extra media python -m evals.run scoring` runs the scorer validation
(`evals/scoring.py`, GPU). The retrieval eval, `uv run --extra ml python -m evals.run
retrieval`, needs the `ml` extra and the Postgres index.

Research eval: `uv run --extra ml python -m evals.run research --model ollama/qwen3:8b`
(`ml` extra, the Postgres index; about 12 minutes; the retrieval models run on the CPU so
the GPU stays with the model) compares the research agent with the fixed searches on a
rule stated before the run: A, the 32 labelled questions of `retrieval.yaml` (the agent
on a question prompt against the first n passages of one fixed search, n = what it kept;
precision@n, span recall@n, and questions with a labelled passage in what is handed on);
B, research only on the 21 ground-truth briefs (passages handed on, overlap with the fixed
set, top-ups, stop reasons, context clearings, loop nudges, seconds and tokens); plus
four loop metrics that say whether the agent searched iteratively. It writes
`evals/reports/research-*.md` and `.json`; `--limit N` is a smoke run on the first N
questions and briefs. Measured numbers: [research-agent.md](research-agent.md).

## Cross-provider matrix

**Matrix** (`evals/matrix.py`): per provider, a small fixed subset of the stage evals
(`matrix@v1`: interview 6 cases, script 4, storyboard 3; 5 minutes on the local
model) and one table: quality per stage with its denominator, the cases that ended in an
error, the ledger's dollars, and p50 / p95 latency per model call and per case. A provider
without its API key is a row that says `not run: no API key (ANTHROPIC_API_KEY)`, with no
numbers; a provider where no case completed says `failed:` and the first error. Every case
that ended in an error is listed in the report's notes.

```
uv run --extra ml python -m evals.run matrix --providers ollama,anthropic,gemini,openai  # Postgres + ml extra; each hosted provider needs its API key
```

The run of 2026-12-10 (`evals/reports/matrix-providers-2026-12-10.md`), cheap tier only; each
hosted model at its default reasoning effort, the local model with reasoning off:

| provider/model | interview: fields matched | script: code checks pass; offered | storyboard: continuity | case errors | dollars | calls | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| ollama/qwen3:8b | 46/48 | 2/4; offered 4/4 | 2/3 | 0/13 | $0.0000 | 158 | 0.8 / 12.3 | 30.0 / 76.2 |
| anthropic/claude-haiku-5-5 | 46/48 | 4/4; offered 4/4 | 3/3 | 0/13 | $0.0542 | 145 | 1.4 / 12.0 | 22.3 / 75.5 |
| gemini/gemini-3.5-flash-lite | 46/48 | 4/4; offered 4/4 | 3/3 | 0/13 | $0.0654 | 151 | 0.8 / 1.4 | 10.1 / 15.7 |
| openai/gpt-6-luna | 45/48 | 4/4; offered 4/4 | 3/3 | 0/13 | $0.0287 | 153 | 1.6 / 8.0 | 27.5 / 70.1 |

With 3 to 6 cases per stage (13 per provider) these are smoke numbers, not a ranking: one
case moves a script cell by 25 points, and two local runs on 2026-11-27 an hour apart gave
script 3/4 and 4/4. This run's local row gave 2/4, but it is not a like-for-like repeat:
since those runs the research stage uses the research agent (the cap fix left the local
model's requests unchanged). The script critic's acceptance (in the report) is each model
judging its own writer, not calibrated. The report's per-stage table has the call latencies by
stage, and its JSON every call's tokens and latency and every case's wall time. The script
cell's first count is out of the scripts offered for approval, the second out of the 4
cases.

The first hosted run, the same day
(`evals/reports/matrix-providers-2026-12-10-before-cap-fix.md`), hit the stages' output
caps, which were sized for qwen3:8b with reasoning off: on gpt-6-luna 2 of 4 plot outlines
(600 tokens) and both script-critic calls (800), on Claude Haiku 5.5 1 of 5 script drafts
(1,400) and all 3 critic calls. Luna offered 2/4 scripts and Haiku 3/4, and no critic
call on either was usable (critic accepted 0/2 and 0/3). Reasoning and thinking tokens
count against the cap, and on the one case measured Haiku's tokenizer counted about 1.5 to
1.8 times as many tokens as the other two for the same text. Since
then a stage call on a model with a context window above 32,768 tokens gets an
8,192-token cap (`output_cap` in `studio/stages/common.py`); the local model's caps, and
so the recorded cassettes, are unchanged. In the run above no hosted call reached its cap
(the largest: 2,819 output tokens, a Haiku script draft) and no critic round was left
unjudged.

Cost and latency per finished short: [cost-and-latency.md](cost-and-latency.md). What fails
and why: [FAILURES.md](FAILURES.md).
