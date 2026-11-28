# Cross-provider matrix

- **date**: 2026-11-27 20:42 UTC
- **providers**: ollama/qwen3:8b: ran, anthropic/claude-haiku-5-5: not run: no API key (ANTHROPIC_API_KEY), gemini/gemini-3.5-flash-lite: not run: no API key (GEMINI_API_KEY), openai/gpt-6-luna: not run: no API key (OPENAI_API_KEY)
- **dataset**: interview-briefs, subset matrix@v1 (interview 6, script 4, storyboard 3)
- **retrieval**: BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a + cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a, Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)
- **code**: sha256:a24b56cc4e9e over evals/matrix.py, evals/interview.py, evals/script.py, evals/storyboard.py, studio/stages/*.py, studio/prompts/**/*.j2

## Quality / cost / latency per provider

Cases per stage: interview 6, script 4, storyboard 3 (matrix@v1; denominators in each cell). A provider without its API key is listed as not run: no number on such a row was measured. Latency p95 is by nearest rank (the slowest of a few).

| provider/model | status | interview: fields matched | script: code checks pass | storyboard: continuity | dollars | calls | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| ollama/qwen3:8b | ran | 46/48 (96%) | 4/4 (100%) | 2/3 (67%) | $0.0000 | 128 | 0.7 / 10.4 | 15.9 / 46.9 |
| anthropic/claude-haiku-5-5 | not run: no API key (ANTHROPIC_API_KEY) | - | - | - | - | - | - | - |
| gemini/gemini-3.5-flash-lite | not run: no API key (GEMINI_API_KEY) | - | - | - | - | - | - | - |
| openai/gpt-6-luna | not run: no API key (OPENAI_API_KEY) | - | - | - | - | - | - | - |

## Per stage

| provider/model | stage | quality | calls | dollars | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|
| ollama/qwen3:8b | interview | brief fields matching the ground truth: 46/48 (96%); valid brief reached: 6/6 (100%) | 97 | $0.0000 | 0.6 / 2.5 | 12.9 / 15.9 |
| ollama/qwen3:8b | script | offered scripts passing all code checks: 4/4 (100%); script offered for approval: 4/4 (100%); critic accepted (uncalibrated): 3/4 (75%) | 16 | $0.0000 | 7.2 / 12.4 | 25.2 / 46.9 |
| ollama/qwen3:8b | storyboard | continuity passed after feedback: 2/3 (67%); shot durations fit the script: 3/3 (100%) | 15 | $0.0000 | 6.6 / 19.6 | 27.1 / 37.4 |

## Notes

- The script critic's acceptance is the stage judging itself on the same model; it is not calibrated against human labels.
- The storyboard stage storyboards the approved scripts of the committed qwen3:8b script report, so every provider gets the same input scripts.
- anthropic: not run, no API key; it has never been run. The day a key exists: `ANTHROPIC_API_KEY=... uv run python -m evals.run matrix --providers anthropic` (Postgres and the ml extra for the script stage, as for ollama).
- gemini: not run, no API key; it has never been run. The day a key exists: `GEMINI_API_KEY=... uv run python -m evals.run matrix --providers gemini` (Postgres and the ml extra for the script stage, as for ollama).
- openai: not run, no API key; it has never been run. The day a key exists: `OPENAI_API_KEY=... uv run python -m evals.run matrix --providers openai` (Postgres and the ml extra for the script stage, as for ollama).
