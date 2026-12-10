# Cross-provider matrix

- **date**: 2026-12-10 17:46 UTC
- **providers**: anthropic/claude-haiku-5-5: ran, gemini/gemini-3.5-flash-lite: ran, openai/gpt-6-luna: ran
- **dataset**: interview-briefs, subset matrix@v1 (interview 6, script 4, storyboard 3)
- **retrieval**: BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a + cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a, Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)
- **code**: sha256:b829b9af8127 over evals/matrix.py, evals/interview.py, evals/script.py, evals/storyboard.py, studio/stages/*.py, studio/prompts/**/*.j2

## Quality / cost / latency per provider

Cases per stage: interview 6, script 4, storyboard 3 (matrix@v1; denominators in each cell). A provider without its API key is listed as not run: no number on such a row was measured. Latency p95 is by nearest rank (the slowest of a few).

| provider/model | status | interview: fields matched | script: code checks pass | storyboard: continuity | dollars | calls | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | ran | 45/48 (94%) | 3/3 (100%) | 3/3 (100%) | $0.0346 | 133 | 1.5 / 6.1 | 23.7 / 31.9 |
| gemini/gemini-3.5-flash-lite | ran | 45/48 (94%) | 4/4 (100%) | 3/3 (100%) | $0.0623 | 145 | 0.8 / 1.4 | 9.9 / 14.9 |
| openai/gpt-6-luna | ran | 45/48 (94%) | 2/2 (100%) | 3/3 (100%) | $0.0180 | 144 | 1.6 / 4.8 | 23.4 / 33.1 |

## Per stage

| provider/model | stage | quality | calls | dollars | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | interview | brief fields matching the ground truth: 45/48 (94%); valid brief reached: 6/6 (100%) | 95 | $0.0148 | 1.4 / 2.9 | 23.7 / 31.9 |
| anthropic/claude-haiku-5-5 | script | offered scripts passing all code checks: 3/3 (100%); script offered for approval: 3/4 (75%); critic accepted (uncalibrated): 0/3 (0%) | 26 | $0.0150 | 2.6 / 7.1 | 24.3 / 26.6 |
| anthropic/claude-haiku-5-5 | storyboard | continuity passed after feedback: 3/3 (100%); shot durations fit the script: 3/3 (100%) | 12 | $0.0048 | 3.4 / 6.6 | 9.0 / 10.6 |
| gemini/gemini-3.5-flash-lite | interview | brief fields matching the ground truth: 45/48 (94%); valid brief reached: 6/6 (100%) | 91 | $0.0209 | 0.7 / 1.0 | 11.7 / 14.9 |
| gemini/gemini-3.5-flash-lite | script | offered scripts passing all code checks: 4/4 (100%); script offered for approval: 4/4 (100%); critic accepted (uncalibrated): 4/4 (100%) | 42 | $0.0330 | 0.7 / 1.4 | 8.8 / 11.2 |
| gemini/gemini-3.5-flash-lite | storyboard | continuity passed after feedback: 3/3 (100%); shot durations fit the script: 3/3 (100%) | 12 | $0.0083 | 1.0 / 1.5 | 2.0 / 2.5 |
| openai/gpt-6-luna | interview | brief fields matching the ground truth: 45/48 (94%); valid brief reached: 6/6 (100%) | 93 | $0.0078 | 1.5 / 3.4 | 25.4 / 33.1 |
| openai/gpt-6-luna | script | offered scripts passing all code checks: 2/2 (100%); script offered for approval: 2/4 (50%); critic accepted (uncalibrated): 0/2 (0%) | 38 | $0.0069 | 1.7 / 6.6 | 23.4 / 31.7 |
| openai/gpt-6-luna | storyboard | continuity passed after feedback: 3/3 (100%); shot durations fit the script: 3/3 (100%) | 13 | $0.0033 | 3.5 / 5.4 | 6.2 / 14.2 |

## Notes

- The script critic's acceptance is the stage judging itself on the same model; it is not calibrated against human labels.
- The storyboard stage storyboards the approved scripts of the committed qwen3:8b script report, so every provider gets the same input scripts.
