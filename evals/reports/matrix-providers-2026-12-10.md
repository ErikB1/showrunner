# Cross-provider matrix

- **date**: 2026-12-10 18:52 UTC
- **providers**: ollama/qwen3:8b: ran, anthropic/claude-haiku-5-5: ran, gemini/gemini-3.5-flash-lite: ran, openai/gpt-6-luna: ran
- **dataset**: interview-briefs, subset matrix@v1 (interview 6, script 4, storyboard 3)
- **retrieval**: BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a + cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a, Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)
- **code**: sha256:fc2f759879b8 over evals/matrix.py, evals/interview.py, evals/script.py, evals/storyboard.py, studio/stages/*.py, studio/prompts/**/*.j2

## Quality / cost / latency per provider

Cases per stage: interview 6, script 4, storyboard 3 (matrix@v1; denominators in each cell). A provider without its API key is listed as not run: no number on such a row was measured. Latency p95 is by nearest rank (the slowest of a few). Case errors: cases that ended in an error, out of the cases run; each is listed in the notes. A row where no case completed says failed.

| provider/model | status | interview: fields matched | script: code checks pass; offered | storyboard: continuity | case errors | dollars | calls | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|
| ollama/qwen3:8b | ran | 46/48 (96%) | 2/4 (50%); offered 4/4 | 2/3 (67%) | 0/13 | $0.0000 | 158 | 0.8 / 12.3 | 30.0 / 76.2 |
| anthropic/claude-haiku-5-5 | ran | 46/48 (96%) | 4/4 (100%); offered 4/4 | 3/3 (100%) | 0/13 | $0.0542 | 145 | 1.4 / 12.0 | 22.3 / 75.5 |
| gemini/gemini-3.5-flash-lite | ran | 46/48 (96%) | 4/4 (100%); offered 4/4 | 3/3 (100%) | 0/13 | $0.0654 | 151 | 0.8 / 1.4 | 10.1 / 15.7 |
| openai/gpt-6-luna | ran | 45/48 (94%) | 4/4 (100%); offered 4/4 | 3/3 (100%) | 0/13 | $0.0287 | 153 | 1.6 / 8.0 | 27.5 / 70.1 |

## Per stage

| provider/model | stage | quality | case errors | calls | dollars | call s p50 / p95 | case s p50 / p95 |
|---|---|---|---|---|---|---|---|
| ollama/qwen3:8b | interview | brief fields matching the ground truth: 46/48 (96%); valid brief reached: 6/6 (100%) | 0/6 | 97 | $0.0000 | 0.7 / 2.2 | 13.4 / 31.2 |
| ollama/qwen3:8b | script | offered scripts passing all code checks: 2/4 (50%); script offered for approval: 4/4 (100%); critic accepted (uncalibrated): 1/4 (25%); rounds left unjudged (the critic call failed): 0/10 (0%) | 0/4 | 46 | $0.0000 | 1.2 / 12.7 | 30.1 / 76.2 |
| ollama/qwen3:8b | storyboard | continuity passed after feedback: 2/3 (67%); shot durations fit the script: 3/3 (100%) | 0/3 | 15 | $0.0000 | 7.0 / 19.4 | 32.1 / 38.5 |
| anthropic/claude-haiku-5-5 | interview | brief fields matching the ground truth: 46/48 (96%); valid brief reached: 6/6 (100%) | 0/6 | 95 | $0.0148 | 1.2 / 2.0 | 21.9 / 24.7 |
| anthropic/claude-haiku-5-5 | script | offered scripts passing all code checks: 4/4 (100%); script offered for approval: 4/4 (100%); critic accepted (uncalibrated): 2/4 (50%); rounds left unjudged (the critic call failed): 0/11 (0%) | 0/4 | 38 | $0.0347 | 3.7 / 13.3 | 52.2 / 75.5 |
| anthropic/claude-haiku-5-5 | storyboard | continuity passed after feedback: 3/3 (100%); shot durations fit the script: 3/3 (100%) | 0/3 | 12 | $0.0047 | 2.3 / 5.4 | 6.7 / 7.7 |
| gemini/gemini-3.5-flash-lite | interview | brief fields matching the ground truth: 46/48 (96%); valid brief reached: 6/6 (100%) | 0/6 | 95 | $0.0215 | 0.8 / 0.9 | 13.9 / 15.7 |
| gemini/gemini-3.5-flash-lite | script | offered scripts passing all code checks: 4/4 (100%); script offered for approval: 4/4 (100%); critic accepted (uncalibrated): 4/4 (100%); rounds left unjudged (the critic call failed): 0/6 (0%) | 0/4 | 44 | $0.0357 | 0.8 / 1.4 | 9.5 / 12.3 |
| gemini/gemini-3.5-flash-lite | storyboard | continuity passed after feedback: 3/3 (100%); shot durations fit the script: 3/3 (100%) | 0/3 | 12 | $0.0081 | 1.1 / 1.6 | 2.4 / 2.6 |
| openai/gpt-6-luna | interview | brief fields matching the ground truth: 45/48 (94%); valid brief reached: 6/6 (100%) | 0/6 | 93 | $0.0079 | 1.5 / 2.4 | 26.1 / 29.9 |
| openai/gpt-6-luna | script | offered scripts passing all code checks: 4/4 (100%); script offered for approval: 4/4 (100%); critic accepted (uncalibrated): 2/4 (50%); rounds left unjudged (the critic call failed): 0/10 (0%) | 0/4 | 47 | $0.0178 | 3.4 / 11.6 | 39.7 / 70.1 |
| openai/gpt-6-luna | storyboard | continuity passed after feedback: 3/3 (100%); shot durations fit the script: 3/3 (100%) | 0/3 | 13 | $0.0031 | 3.2 / 5.3 | 7.6 / 11.3 |

## Notes

- The script critic's acceptance is the stage judging itself on the same model; it is not calibrated against human labels.
- The storyboard stage storyboards the approved scripts of the committed qwen3:8b script report, so every provider gets the same input scripts.
