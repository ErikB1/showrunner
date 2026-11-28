# Storyboard eval: ollama/qwen3:8b

- **date**: 2026-11-27 12:13 UTC
- **dataset**: interview-briefs@v1 (30 of 30 cases; ground-truth briefs)
- **scripts**: evals/reports/script-ollama-qwen3-8b-2026-11-26.json (sha256:851f56e84282); citations dropped
- **model**: ollama/qwen3:8b
- **effort**: none
- **prompts**: storyboard/bible@3cae7f5d3373190e, storyboard/shots@009d993a63320de0
- **continuity rounds (max)**: 3
- **approval**: the first storyboard offered is approved (no revisions)
- **code**: sha256:7d681ae2e32e over studio/stages/*.py, studio/schemas.py, studio/prompts/storyboard/*.j2

## Summary

Denominators: 30 cases chosen; 30 with an approved script in the input report; 30 storyboards offered; 147 scenes in those. Continuity is the stage's deterministic validator (code), not a judge.

| metric | value |
|---|---|
| cases chosen / with a script in the input report | 30 / 30 |
| a storyboard was offered for approval | 30/30 (100%) |
| continuity passed in round 1 (before validator feedback) | 4/30 (13%) |
| continuity passed on the offered storyboard (after feedback) | 15/30 (50%) |
| rounds used, mean | 2.43 |
| storyboards that used 1 round(s) | 4/30 (13%) |
| storyboards that used 2 round(s) | 9/30 (30%) |
| storyboards that used 3 round(s) | 17/30 (57%) |
| scene workers sent back (re-runs / scenes) | 113 / 147 |
| shots per storyboard, mean (min-max) | 15.2 (3-47) |
| shots per scene, mean | 3.10 |
| duration fit: shot total within ±10% of the script | 29/30 (97%) |
| duration deviation from the script, mean s | 0.57 |
| bible problems left (storyboards with any) | 0/30 (0%) |

## Continuity problems by kind

Problem messages over the 30 offered storyboards: in round 1 (before feedback) and in the round offered for approval (after feedback).

| kind | round 1 | offered |
|---|---|---|
| scene duration | 3 | 1 |
| shot length | 2 | 0 |
| narration split | 55 | 30 |
| character not in bible | 55 | 10 |
| named but not listed | 13 | 7 |

## Calls, context and cost

Over all 30 cases run. Input tokens are the provider's count of the prompt; the local model's context window is 4,096 tokens (prompt + output).

| metric | value |
|---|---|
| provider calls (repair calls) | 290 (0) |
| bible calls / shot-writer calls | 30 / 260 |
| largest bible prompt, input tokens | 927 |
| largest shot-writer prompt, input tokens | 1455 |
| largest shot-writer answer, output tokens | 950 |
| tokens in / out | 224,368 / 113,403 |
| wall seconds total / mean per case | 3671.2 / 122.4 |
| dollars (ledger) | $0.0000 |

## Per case

s (script): the shots' total seconds (the script's).

| case | scenes | shots | rounds | round 1 | offered | s (script) | calls |
|---|---|---|---|---|---|---|---|
| b01-vague-fox | 3 | 6 | 2 | 1 problems | pass | 30 (30) | 5 |
| b02-vague-bakery | 3 | 3 | 2 | 1 problems | pass | 14 (15) | 5 |
| b03-vague-saving | 4 | 12 | 2 | 1 problems | pass | 45 (45) | 6 |
| b04-vague-music-video | 6 | 12 | 3 | 4 problems | 4 problems | 60 (60) | 15 |
| b05-vague-birthday | 6 | 12 | 3 | 1 problems | pass | 60 (60) | 9 |
| b06-vague-ocean | 8 | 32 | 3 | 9 problems | 3 problems | 120 (120) | 16 |
| b07-halloween-kids | 3 | 6 | 2 | 1 problems | pass | 30 (30) | 5 |
| b08-portfolio-noir | 8 | 45 | 3 | 14 problems | 11 problems | 171 (176) | 25 |
| b09-budget-app | 3 | 6 | 2 | 2 problems | pass | 20 (20) | 6 |
| b10-pancakes | 3 | 6 | 1 | pass | pass | 30 (30) | 4 |
| b11-running-shoe | 3 | 3 | 1 | pass | pass | 12 (15) | 4 |
| b12-anniversary | 8 | 24 | 3 | 1 problems | 1 problems | 88 (88) | 11 |
| b13-yoga-studio | 4 | 11 | 3 | 1 problems | pass | 43 (45) | 7 |
| b14-noir-detective | 8 | 32 | 3 | 11 problems | 7 problems | 120 (120) | 20 |
| b15-robot-gardener | 6 | 12 | 3 | 4 problems | 1 problems | 60 (60) | 12 |
| b16-wedding-teaser | 3 | 6 | 2 | 1 problems | pass | 30 (30) | 5 |
| b17-lighthouse | 8 | 23 | 3 | 3 problems | 1 problems | 86 (88) | 13 |
| b18-volcano-science | 8 | 39 | 3 | 4 problems | 2 problems | 151 (152) | 15 |
| b19-coffee-shop | 3 | 6 | 3 | 1 problems | 1 problems | 20 (20) | 6 |
| b20-photosynthesis | 4 | 12 | 3 | 3 problems | 2 problems | 45 (45) | 10 |
| b21-charity-trees | 6 | 12 | 3 | 4 problems | 1 problems | 60 (60) | 13 |
| b22-fantasy-trailer | 3 | 6 | 2 | 2 problems | pass | 30 (30) | 6 |
| b23-horror-podcast | 3 | 3 | 3 | 1 problems | 1 problems | 13 (15) | 6 |
| b24-apollo | 8 | 32 | 3 | 14 problems | 2 problems | 120 (120) | 16 |
| b25-jewellery-loop | 3 | 3 | 1 | pass | pass | 11 (10) | 4 |
| b26-startup-recruiting | 4 | 8 | 3 | 6 problems | 2 problems | 40 (40) | 9 |
| b27-complete-fox | 3 | 6 | 2 | 1 problems | pass | 30 (30) | 5 |
| b28-complete-heron | 4 | 24 | 1 | pass | pass | 90 (90) | 5 |
| b29-funny-printer | 3 | 6 | 2 | 3 problems | pass | 30 (30) | 6 |
| b30-bees-too-long | 8 | 47 | 3 | 34 problems | 9 problems | 176 (176) | 21 |
