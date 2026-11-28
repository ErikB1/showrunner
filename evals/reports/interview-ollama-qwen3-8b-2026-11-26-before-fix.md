# Interview eval: ollama/qwen3:8b

> **Superseded.** This is the first run, before the interview stage was fixed (answers that looped to the question cap; prompt text accepted as values). Later runs: `interview-ollama-qwen3-8b-2026-11-26-first-fix.md`, then the current `interview-ollama-qwen3-8b-2026-11-26.md`. Kept for the before/after comparison.

- **date**: 2026-11-26 01:45 UTC
- **dataset**: interview-briefs@v1 (30 of 30 cases)
- **model**: ollama/qwen3:8b
- **effort**: none
- **prompts**: interview/extract@0d2e7a11baecdc49, interview/question@2b8493685578c772
- **question cap**: 10
- **simulated user**: deterministic (evals.interview.SimulatedUser)

## Summary

Denominators: 30 cases; 240 brief fields (30 cases x 8). Questions are totals over all cases.

| metric | value |
|---|---|
| valid brief reached | 19/30 (63%) |
| model-call errors (case ended early) | 0/30 (0%) |
| brief fields matching the ground truth | 155/240 (65%) |
| cases with all 8 fields matching | 5/30 (17%) |
| questions asked / ideal / open fields | 173 / 147 / 147 |
| questions beyond the ideal count (sum over cases) | 49 |
| unnecessary questions (field already given) | 100 |
| cases with at least one unnecessary question | 16/30 (53%) |
| re-asks (of which after an invalid answer) | 96 (2) |
| provider calls (repair calls) | 376 (0) |
| tokens in / out | 115,055 / 19,419 |
| wall seconds total / mean per case | 731.6 / 24.4 |
| dollars (ledger) | $0.0000 |

## Fields matching the ground truth

Out of 30 cases per field.

| field | matched |
|---|---|
| audience | 25/30 (83%) |
| tone | 22/30 (73%) |
| style_references | 17/30 (57%) |
| duration_s | 21/30 (70%) |
| aspect_ratio | 24/30 (80%) |
| characters | 19/30 (63%) |
| must_have | 13/30 (43%) |
| must_avoid | 14/30 (47%) |

## Per case

questions: asked / ideal / open fields. unneeded: unnecessary questions.

| case | outcome | fields | questions | unneeded | re-asks | calls | tokens in/out | seconds | missed fields |
|---|---|---|---|---|---|---|---|---|---|
| b01-vague-fox | incomplete | 1/8 | 10 / 9 / 8 | 8 | 8 | 21 | 6,165 / 1,074 | 45.4 | tone, style_references, duration_s, aspect_ratio, characters, must_have, must_avoid |
| b02-vague-bakery | complete | 3/8 | 3 / 8 / 8 | 0 | 0 | 7 | 2,142 / 426 | 12.5 | audience, tone, style_references, duration_s, aspect_ratio |
| b03-vague-saving | complete | 3/8 | 4 / 7 / 8 | 0 | 0 | 9 | 2,802 / 575 | 13.7 | audience, tone, style_references, aspect_ratio, must_avoid |
| b04-vague-music-video | incomplete | 2/8 | 10 / 9 / 8 | 8 | 8 | 21 | 6,007 / 833 | 23.4 | tone, style_references, duration_s, characters, must_have, must_avoid |
| b05-vague-birthday | incomplete | 2/8 | 10 / 8 / 8 | 7 | 7 | 21 | 6,153 / 988 | 23.6 | style_references, duration_s, aspect_ratio, characters, must_have, must_avoid |
| b06-vague-ocean | complete | 8/8 | 8 / 8 / 8 | 0 | 0 | 17 | 4,764 / 694 | 16.9 | - |
| b07-halloween-kids | complete | 5/8 | 3 / 5 / 5 | 0 | 0 | 7 | 2,105 / 418 | 63.5 | aspect_ratio, must_have, must_avoid |
| b08-portfolio-noir | incomplete | 2/8 | 10 / 6 / 7 | 8 | 8 | 21 | 6,068 / 845 | 21.4 | tone, style_references, duration_s, characters, must_have, must_avoid |
| b09-budget-app | complete | 7/8 | 8 / 8 / 7 | 0 | 1 | 17 | 5,147 / 835 | 20.1 | must_avoid |
| b10-pancakes | complete | 5/8 | 5 / 8 / 7 | 1 | 1 | 11 | 3,316 / 586 | 14.0 | audience, aspect_ratio, must_have |
| b11-running-shoe | incomplete | 3/8 | 10 / 6 / 6 | 8 | 8 | 21 | 6,317 / 966 | 23.3 | tone, style_references, characters, must_have, must_avoid |
| b12-anniversary | complete | 6/8 | 3 / 6 / 6 | 0 | 0 | 7 | 2,237 / 480 | 11.4 | duration_s, must_have |
| b13-yoga-studio | complete | 6/8 | 4 / 5 / 6 | 0 | 0 | 9 | 2,800 / 547 | 13.0 | audience, must_avoid |
| b14-noir-detective | complete | 6/8 | 5 / 7 / 6 | 1 | 1 | 11 | 3,357 / 648 | 45.1 | tone, must_have |
| b15-robot-gardener | incomplete | 3/8 | 10 / 6 / 6 | 9 | 9 | 21 | 6,323 / 876 | 21.6 | tone, style_references, characters, must_have, must_avoid |
| b16-wedding-teaser | complete | 7/8 | 4 / 6 / 6 | 0 | 0 | 9 | 2,796 / 474 | 41.9 | duration_s |
| b17-lighthouse | complete | 7/8 | 4 / 5 / 6 | 1 | 0 | 9 | 2,742 / 547 | 13.0 | audience |
| b18-volcano-science | incomplete | 3/8 | 10 / 5 / 5 | 9 | 9 | 21 | 6,349 / 972 | 23.4 | style_references, duration_s, characters, must_have, must_avoid |
| b19-coffee-shop | complete | 7/8 | 1 / 2 / 2 | 0 | 0 | 3 | 1,004 / 231 | 19.1 | must_have |
| b20-photosynthesis | complete | 8/8 | 3 / 2 / 2 | 1 | 0 | 7 | 2,202 / 367 | 18.4 | - |
| b21-charity-trees | complete | 7/8 | 2 / 2 / 2 | 0 | 0 | 5 | 1,613 / 223 | 5.6 | must_have |
| b22-fantasy-trailer | complete | 7/8 | 4 / 2 / 2 | 2 | 2 | 9 | 3,097 / 684 | 96.7 | characters |
| b23-horror-podcast | complete | 7/8 | 1 / 1 / 1 | 0 | 0 | 3 | 946 / 204 | 8.6 | must_avoid |
| b24-apollo | incomplete | 5/8 | 10 / 2 / 2 | 10 | 9 | 21 | 7,554 / 1,438 | 47.2 | style_references, must_have, must_avoid |
| b25-jewellery-loop | incomplete | 4/8 | 10 / 2 / 2 | 10 | 9 | 21 | 7,163 / 1,096 | 31.2 | style_references, characters, must_have, must_avoid |
| b26-startup-recruiting | complete | 8/8 | 1 / 1 / 1 | 0 | 0 | 3 | 1,016 / 229 | 5.5 | - |
| b27-complete-fox | complete | 8/8 | 0 / 0 / 0 | 0 | 0 | 1 | 277 / 116 | 2.7 | - |
| b28-complete-heron | complete | 8/8 | 0 / 0 / 0 | 0 | 0 | 1 | 280 / 101 | 2.4 | - |
| b29-funny-printer | incomplete | 4/8 | 10 / 5 / 6 | 8 | 8 | 21 | 6,157 / 986 | 23.6 | style_references, characters, must_have, must_avoid |
| b30-bees-too-long | incomplete | 3/8 | 10 / 6 / 6 | 9 | 8 | 21 | 6,156 / 960 | 23.3 | style_references, duration_s, characters, must_have, must_avoid |
