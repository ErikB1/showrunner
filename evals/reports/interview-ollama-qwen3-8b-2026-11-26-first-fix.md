# Interview eval: ollama/qwen3:8b

> **Superseded.** Second of three runs on 2026-11-26: after the first interview-stage fix (no more loops to the question cap, no prompt text as values), before the rule that a value must be backed by the user's words was tightened. The current run is `interview-ollama-qwen3-8b-2026-11-26.md`. The prompt versions are the same in both; the stage code differs (reports written before code hashes were stamped).

- **date**: 2026-11-26 02:06 UTC
- **dataset**: interview-briefs@v1 (30 of 30 cases)
- **model**: ollama/qwen3:8b
- **effort**: none
- **prompts**: interview/extract@eb289a491cfc766b, interview/question@2b8493685578c772
- **question cap**: 10
- **simulated user**: deterministic (evals.interview.SimulatedUser)

## Summary

Denominators: 30 cases; 240 brief fields (30 cases x 8). Questions are totals over all cases.

| metric | value |
|---|---|
| valid brief reached | 30/30 (100%) |
| model-call errors (case ended early) | 0/30 (0%) |
| brief fields matching the ground truth | 230/240 (96%) |
| cases with all 8 fields matching | 20/30 (67%) |
| questions asked / ideal / open fields | 154 / 147 / 147 |
| questions beyond the ideal count (sum over cases) | 11 |
| unnecessary questions (field already given) | 11 |
| cases with at least one unnecessary question | 10/30 (33%) |
| re-asks (of which after an invalid answer) | 5 (5) |
| provider calls (repair calls) | 344 (0) |
| tokens in / out | 92,340 / 11,699 |
| wall seconds total / mean per case | 1974.6 / 65.8 |
| dollars (ledger) | $0.0000 |

## Fields matching the ground truth

Out of 30 cases per field.

| field | matched |
|---|---|
| audience | 29/30 (97%) |
| tone | 30/30 (100%) |
| style_references | 30/30 (100%) |
| duration_s | 30/30 (100%) |
| aspect_ratio | 30/30 (100%) |
| characters | 27/30 (90%) |
| must_have | 25/30 (83%) |
| must_avoid | 29/30 (97%) |

## Per case

questions: asked / ideal / open fields. unneeded: unnecessary questions.

| case | outcome | fields | questions | unneeded | re-asks | calls | tokens in/out | seconds | missed fields |
|---|---|---|---|---|---|---|---|---|---|
| b01-vague-fox | complete | 7/8 | 8 / 9 / 8 | 0 | 1 | 17 | 4,580 / 532 | 55.1 | characters |
| b02-vague-bakery | complete | 8/8 | 8 / 8 / 8 | 0 | 0 | 17 | 4,454 / 536 | 13.4 | - |
| b03-vague-saving | complete | 8/8 | 7 / 7 / 8 | 0 | 0 | 15 | 3,931 / 497 | 54.1 | - |
| b04-vague-music-video | complete | 8/8 | 9 / 9 / 8 | 0 | 1 | 19 | 5,073 / 515 | 147.4 | - |
| b05-vague-birthday | complete | 7/8 | 8 / 8 / 8 | 0 | 0 | 18 | 4,780 / 597 | 179.5 | characters |
| b06-vague-ocean | complete | 8/8 | 8 / 8 / 8 | 0 | 0 | 17 | 4,282 / 454 | 129.8 | - |
| b07-halloween-kids | complete | 8/8 | 5 / 5 / 5 | 0 | 0 | 11 | 2,914 / 368 | 70.2 | - |
| b08-portfolio-noir | complete | 8/8 | 7 / 6 / 7 | 1 | 0 | 15 | 4,023 / 434 | 276.7 | - |
| b09-budget-app | complete | 8/8 | 8 / 8 / 7 | 0 | 1 | 17 | 4,521 / 505 | 197.0 | - |
| b10-pancakes | complete | 7/8 | 7 / 8 / 7 | 0 | 1 | 15 | 4,003 / 441 | 10.8 | audience |
| b11-running-shoe | complete | 7/8 | 5 / 6 / 6 | 0 | 0 | 12 | 3,318 / 416 | 10.4 | must_have |
| b12-anniversary | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 13 | 3,574 / 450 | 11.0 | - |
| b13-yoga-studio | complete | 8/8 | 6 / 5 / 6 | 1 | 0 | 13 | 3,455 / 448 | 11.0 | - |
| b14-noir-detective | complete | 8/8 | 8 / 7 / 6 | 1 | 1 | 17 | 4,495 / 665 | 16.2 | - |
| b15-robot-gardener | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 13 | 3,471 / 511 | 12.5 | - |
| b16-wedding-teaser | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 14 | 3,793 / 543 | 55.7 | - |
| b17-lighthouse | complete | 7/8 | 6 / 5 / 6 | 1 | 0 | 13 | 3,534 / 426 | 100.2 | characters |
| b18-volcano-science | complete | 8/8 | 5 / 5 / 5 | 0 | 0 | 11 | 2,931 / 332 | 121.0 | - |
| b19-coffee-shop | complete | 7/8 | 1 / 2 / 2 | 0 | 0 | 3 | 863 / 160 | 26.5 | must_have |
| b20-photosynthesis | complete | 8/8 | 3 / 2 / 2 | 1 | 0 | 7 | 1,900 / 225 | 93.5 | - |
| b21-charity-trees | complete | 7/8 | 2 / 2 / 2 | 0 | 0 | 5 | 1,383 / 172 | 29.7 | must_have |
| b22-fantasy-trailer | complete | 8/8 | 2 / 2 / 2 | 0 | 0 | 6 | 1,752 / 355 | 40.3 | - |
| b23-horror-podcast | complete | 7/8 | 2 / 1 / 1 | 1 | 0 | 5 | 1,386 / 208 | 39.3 | must_avoid |
| b24-apollo | complete | 8/8 | 2 / 2 / 2 | 0 | 0 | 5 | 1,477 / 246 | 45.1 | - |
| b25-jewellery-loop | complete | 8/8 | 4 / 2 / 2 | 2 | 0 | 9 | 2,476 / 297 | 70.7 | - |
| b26-startup-recruiting | complete | 8/8 | 1 / 1 / 1 | 0 | 0 | 3 | 865 / 146 | 44.7 | - |
| b27-complete-fox | complete | 8/8 | 1 / 0 / 0 | 1 | 0 | 3 | 851 / 149 | 38.1 | - |
| b28-complete-heron | complete | 7/8 | 1 / 0 / 0 | 1 | 0 | 3 | 874 / 181 | 28.4 | must_have |
| b29-funny-printer | complete | 7/8 | 5 / 5 / 6 | 0 | 0 | 13 | 3,419 / 416 | 34.8 | must_have |
| b30-bees-too-long | complete | 8/8 | 7 / 6 / 6 | 1 | 0 | 15 | 3,962 / 474 | 11.6 | - |
