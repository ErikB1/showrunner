# Interview eval: ollama/qwen3:8b

> **Third of three runs on 2026-11-26**, on the interview stage as committed (after both fixes). Earlier runs are kept beside this file as `-before-fix` and `-first-fix`. Generated before reports stamped a code hash and the `interview/default` prompt version (`ced0aa26c2ab055d`). Field matching: delegated fields have no ground truth and count as matched when the stage recorded a default; text and list fields match by word overlap, duration and aspect ratio exactly. Not shown in the table: 8 brief fields across the 30 cases hold a value the user never gave and that was not recorded as a default (counted by a separate script; they are values built from the request's own words, such as a character named "The Fox").

- **date**: 2026-11-26 03:10 UTC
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
| brief fields matching the ground truth | 227/240 (95%) |
| cases with all 8 fields matching | 19/30 (63%) |
| questions asked / ideal / open fields | 148 / 147 / 147 |
| questions beyond the ideal count (sum over cases) | 6 |
| unnecessary questions (field already given) | 8 |
| cases with at least one unnecessary question | 7/30 (23%) |
| re-asks (of which after an invalid answer) | 5 (5) |
| provider calls (repair calls) | 332 (0) |
| tokens in / out | 89,116 / 11,422 |
| wall seconds total / mean per case | 280.0 / 9.3 |
| dollars (ledger) | $0.0000 |

## Fields matching the ground truth

Out of 30 cases per field.

| field | matched |
|---|---|
| audience | 30/30 (100%) |
| tone | 30/30 (100%) |
| style_references | 28/30 (93%) |
| duration_s | 30/30 (100%) |
| aspect_ratio | 30/30 (100%) |
| characters | 26/30 (87%) |
| must_have | 24/30 (80%) |
| must_avoid | 29/30 (97%) |

## Per case

questions: asked / ideal / open fields. unneeded: unnecessary questions.

| case | outcome | fields | questions | unneeded | re-asks | calls | tokens in/out | seconds | missed fields |
|---|---|---|---|---|---|---|---|---|---|
| b01-vague-fox | complete | 7/8 | 8 / 9 / 8 | 0 | 1 | 17 | 4,576 / 494 | 12.3 | characters |
| b02-vague-bakery | complete | 8/8 | 8 / 8 / 8 | 0 | 0 | 17 | 4,438 / 509 | 12.5 | - |
| b03-vague-saving | complete | 8/8 | 7 / 7 / 8 | 0 | 0 | 15 | 3,935 / 494 | 12.0 | - |
| b04-vague-music-video | complete | 8/8 | 9 / 9 / 8 | 0 | 1 | 19 | 5,084 / 515 | 12.8 | - |
| b05-vague-birthday | complete | 7/8 | 8 / 8 / 8 | 0 | 0 | 18 | 4,839 / 685 | 16.6 | characters |
| b06-vague-ocean | complete | 8/8 | 8 / 8 / 8 | 0 | 0 | 17 | 4,300 / 427 | 10.7 | - |
| b07-halloween-kids | complete | 8/8 | 5 / 5 / 5 | 0 | 0 | 11 | 2,911 / 388 | 9.4 | - |
| b08-portfolio-noir | complete | 8/8 | 7 / 6 / 7 | 1 | 0 | 15 | 4,057 / 454 | 11.2 | - |
| b09-budget-app | complete | 8/8 | 8 / 8 / 7 | 0 | 1 | 17 | 4,520 / 502 | 12.3 | - |
| b10-pancakes | complete | 8/8 | 8 / 8 / 7 | 0 | 1 | 17 | 4,462 / 483 | 12.0 | - |
| b11-running-shoe | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 14 | 3,765 / 478 | 11.8 | - |
| b12-anniversary | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 13 | 3,564 / 439 | 10.8 | - |
| b13-yoga-studio | complete | 8/8 | 6 / 5 / 6 | 1 | 0 | 13 | 3,418 / 441 | 10.7 | - |
| b14-noir-detective | complete | 6/8 | 6 / 7 / 6 | 0 | 1 | 13 | 3,578 / 521 | 12.7 | style_references, characters |
| b15-robot-gardener | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 13 | 3,471 / 533 | 12.9 | - |
| b16-wedding-teaser | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 14 | 3,794 / 536 | 13.1 | - |
| b17-lighthouse | complete | 6/8 | 4 / 5 / 6 | 0 | 0 | 9 | 2,481 / 354 | 8.7 | characters, must_have |
| b18-volcano-science | complete | 7/8 | 4 / 5 / 5 | 0 | 0 | 9 | 2,386 / 276 | 6.8 | must_have |
| b19-coffee-shop | complete | 7/8 | 2 / 2 / 2 | 1 | 0 | 5 | 1,438 / 208 | 5.1 | must_have |
| b20-photosynthesis | complete | 8/8 | 3 / 2 / 2 | 1 | 0 | 7 | 1,902 / 272 | 6.6 | - |
| b21-charity-trees | complete | 7/8 | 2 / 2 / 2 | 0 | 0 | 5 | 1,383 / 172 | 4.2 | must_have |
| b22-fantasy-trailer | complete | 7/8 | 1 / 2 / 2 | 0 | 0 | 4 | 1,109 / 253 | 6.1 | must_have |
| b23-horror-podcast | complete | 7/8 | 2 / 1 / 1 | 1 | 0 | 5 | 1,393 / 194 | 4.7 | style_references |
| b24-apollo | complete | 8/8 | 2 / 2 / 2 | 0 | 0 | 5 | 1,476 / 226 | 5.5 | - |
| b25-jewellery-loop | complete | 7/8 | 3 / 2 / 2 | 2 | 0 | 7 | 1,931 / 269 | 6.6 | must_avoid |
| b26-startup-recruiting | complete | 8/8 | 1 / 1 / 1 | 0 | 0 | 3 | 866 / 147 | 3.6 | - |
| b27-complete-fox | complete | 8/8 | 1 / 0 / 0 | 1 | 0 | 3 | 851 / 149 | 3.6 | - |
| b28-complete-heron | complete | 8/8 | 0 / 0 / 0 | 0 | 0 | 1 | 267 / 128 | 2.9 | - |
| b29-funny-printer | complete | 7/8 | 5 / 5 / 6 | 0 | 0 | 13 | 3,443 / 427 | 10.6 | must_have |
| b30-bees-too-long | complete | 8/8 | 6 / 6 / 6 | 0 | 0 | 13 | 3,478 / 448 | 11.0 | - |
