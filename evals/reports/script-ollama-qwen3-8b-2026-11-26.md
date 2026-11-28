# Script rubric eval: ollama/qwen3:8b

- **date**: 2026-11-26 02:39 UTC
- **dataset**: interview-briefs@v1 (30 of 30 cases; ground-truth briefs, delegated fields filled with fixed values)
- **model**: ollama/qwen3:8b
- **effort**: none
- **prompts**: plot/outline@5bf166a53226dba3, script/write@e8aa077f745d32f1, script/critic@478bcd704a56a3b5, script/rubric@71716d8039d7e6da
- **rubric**: duration_fit (code), citations (code), must_have_avoid (code), lengths (code), story (model), brief_fit (model), visuals (model), grounded (model)
- **writer/critic rounds (max)**: 3
- **approval**: the first script offered is approved (no revisions)
- **retrieval**: BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a + cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a, Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)

> Note: b07's row was produced before a script-stage change; see Notes.

## Summary

Denominators: 30 cases; 30 scripts offered for approval; 69 writer/critic rounds in those runs.

| metric | value |
|---|---|
| cases run | 30 |
| a script was offered for approval | 30/30 (100%) |
| loop outcome: accepted (needs the critic's uncalibrated pass) | 22/30 (73%) |
| loop outcome: max_rounds | 8/30 (27%) |
| loop outcome: budget | 0/30 (0%) |
| loop outcome: failed | 0/30 (0%) |
| rounds used, mean (offered scripts) | 2.30 |
| scripts that used 1 round(s) | 5/30 (17%) |
| scripts that used 2 round(s) | 11/30 (37%) |
| scripts that used 3 round(s) | 14/30 (47%) |
| rounds rejected by code (critic model not called) | 33/69 (48%) |
| rounds left unjudged (the critic call failed) | 0/69 (0%) |
| provider calls, plot + script (repair calls) | 135 (0) |
| tokens in / out | 199,039 / 47,569 |
| wall seconds total / mean per case | 1359.4 / 45.3 |
| dollars (ledger) | $0.0000 |

## Rubric criteria on the script offered for approval

The round offered for approval in each run (30 scripts). Code criteria are judged in every round; model criteria only when every code criterion passed (27 of 30 offered rounds reached the critic). Scores 1-5. The model-judged criteria (story, brief_fit, visuals, grounded) are the script stage's own critic judging its own writer, on the same model; they are not calibrated against human labels (calibration needs the hand labels). Read them as the stage's self-assessment, not as measured quality.

| criterion | judged by | judged | passed | mean score |
|---|---|---|---|---|
| duration_fit | code | 30 | 30/30 (100%) | 5.00 |
| citations | code | 30 | 30/30 (100%) | 5.00 |
| must_have_avoid | code | 30 | 27/30 (90%) | 4.60 |
| lengths | code | 30 | 30/30 (100%) | 5.00 |
| story | critic model (uncalibrated) | 27 | 26/27 (96%) | 4.56 |
| brief_fit | critic model (uncalibrated) | 27 | 27/27 (100%) | 5.00 |
| visuals | critic model (uncalibrated) | 27 | 26/27 (96%) | 4.89 |
| grounded | critic model (uncalibrated) | 27 | 22/27 (81%) | 4.52 |

## Code rejections by criterion

Over all 69 rounds: rounds in which the code check failed (several can fail in one round). A round rejected by code never reaches the critic model.

| criterion | rounds failed |
|---|---|
| duration_fit | 3/69 (4%) |
| citations | 18/69 (26%) |
| must_have_avoid | 16/69 (23%) |
| lengths | 0/69 (0%) |

## Per case

failed: criteria failed in the round offered for approval.

| case | outcome | rounds | best score | failed | open problems | calls | seconds |
|---|---|---|---|---|---|---|---|
| b01-vague-fox | accepted | 2 | 4.75 | - | 0 | 4 | 30.5 |
| b02-vague-bakery | accepted | 3 | 4.75 | - | 0 | 6 | 50.8 |
| b03-vague-saving | accepted | 1 | 4.75 | - | 0 | 3 | 26.0 |
| b04-vague-music-video | accepted | 2 | 4.75 | - | 0 | 4 | 41.0 |
| b05-vague-birthday | accepted | 1 | 5.00 | - | 0 | 3 | 26.9 |
| b06-vague-ocean | max_rounds | 3 | 4.62 | grounded | 5 | 6 | 76.8 |
| b07-halloween-kids | accepted | 3 | 4.88 | visuals | 2 | 6 | 53.8 |
| b08-portfolio-noir | accepted | 1 | 5.00 | - | 0 | 3 | 32.4 |
| b09-budget-app | max_rounds | 3 | 2.00 | must_have_avoid | 1 | 4 | 30.1 |
| b10-pancakes | max_rounds | 3 | 4.88 | grounded | 2 | 5 | 63.5 |
| b11-running-shoe | accepted | 2 | 5.00 | - | 0 | 4 | 24.1 |
| b12-anniversary | accepted | 1 | 5.00 | - | 0 | 3 | 36.9 |
| b13-yoga-studio | max_rounds | 3 | 2.00 | must_have_avoid | 1 | 4 | 31.6 |
| b14-noir-detective | accepted | 2 | 5.00 | - | 0 | 4 | 52.4 |
| b15-robot-gardener | accepted | 2 | 5.00 | - | 0 | 4 | 46.7 |
| b16-wedding-teaser | accepted | 2 | 4.75 | - | 0 | 4 | 29.4 |
| b17-lighthouse | accepted | 2 | 5.00 | - | 0 | 5 | 65.5 |
| b18-volcano-science | accepted | 3 | 4.75 | - | 0 | 5 | 68.9 |
| b19-coffee-shop | accepted | 2 | 5.00 | - | 0 | 4 | 30.2 |
| b20-photosynthesis | max_rounds | 3 | 2.00 | must_have_avoid | 1 | 4 | 31.0 |
| b21-charity-trees | accepted | 3 | 5.00 | - | 0 | 6 | 61.1 |
| b22-fantasy-trailer | accepted | 2 | 5.00 | - | 0 | 4 | 33.8 |
| b23-horror-podcast | accepted | 3 | 4.75 | - | 0 | 6 | 49.3 |
| b24-apollo | max_rounds | 3 | 4.88 | grounded | 2 | 6 | 80.0 |
| b25-jewellery-loop | accepted | 2 | 4.75 | - | 0 | 4 | 30.3 |
| b26-startup-recruiting | max_rounds | 3 | 4.62 | story, grounded | 5 | 5 | 67.6 |
| b27-complete-fox | accepted | 1 | 4.75 | - | 0 | 3 | 24.2 |
| b28-complete-heron | accepted | 2 | 5.00 | - | 0 | 4 | 29.2 |
| b29-funny-printer | max_rounds | 3 | 4.88 | grounded | 4 | 6 | 49.7 |
| b30-bees-too-long | accepted | 3 | 5.00 | - | 0 | 6 | 85.7 |

## Notes

- **STAGE CHANGED AFTER THIS RUN (read before using b07): these reports were written at 03:02 UTC by the script stage as it was then; at 03:04 UTC `_offered` in studio/stages/script.py was changed to offer the accepted round on a score tie. Applying the current rule to the recorded rounds changes only b07-halloween-kids: round 1 scored 1.5 (code failed duration_fit, citations), round 2 4.875 (the critic failed visuals), round 3 4.875 (accepted, nothing failed). This run offered round 2; the current stage offers round 3. So b07's row ('accepted', failed: visuals, 2 open problems) describes round 2, and the rubric table's visuals 26/27 would be 27/27 under the current stage; no other number changes. The numbers above are left as measured. The round-3 script text was not stored. This report's stamp has no code hash (the generator stamps one since).**
- The model-judged criteria (story, brief_fit, visuals, grounded) are the script stage's own critic judging its own writer, on the same model; they are not calibrated against human labels (calibration needs the hand labels). Read them as the stage's self-assessment, not as measured quality.
