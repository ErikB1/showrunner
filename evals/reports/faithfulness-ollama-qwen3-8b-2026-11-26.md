# Faithfulness eval: ollama/qwen3:8b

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

Denominators: 30 cases; 30 scripts; 147 scenes; 160 citation entries; 90 passages retrieved across those runs. What this measures: whether each script cites only passages retrieved for its run (validity; true by construction, since the stage refuses to offer a script that does not), how much of the script cites anything and how much of the retrieved material is cited (coverage), and the critic model's own 'grounded' judgement. What it does not measure: whether a cited passage actually supports the scene that cites it. No independent judge or human label checks that yet; 'grounded' is the stage's critic judging its own writer, uncalibrated (calibration needs the hand labels).

| metric | value |
|---|---|
| scripts offered (denominator for the rest) | 30/30 (100%) |
| citation validity: cited numbers that are retrieved passages | 160/160 (100%) |
| scripts citing at least one passage | 30/30 (100%) |
| scenes with at least one citation | 145/147 (99%) |
| retrieved passages cited by the script | 62/90 (69%) |
| critic 'grounded' passed (uncalibrated; of offered rounds that reached the critic) | 22/27 (81%) |
| critic 'grounded' mean score, 1-5 (uncalibrated) | 4.52 |

## Per case

| case | scenes cited | retrieved cited | valid citations | grounded |
|---|---|---|---|---|
| b01-vague-fox | 3/3 | 1/3 | 3/3 | 5 (passed) |
| b02-vague-bakery | 3/3 | 2/3 | 5/5 | 4 (passed) |
| b03-vague-saving | 4/4 | 2/3 | 5/5 | 4 (passed) |
| b04-vague-music-video | 6/6 | 3/3 | 6/6 | 4 (passed) |
| b05-vague-birthday | 6/6 | 3/3 | 8/8 | 5 (passed) |
| b06-vague-ocean | 8/8 | 1/3 | 8/8 | 3 (failed) |
| b07-halloween-kids | 3/3 | 3/3 | 3/3 | 5 (passed) |
| b08-portfolio-noir | 8/8 | 2/3 | 8/8 | 5 (passed) |
| b09-budget-app | 3/3 | 2/3 | 4/4 | not judged |
| b10-pancakes | 3/3 | 3/3 | 3/3 | 4 (failed) |
| b11-running-shoe | 3/3 | 3/3 | 4/4 | 5 (passed) |
| b12-anniversary | 8/8 | 3/3 | 10/10 | 5 (passed) |
| b13-yoga-studio | 4/4 | 2/3 | 4/4 | not judged |
| b14-noir-detective | 8/8 | 2/3 | 8/8 | 5 (passed) |
| b15-robot-gardener | 6/6 | 3/3 | 6/6 | 5 (passed) |
| b16-wedding-teaser | 3/3 | 1/3 | 3/3 | 4 (passed) |
| b17-lighthouse | 7/8 | 3/3 | 7/7 | 5 (passed) |
| b18-volcano-science | 8/8 | 3/3 | 8/8 | 4 (passed) |
| b19-coffee-shop | 3/3 | 2/3 | 3/3 | 5 (passed) |
| b20-photosynthesis | 4/4 | 1/3 | 4/4 | not judged |
| b21-charity-trees | 5/6 | 2/3 | 5/5 | 5 (passed) |
| b22-fantasy-trailer | 3/3 | 2/3 | 6/6 | 5 (passed) |
| b23-horror-podcast | 3/3 | 3/3 | 4/4 | 4 (passed) |
| b24-apollo | 8/8 | 2/3 | 8/8 | 4 (failed) |
| b25-jewellery-loop | 3/3 | 1/3 | 3/3 | 5 (passed) |
| b26-startup-recruiting | 4/4 | 1/3 | 4/4 | 4 (failed) |
| b27-complete-fox | 3/3 | 2/3 | 4/4 | 4 (passed) |
| b28-complete-heron | 4/4 | 1/3 | 4/4 | 5 (passed) |
| b29-funny-printer | 3/3 | 2/3 | 4/4 | 4 (failed) |
| b30-bees-too-long | 8/8 | 1/3 | 8/8 | 5 (passed) |

## Notes

- **STAGE CHANGED AFTER THIS RUN (read before using b07): these reports were written at 03:02 UTC by the script stage as it was then; at 03:04 UTC `_offered` in studio/stages/script.py was changed to offer the accepted round on a score tie. Applying the current rule to the recorded rounds changes only b07-halloween-kids: round 1 scored 1.5 (code failed duration_fit, citations), round 2 4.875 (the critic failed visuals), round 3 4.875 (accepted, nothing failed). This run offered round 2; the current stage offers round 3. So b07's row here describes the round-2 script; the round-3 script text was not stored, so its citation counts under the current stage are unknown (its grounded result would still be passed: round 3 was accepted). The numbers above are left as measured. This report's stamp has no code hash (the generator stamps one since).**
- What this measures: whether each script cites only passages retrieved for its run (validity; true by construction, since the stage refuses to offer a script that does not), how much of the script cites anything and how much of the retrieved material is cited (coverage), and the critic model's own 'grounded' judgement. What it does not measure: whether a cited passage actually supports the scene that cites it. No independent judge or human label checks that yet; 'grounded' is the stage's critic judging its own writer, uncalibrated (calibration needs the hand labels).
