# Pairwise keyframe versions by the VLM judge, Bradley-Terry: OpenGVLab/InternVL3-1B-hf

- **date**: 2026-11-27 21:42 UTC
- **set**: keyframe-pairwise v1 (50 shots, 7 briefs; from evals/reports/keyframes-ollama-qwen3-8b-2026-11-27.json)
- **model**: OpenGVLab/InternVL3-1B-hf@014c0583a0d4bedf29fbe2dbff4f865eb998e171 bf16 code:97c01155
- **rubric**: fc00a7230a94 (studio/scoring/vlm.py RUBRIC)
- **code**: sha256:c9605da2ebe5 over evals/pairwise.py, evals/vlm_judge.py, studio/scoring/vlm.py

## Versions compared

Denominator: 50 shots in 7 briefs (the keyframes eval of 2026-11-27 16:58 UTC). Distinct keyframes per shot across the three versions: 1 distinct in 15 shots, 2 distinct in 31 shots, 3 distinct in 4 shots. The gate column is context for the reader; the judge never sees it.

| version | keeps | kept keyframe passed the gate (stored verdict) |
|---|---|---|
| A | no gate: the first candidate of attempt 1 | 32/50 (64%) |
| B | aesthetic ranking, no gate: the attempt-1 candidate with the higher aesthetic score | 32/50 (64%) |
| C | the gate: the keyframe it accepted after its retries | 38/50 (76%) |

## Pairwise outcomes per pair of versions

A comparison: the two versions kept different images and both orders of the VLM's question parsed. A win: both orders picked that image. A tie: the orders disagree (each picked the image in the same position), counted as half a win each in the Bradley-Terry fit. Where two versions keep the same image no comparison exists.

| pair | shots | same image (not compared) | no verdict | unparseable | comparisons | first wins | second wins | tie (orders disagree) |
|---|---|---|---|---|---|---|---|---|
| A vs B | 50 | 20 | 0 | 0 | 30 | 0 | 0 | 30 |
| A vs C | 50 | 27 | 0 | 0 | 23 | 0 | 0 | 23 |
| B vs C | 50 | 29 | 0 | 0 | 21 | 0 | 0 | 21 |

## Order-swap check (image A vs image B)

Each distinct image pair is asked twice, as two real model calls with the images in both positions. First-position rate: out of the parsed calls (50% = no position preference). Flip rate: out of the pairs whose two replies both parsed; a flip is a pair where the judge picked by position. Wilson intervals treat calls / pairs as independent (they are not quite: pairs share briefs).

| measure | value |
|---|---|
| distinct image pairs judged (both orders asked) | 43 |
| model calls / unparseable | 86 / 0 |
| first position (A) picked | 86/86 (100%), 95% CI 96-100% |
| flip rate (orders disagree) | 43/43 (100%), 95% CI 92-100% |
| P(first position) from the first reply token, mean over calls | 0.719 (n=86) |

## Graded preference, position-averaged

Per comparison: P(image) = the mean of its first-token probability when shown first and when shown second (renormalised over A / B), which cancels a constant position preference. 0.5: no preference. Same comparisons as above (identical images excluded).

| pair | comparisons with probabilities | mean P(second version's image is better) | second version's image above 0.5 |
|---|---|---|---|
| A vs B | 30 | 0.498 | 8/30 (27%) |
| A vs C | 23 | 0.498 | 7/23 (30%) |
| B vs C | 21 | 0.499 | 5/21 (24%) |

## Bradley-Terry strengths (log scale, version A = 0)

Fitted on 74 comparisons (0 without ties; 31 of them repeat another comparison's image pair in the same shot, where two versions keep the same image, so the effective number of independent judgements is 43) from 7 of 7 briefs. MLE: the plain maximum-likelihood fit (MM iteration), or why it has no finite value. Regularised: 1 virtual tie per pair of versions, which pulls strengths toward equal and always has a finite fit; the intervals resample whole briefs with replacement and refit it (comparisons within a brief are not independent). With so few briefs the intervals are wide and the percentile bootstrap is rough. Positive: preferred to A by the VLM. WARNING: the judge picked one position in at least 90% of its calls, so nearly every comparison is a position tie: strengths near 0 here mean the judge did not tell the images apart, NOT that the versions are equal.

| version | MLE | regularised [95% CI, 2000 brief resamples] | P(beats A), regularised | MLE without ties | regularised without ties [95% CI] |
|---|---|---|---|---|---|
| A | +0.00 | +0.00 [+0.00, +0.00] | - | n/a (no decisive comparison) | n/a (no decisive comparison) |
| B | +0.00 | +0.00 [+0.00, +0.00] | 0.50 | n/a (no decisive comparison) | n/a (no decisive comparison) |
| C | +0.00 | +0.00 [+0.00, +0.00] | 0.50 | n/a (no decisive comparison) | n/a (no decisive comparison) |

## Notes

- POSITION-DRIVEN: the judge picked the first image in 86/86 (100%) of its parsed calls; its A/B answers do not compare the images, and the Bradley-Terry table is made of position ties.
- The VLM judge is uncalibrated until the hand labels exist (python -m evals.run judges adds its kappa then): these are a 1B VLM's preferences, not human ones.
- Scale: 7 briefs (50 shots), below the plan's ~15 briefs: the keyframes eval ran 7 briefs; the label-set pool's pipeline runs have no recorded per-shot version history to rebuild A / B / C from.
- Images: existing candidates of the keyframes eval only; nothing was generated. Verdicts: evals/datasets/keyframe-pairwise/vlm-verdicts.jsonl (0 calls made in this run, the others read from the file, made by an earlier --vlm-run).
- The judge sees the shot's attempt-1 prompt, the character names, one reference picture per character and the two images as A / B; never the versions, scores or gate verdicts.
