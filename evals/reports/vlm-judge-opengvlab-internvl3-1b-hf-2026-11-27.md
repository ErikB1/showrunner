# VLM judge on the keyframe label set: OpenGVLab/InternVL3-1B-hf

- **date**: 2026-11-27 21:42 UTC
- **label set**: keyframe-labels v1 (180 items, fingerprint a05f26c615eb)
- **model**: OpenGVLab/InternVL3-1B-hf@014c0583a0d4bedf29fbe2dbff4f865eb998e171 bf16 code:97c01155
- **rubric**: fc00a7230a94 (studio/scoring/vlm.py RUBRIC)
- **decoding**: greedy, at most 6 new tokens
- **gate**: {'min_alignment': 0.1, 'min_character_ratio': 0.8, 'min_style_ratio': 0.55, 'require_detection': False, 'weights': {'alignment': 1.0, 'consistency': 1.0, 'style': 0.5, 'aesthetic': 0.5}, 'calibrated': False}
- **code**: sha256:992b935285b2 over evals/vlm_judge.py, studio/scoring/vlm.py

## What was run

Denominator: the 180 items of the label set (keyframe-labels v1); one alignment call per item, two identity calls per expected character (reference first, candidate first), two acceptable calls per item with characters (references first, candidate first; one call when no character is expected). An unparseable reply is counted here and left out of every rate below, never mapped to an answer.

| measure | value |
|---|---|
| items judged | 180/180 (100%) |
| model calls | 1016 |
| model time (sum over items) | 150 s (0.15 s per call) |
| unparseable replies: alignment | 0/180 (0%) |
| unparseable replies: identity | 0/480 (0%) |
| unparseable replies: acceptable | 0/356 (0%) |

## Answer distribution

Combined: the answer when both orders gave it; 'inconsistent' when the two orders parsed and differ; 'unparseable' when either reply did not parse. No human labels are involved: this is what the VLM said, not whether it is right.

| question | n | answers |
|---|---|---|
| alignment (does the image show the prompt?) | 180 | yes 146/180 (81%), partly 4/180 (2%), no 30/180 (17%) |
| identity per character (both orders combined) | 240 | yes 109/240 (45%), no 51/240 (21%), absent 2/240 (1%), inconsistent 78/240 (32%) |
| acceptable as the keyframe (both orders combined) | 180 | yes 180/180 (100%), no 0/180 (0%) |

## Does the judge discriminate? 'yes' share and P(yes)

Per model call (both orders counted). A question where at least 90% of the parsed answers are 'yes' is marked NOT DISCRIMINATING: its answers say little about the item, and its kappa against any rater will sit near 0. P(yes): the first reply token's probability of the 'yes' answer (alignment: 'all'), renormalised over the answer options; a graded score even where the greedy answer is always 'yes'. The AUC ranks items by their mean P(yes) against the current gate's check (pass = positive): like the agreement table below, a comparison of two machine raters, NOT a calibration.

| question | 'yes' among parsed calls | calls with P(yes) | P(yes) mean / median | options' share of the first token | AUC of P(yes) vs the gate's check (descriptive) |
|---|---|---|---|---|---|
| alignment | 146/180 (81%) | 180 | 0.549 / 0.567 | 0.995 | 0.620 (n=180) |
| identity | 291/480 (61%) | 480 | 0.454 / 0.452 | 0.885 | 0.790 (n=240) |
| acceptable | 356/356 (100%) NOT DISCRIMINATING | 356 | 0.922 / 0.924 | 0.999 | 0.620 (n=180) |

## Order-swap check (reference vs candidate)

Each ordered pair is asked twice as two real model calls: reference image first, then candidate first. Flip rate: the two parsed answers differ (out of the pairs where both parsed; Wilson 95% interval, treating pairs as independent, which items of one story are not). The 'yes' rates per order show a position preference: equal rates mean the order does not move the answer on balance. The pairwise A/B check is in the pairwise report.

| question | ordered pairs | both orders parsed | flip rate | 'yes' with the reference first | 'yes' with the candidate first |
|---|---|---|---|---|---|
| identity (per character) | 240 | 240 | 78/240 (32%, 95% CI 27-39%) | 178/240 (74%) | 113/240 (47%) |
| acceptable (per item with characters) | 176 | 176 | 0/176 (0%, 95% CI 0-2%) | 176/176 (100%) | 176/176 (100%) |

## Agreement with the current gate: descriptive, NOT a calibration

The gate (default thresholds on the items' current scores) is itself uncalibrated: agreement here says how alike two machine raters are, not how right either is. The label set over-samples gate failures by design (strata in the manifest's sampling), so these rates are not the pipeline's rates either. Items whose combined answer is inconsistent or unparseable are left out (n says how many remain).

| comparison | n | agree | kappa (VLM vs gate) | confusion | note |
|---|---|---|---|---|---|
| acceptable vs the gate's pass | 180 | 73/180 (41%) | 0.000 | VLM yes & gate pass 73, VLM yes & gate fail 107, VLM no & gate pass 0, VLM no & gate fail 0 | VLM answer: both orders agree |
| alignment 'yes' vs the alignment check | 180 | 116/180 (64%) | 0.087 | VLM yes & gate pass 102, VLM yes & gate fail 44, VLM no & gate pass 20, VLM no & gate fail 14 | 'partly' and 'no' count as not yes |
| identity 'yes' vs the character checks | 162 | 128/162 (79%) | 0.489 | VLM yes & gate pass 99, VLM yes & gate fail 10, VLM no & gate pass 24, VLM no & gate fail 29 | per character, both orders agree; 'absent' counts as not yes |

## Calibration against the hand labels

Trial labels (labels-trial.jsonl, every line test: true) are not results and are not read. Until hand labels exist, this VLM judge is uncalibrated.

| measure | status |
|---|---|
| Cohen's kappa, VLM 'acceptable' vs the hand labels | waits for the hand labels: labels.jsonl does not exist yet |

## Notes

- NOT DISCRIMINATING on acceptable: at least 90% of the parsed answers are 'yes'. The greedy answers of this judge say little there; P(yes) in the 'Does the judge discriminate?' table is the graded alternative.
- ORDER BIAS on identity: 'yes' 178/240 with the reference first vs 113/240 with the candidate first; 78/240 pairs flip with the order.
- Verdicts: evals/datasets/keyframe-labels/vlm-verdicts.jsonl (180 items for this model and rubric fc00a7230a94; 0 judged in this run, the others read from the file; made 2026-11-27T21:19:29Z to 2026-11-27T21:21:55Z, 150 s of model time).
- The judge sees the candidate, the shot prompt, the character names and one reference picture per character; never scores, gate verdicts, strata, digests or file names (studio/scoring/vlm.py).
- Model choice (2026-11-27, cached models only, no downloads; probes on the CPU on three label-set items with obvious answers: an 'empty road' prompt whose image shows a woman on the road, a fisherman with his dog, a piggy bank): HuggingFaceTB/SmolVLM-500M-Instruct loads and takes two images (0.7-1.2 s per call on the CPU) but answered 'Yes.' to all six questions, the empty road included: no discrimination. OpenGVLab/InternVL3-1B-hf loads natively (its processor wants torchvision, which the media extra does not have, so the prompt is built in studio/scoring/vlm.py as the processor would), takes several images, 2-5 s per call on the CPU, and answered 'No' to the empty road: chosen. OpenGVLab/InternVL2-1B: the cached snapshot lacks its remote modelling code (modeling_internvl_chat.py), so it cannot load offline. AIDC-AI/Ovis2-1B: its remote code registers a config name ('aimv2') transformers 5.24 already has, so it does not load. Wording (CPU probes, 10 label-set items): asked 'yes, partly, or no', InternVL3 replied 'Yes, partly.' to most items (unparseable); two firmer one-word wordings made it say 'Yes' to all ten, the empty road included; asked how much of the prompt the image shows ('all, some, or none'), its replies parsed and followed the alignment score (None on the four items scored below 0.2, All on the high ones): kept, mapped to yes / partly / no. Two A/B wordings for the pairwise question (question before the images; 'first or second') picked one position in nearly every call; the order-swap check is what exposes that.
