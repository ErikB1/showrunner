# Keyframes eval (BEFORE the detector-query fix): flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4, revisions by ollama/qwen3:8b

- **date**: 2026-11-27 15:14 UTC
- **dataset**: interview-briefs@v1 (7 of 30 cases, chosen as: by id, briefs of at most 60 s, the first 1 per brief duration)
- **storyboards**: evals/reports/storyboard-ollama-qwen3-8b-2026-11-27.json (sha256:57ea86de9e08)
- **image model**: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4
- **scorers**: alignment: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, identity: facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415, aesthetic: laion-aesthetic-v2-linearMSE@21dd590f3ccd+openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41, detector: google/owlv2-base-patch16-ensemble@cfd3195ba4ea9592eec887ded089f4c08eff231d, style: yuxi-liu-wired/CSD@cd2dac3ad9398e42906127bc44988a6de47abe68
- **revision model**: ollama/qwen3:8b
- **prompt**: keyframes/revise
- **gate**: {"min_alignment": 0.1, "min_character_ratio": 0.6, "min_style_ratio": 0.55, "require_detection": false, "weights": {"alignment": 1.0, "consistency": 1.0, "style": 0.5, "aesthetic": 0.5}, "calibrated": false}
- **config**: {"candidates": 2, "max_attempts": 2, "references_per_character": 3, "long_side": 768}
- **job table**: Postgres schema 'media' (SHOWRUNNER_DATABASE_URL)
- **code**: sha256:aa0add65cf52 over studio/stages/keyframes.py, studio/scoring/*.py, studio/media/*.py

## Gate pass rate and the effect of retries

Denominators: 50 shots in 7 storyboards; a shot passes when one of its candidates passes every gate check. Candidates per attempt: 2; attempts per shot at most 2 (one prompt revision by the LLM from the gate's reasons). 'Fixed by a revision': of the shots whose first-attempt candidates all failed, how many passed later.

| metric | value |
|---|---|
| storyboards (cases chosen / with a storyboard) | 7 / 7 |
| shots | 50 |
| shots passing the gate on the first attempt (before retries) | 24/50 (48%) |
| shots passing after retries (final) | 28/50 (56%) |
| first-attempt failures fixed by a revision | 4/26 (15%) |
| shots kept as the best failing candidate | 22/50 (44%) |
| shots without a keyframe | 0/50 (0%) |
| candidates passing, first attempt / later attempts | 44/100 (44%) / 8/52 (15%) |

## Scores of the accepted keyframes

Accepted: the gate's best passing candidate, or the best failing one when none passed. Identity and style are ratios to the references' own mutual similarity (gate thresholds: alignment >= 0.1, identity >= 0.6x, style >= 0.55x; uncalibrated).

| metric | median [min, max] (n) |
|---|---|
| alignment (SigLIP 2), accepted keyframes | 0.811 [0.000, 1.000] (n=50) |
| alignment, accepted and passed | 0.844 [0.102, 1.000] (n=28) |
| identity ratio per character on screen, accepted | 0.734 [0.061, 0.957] (n=55) |
| character detected on the accepted keyframe | 24/55 (44%) |
| style ratio (CSD), accepted | 0.851 [0.650, 1.039] (n=50) |
| aesthetic (LAION), accepted | 5.850 [4.796, 6.731] (n=50) |

## Why first-attempt candidates failed

A candidate can fail several checks.

| check | candidates failing it / first-attempt candidates |
|---|---|
| alignment | 25/100 (25%) |
| character | 41/100 (41%) |
| style | 1/100 (1%) |

## Work, time and cost

| metric | value |
|---|---|
| images generated (provider calls) / from the job table | 104 / 75 |
| seconds per generated image (ledger latency) | 6.794 [6.674, 44.871] (n=104) |
| prompt revision calls (LLM) | 26 |
| shot character names without a bible entry (extras) | 2/57 (4%) |
| wall seconds total | 947 |
| wall seconds per phase | references 0, generate 794, score 112, revise 40 |
| dollars (ledger) | $0.0000 |

## Trajectory assertions (per storyboard, on its events and ledger)

Here only 'a score was recorded before the keyframe was accepted': the eval has no storyboard approval and no budget (local models, $0); 'no media before the approval' and 'within budget' are checked on pipeline runs (the Postgres CLI tests and the live run).

| assertion | storyboards where it held |
|---|---|
| scored_before_accepted | 7/7 (100%) |

## Cases left out

23 of 30 dataset cases left out by the eval's options (the dataset itself is unchanged).

| case | why |
|---|---|
| b05-vague-birthday | 60 s: 1 case(s) of that length already chosen |
| b06-vague-ocean | 120 s video: longer than --max-seconds 60 |
| b07-halloween-kids | 30 s: 1 case(s) of that length already chosen |
| b08-portfolio-noir | 180 s video: longer than --max-seconds 60 |
| b10-pancakes | 30 s: 1 case(s) of that length already chosen |
| b11-running-shoe | 15 s: 1 case(s) of that length already chosen |
| b12-anniversary | 90 s video: longer than --max-seconds 60 |
| b13-yoga-studio | 45 s: 1 case(s) of that length already chosen |
| b14-noir-detective | 120 s video: longer than --max-seconds 60 |
| b15-robot-gardener | 60 s: 1 case(s) of that length already chosen |
| b16-wedding-teaser | 30 s: 1 case(s) of that length already chosen |
| b17-lighthouse | 90 s video: longer than --max-seconds 60 |
| b18-volcano-science | 150 s video: longer than --max-seconds 60 |
| b19-coffee-shop | 20 s: 1 case(s) of that length already chosen |
| b20-photosynthesis | 45 s: 1 case(s) of that length already chosen |
| b21-charity-trees | 60 s: 1 case(s) of that length already chosen |
| b22-fantasy-trailer | 30 s: 1 case(s) of that length already chosen |
| b23-horror-podcast | 15 s: 1 case(s) of that length already chosen |
| b24-apollo | 120 s video: longer than --max-seconds 60 |
| b27-complete-fox | 30 s: 1 case(s) of that length already chosen |
| b28-complete-heron | 90 s video: longer than --max-seconds 60 |
| b29-funny-printer | 30 s: 1 case(s) of that length already chosen |
| b30-bees-too-long | 180 s video: longer than --max-seconds 60 |

## Per case

| case | size | shots | characters | pass 1st | pass final | best failing | images | revisions |
|---|---|---|---|---|---|---|---|---|
| b01-vague-fox | 768x432 | 6 | Pip | 6 | 6 | 0 | 0 | 0 |
| b02-vague-bakery | 576x576 | 3 | Baker, Customer | 0 | 1 | 2 | 6 | 3 |
| b03-vague-saving | 432x768 | 12 | Penny | 6 | 9 | 3 | 12 | 6 |
| b04-vague-music-video | 768x432 | 12 | Mara | 4 | 4 | 8 | 34 | 8 |
| b09-budget-app | 576x576 | 6 | Priya | 3 | 3 | 3 | 18 | 3 |
| b25-jewellery-loop | 576x576 | 3 | Silver Necklace, Velvet Pillow | 0 | 0 | 3 | 12 | 3 |
| b26-startup-recruiting | 432x768 | 8 | Dana | 5 | 5 | 3 | 22 | 3 |

## Notes

- The gate's thresholds are uncalibrated defaults and the scorers are models judging another model's images; nothing here is a human judgement (that needs the hand labels).
- Storyboards come from the storyboard eval report (qwen3:8b), including ones whose continuity check did not pass; shots name characters loosely, and names without a bible entry are extras: neither conditioned on nor scored.
- Identity is scored against two reference portraits the candidate was not conditioned on (the first portrait is the FLUX.2 reference image).
- Run note (added by hand after the run): the run was started at 18:58 after two interrupted runs of the same command family (scope decisions: first no videos of 120 s or more, then at most 60 s). The 75 images 'from the job table' were made by the interrupted runs for identical requests (deterministic seeds; references unchanged by the review fixes, candidates by the run just before this one, on the same code), so 'images generated' undercounts this eval's images: 179 images in all (104 + 75), and seconds per image are of the 104 generated in this run. Wall time therefore also understates a cold run.
- Run note (added by hand): looking at the images, most gate failures are on identity and several are false negatives. In b04 the same woman in the same yellow coat fails at 0.41x when the detector finds no box (the whole frame, with a road, is compared with plain-background portraits) and passes at 0.90x in a similar frame. In b25 the 'characters' are objects (a necklace, a pillow), and the necklace scores 0.21-0.24x on clean product shots. The revision prompt cannot fix pose, framing or detection, which matches only 4 of 26 failing shots fixed by a revision.
