# Keyframes eval: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4, revisions by ollama/qwen3:8b

- **date**: 2026-11-27 15:54 UTC
- **dataset**: interview-briefs@v2 (7 of 21 cases, chosen as: by id, briefs of at most 60 s, the first 1 per brief duration)
- **storyboards**: evals/reports/storyboard-ollama-qwen3-8b-2026-11-27.json (sha256:57ea86de9e08)
- **image model**: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4
- **scorers**: alignment: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, identity: facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415, aesthetic: laion-aesthetic-v2-linearMSE@21dd590f3ccd+openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41, detector: google/owlv2-base-patch16-ensemble@cfd3195ba4ea9592eec887ded089f4c08eff231d, style: yuxi-liu-wired/CSD@cd2dac3ad9398e42906127bc44988a6de47abe68
- **revision model**: ollama/qwen3:8b
- **prompts**: keyframes/revise, keyframes/subject
- **gate**: {"min_alignment": 0.1, "min_character_ratio": 0.6, "min_style_ratio": 0.55, "require_detection": false, "weights": {"alignment": 1.0, "consistency": 1.0, "style": 0.5, "aesthetic": 0.5}, "calibrated": false}
- **config**: {"candidates": 2, "max_attempts": 2, "references_per_character": 3, "long_side": 768}
- **job table**: Postgres schema 'media' (SHOWRUNNER_DATABASE_URL)
- **code**: sha256:fa92e6e494f0 over studio/stages/keyframes.py, studio/prompts/keyframes/*.j2, studio/scoring/*.py, studio/media/*.py

## Gate pass rate and the effect of retries

Denominators: 50 shots in 7 storyboards; a shot passes when one of its candidates passes every gate check. Candidates per attempt: 2; attempts per shot at most 2 (one prompt revision by the LLM from the gate's reasons). 'Fixed by a revision': of the shots whose first-attempt candidates all failed, how many passed later.

| metric | value |
|---|---|
| storyboards (cases chosen / with a storyboard) | 7 / 7 |
| shots | 50 |
| shots passing the gate on the first attempt (before retries) | 27/50 (54%) |
| shots passing after retries (final) | 30/50 (60%) |
| first-attempt failures fixed by a revision | 3/23 (13%) |
| shots kept as the best failing candidate | 20/50 (40%) |
| shots without a keyframe | 0/50 (0%) |
| candidates passing, first attempt / later attempts | 51/100 (51%) / 5/46 (11%) |

## Scores of the accepted keyframes

Accepted: the gate's best passing candidate, or the best failing one when none passed. Identity and style are ratios to the references' own mutual similarity (gate thresholds: alignment >= 0.1, identity >= 0.6x, style >= 0.55x; uncalibrated).

| metric | median [min, max] (n) |
|---|---|
| alignment (SigLIP 2), accepted keyframes | 0.717 [0.000, 1.000] (n=50) |
| alignment, accepted and passed | 0.844 [0.102, 1.000] (n=30) |
| identity ratio per character on screen, accepted | 0.798 [0.022, 1.029] (n=55) |
| character detected on the accepted keyframe | 55/55 (100%) |
| style ratio (CSD), accepted | 0.864 [0.588, 1.039] (n=50) |
| aesthetic (LAION), accepted | 5.838 [4.792, 6.731] (n=50) |

## Why first-attempt candidates failed

A candidate can fail several checks.

| check | candidates failing it / first-attempt candidates |
|---|---|
| alignment | 25/100 (25%) |
| character | 33/100 (33%) |
| style | 1/100 (1%) |

## Work, time and cost

| metric | value |
|---|---|
| images generated (provider calls) / from the job table | 38 / 135 |
| seconds per generated image (ledger latency) | 6.923 [6.844, 20.521] (n=38) |
| prompt revision calls (LLM) | 23 |
| character subject calls (LLM) | 9 |
| shot character names without a bible entry (extras) | 2/57 (4%) |
| wall seconds total | 471 |
| wall seconds per phase | references 20, generate 299, score 117, revise 34 |
| dollars (ledger) | $0.0000 |

## Trajectory assertions (per storyboard, on its events and ledger)

Here only 'a score was recorded before the keyframe was accepted': the eval has no storyboard approval and no budget (local models, $0); 'no media before the approval' and 'within budget' are checked on pipeline runs (the Postgres CLI tests and the live run).

| assertion | storyboards where it held |
|---|---|
| scored_before_accepted | 7/7 (100%) |

## This run against an earlier one

The same metrics from the earlier report's per-case results (its own denominators), e.g. before a fix to the stage.

| metric | earlier: evals/reports/keyframes-ollama-qwen3-8b-2026-11-27-before-query-fix.json | this run |
|---|---|---|
| shots passing on the first attempt | 24/50 (48%) | 27/50 (54%) |
| shots passing after retries | 28/50 (56%) | 30/50 (60%) |
| first-attempt failures fixed by a revision | 4/26 (15%) | 3/23 (13%) |
| first-attempt candidates failing identity | 41/100 (41%) | 33/100 (33%) |
| first-attempt candidates failing alignment | 25/100 (25%) | 25/100 (25%) |
| character detected on the accepted keyframe | 24/55 (44%) | 55/55 (100%) |
| identity ratio, accepted (median) | 0.734 | 0.798 |

## Cases left out

14 of 21 dataset cases left out by the eval's options (the dataset itself is unchanged).

| case | why |
|---|---|
| b05-vague-birthday | 60 s: 1 case(s) of that length already chosen |
| b07-halloween-kids | 30 s: 1 case(s) of that length already chosen |
| b10-pancakes | 30 s: 1 case(s) of that length already chosen |
| b11-running-shoe | 15 s: 1 case(s) of that length already chosen |
| b13-yoga-studio | 45 s: 1 case(s) of that length already chosen |
| b15-robot-gardener | 60 s: 1 case(s) of that length already chosen |
| b16-wedding-teaser | 30 s: 1 case(s) of that length already chosen |
| b19-coffee-shop | 20 s: 1 case(s) of that length already chosen |
| b20-photosynthesis | 45 s: 1 case(s) of that length already chosen |
| b21-charity-trees | 60 s: 1 case(s) of that length already chosen |
| b22-fantasy-trailer | 30 s: 1 case(s) of that length already chosen |
| b23-horror-podcast | 15 s: 1 case(s) of that length already chosen |
| b27-complete-fox | 30 s: 1 case(s) of that length already chosen |
| b29-funny-printer | 30 s: 1 case(s) of that length already chosen |

## Per case

| case | size | shots | characters | pass 1st | pass final | best failing | images | revisions |
|---|---|---|---|---|---|---|---|---|
| b01-vague-fox | 768x432 | 6 | Pip | 6 | 6 | 0 | 0 | 0 |
| b02-vague-bakery | 576x576 | 3 | Baker, Customer | 1 | 1 | 2 | 4 | 2 |
| b03-vague-saving | 432x768 | 12 | Penny | 6 | 8 | 4 | 8 | 6 |
| b04-vague-music-video | 768x432 | 12 | Mara | 5 | 6 | 6 | 12 | 7 |
| b09-budget-app | 576x576 | 6 | Priya | 3 | 3 | 3 | 4 | 3 |
| b25-jewellery-loop | 576x576 | 3 | Silver Necklace, Velvet Pillow | 0 | 0 | 3 | 6 | 3 |
| b26-startup-recruiting | 432x768 | 8 | Dana | 6 | 6 | 2 | 4 | 2 |

## Notes

- The gate's thresholds are uncalibrated defaults and the scorers are models judging another model's images; nothing here is a human judgement (that needs the hand labels).
- Storyboards come from the storyboard eval report (qwen3:8b), including ones whose continuity check did not pass; shots name characters loosely, and names without a bible entry are extras: neither conditioned on nor scored.
- Identity is scored against two reference portraits the candidate was not conditioned on (the first portrait is the FLUX.2 reference image).
- Run note (added by hand after the run): this run follows the detector-query fix (an LLM-named subject per character as the OWLv2 query; boxes under 2% of the frame not taken for the character). Its first-attempt requests are those of the earlier run (same seeds), so those images came from the job table (135 of 173); the rescoring is new, and the revised prompts are new LLM answers, so attempt 2 differs from the earlier run. The earlier run's report is keyframes-ollama-qwen3-8b-2026-11-27-before-query-fix.md (compared in the table above).
