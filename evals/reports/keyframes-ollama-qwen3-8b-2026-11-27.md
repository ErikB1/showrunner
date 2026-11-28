# Keyframes eval: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4, revisions by ollama/qwen3:8b

- **date**: 2026-11-27 16:58 UTC
- **dataset**: interview-briefs@v2 (7 of 21 cases, chosen as: by id, briefs of at most 60 s, the first 1 per brief duration)
- **storyboards**: evals/reports/storyboard-ollama-qwen3-8b-2026-11-27.json (sha256:57ea86de9e08)
- **image model**: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4
- **scorers**: alignment: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, identity: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, aesthetic: laion-aesthetic-v2-linearMSE@21dd590f3ccd+openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41, detector: google/owlv2-base-patch16-ensemble@cfd3195ba4ea9592eec887ded089f4c08eff231d, style: yuxi-liu-wired/CSD@cd2dac3ad9398e42906127bc44988a6de47abe68
- **revision model**: ollama/qwen3:8b
- **prompts**: keyframes/revise, keyframes/subject
- **gate**: {"min_alignment": 0.1, "min_character_ratio": 0.8, "min_style_ratio": 0.55, "require_detection": false, "weights": {"alignment": 1.0, "consistency": 1.0, "style": 0.5, "aesthetic": 0.5}, "calibrated": false}
- **config**: {"candidates": 2, "max_attempts": 2, "references_per_character": 3, "long_side": 768}
- **job table**: Postgres schema 'media' (SHOWRUNNER_DATABASE_URL)
- **code**: sha256:120b61068dda over studio/stages/keyframes.py, studio/prompts/keyframes/*.j2, studio/scoring/*.py, studio/media/*.py

## Gate pass rate and the effect of retries

Denominators: 50 shots in 7 storyboards; a shot passes when one of its candidates passes every gate check. Candidates per attempt: 2; attempts per shot at most 2 (one prompt revision by the LLM from the gate's reasons, none when only identity failed). 'Fixed by a revision': of the shots whose first-attempt candidates all failed and that got a revision, how many passed later.

| metric | value |
|---|---|
| storyboards (cases chosen / with a storyboard) | 7 / 7 |
| shots | 50 |
| shots passing the gate on the first attempt (before retries) | 33/50 (66%) |
| shots passing after retries (final) | 38/50 (76%) |
| first-attempt failures fixed by a revision | 5/12 (42%) |
| first-attempt failures not revised (only identity failed) | 5/17 (29%) |
| shots kept as the best failing candidate | 12/50 (24%) |
| shots without a keyframe | 0/50 (0%) |
| candidates passing, first attempt / later attempts | 62/100 (62%) / 10/24 (42%) |

## Scores of the accepted keyframes

Accepted: the gate's best passing candidate, or the best failing one when none passed. Identity and style are ratios to the references' own mutual similarity (gate thresholds: alignment >= 0.1, identity >= 0.8x, style >= 0.55x; uncalibrated).

| metric | median [min, max] (n) |
|---|---|
| alignment (SigLIP 2), accepted keyframes | 0.742 [0.000, 1.000] (n=50) |
| alignment, accepted and passed | 0.851 [0.102, 1.000] (n=38) |
| identity ratio per character on screen, accepted | 0.918 [0.667, 0.999] (n=55) |
| character detected on the accepted keyframe | 55/55 (100%) |
| style ratio (CSD), accepted | 0.859 [0.588, 1.039] (n=50) |
| aesthetic (LAION), accepted | 5.825 [4.793, 6.731] (n=50) |

## Why first-attempt candidates failed

A candidate can fail several checks.

| check | candidates failing it / first-attempt candidates |
|---|---|
| alignment | 25/100 (25%) |
| character | 15/100 (15%) |
| style | 1/100 (1%) |

## Work, time and cost

| metric | value |
|---|---|
| images generated (provider calls) / from the job table | 20 / 131 |
| seconds per generated image (ledger latency) | 6.947 [6.874, 21.137] (n=20) |
| prompt revision calls (LLM) | 12 |
| character subject calls (LLM) | 9 |
| shot character names without a bible entry (extras) | 2/57 (4%) |
| wall seconds total | 290 |
| wall seconds per phase | subjects 8, references 0, generate 157, score 103, revise 22 |
| dollars (ledger) | $0.0000 |

## Trajectory assertions (per storyboard, on its events and ledger)

Here only 'a score was recorded before the keyframe was accepted': the eval has no storyboard approval and no budget (local models, $0); 'no media before the approval' and 'within budget' are checked on pipeline runs (the Postgres CLI tests and the live run).

| assertion | storyboards where it held |
|---|---|
| scored_before_accepted | 7/7 (100%) |

## This run against an earlier one

The same metrics from the earlier report's per-case results (its own denominators), e.g. before a fix to the stage.

| metric | earlier: evals/reports/keyframes-ollama-qwen3-8b-2026-11-27-before-identity-fix.json | this run |
|---|---|---|
| shots passing on the first attempt | 27/50 (54%) | 33/50 (66%) |
| shots passing after retries | 30/50 (60%) | 38/50 (76%) |
| first-attempt failures fixed by a revision | 3/23 (13%) | 5/12 (42%) |
| first-attempt failures ended without a revision (only identity failed) | 0/23 (0%) | 5/17 (29%) |
| first-attempt candidates failing identity | 33/100 (33%) | 15/100 (15%) |
| first-attempt candidates failing alignment | 25/100 (25%) | 25/100 (25%) |
| character detected on the accepted keyframe | 55/55 (100%) | 55/55 (100%) |
| identity ratio, accepted (median) | 0.798 | 0.918 |

## Identity features side by side: person versus person

Every scored candidate of this run, cropped by the detector as the gate does, against its own on-screen characters' references (own) and against every person character of the other storyboards (other: another person from another story, so another style too; only candidates showing a person). Persons: detector queries with a word such as woman, man, boy. Ratios to the references' mutual similarity, each feature set at the threshold the gate used it with. 'Own' is what the image model was asked for and conditioned on, not a human label: some own candidates may really not show the character.

| features | own / other (person crops) | AUC | threshold | own pass | other-person pass | other-person max | own pass, all characters |
|---|---|---|---|---|---|---|---|
| google/siglip2-base-patch16-384 (the gate's) | 68 / 204 | 0.969 | 0.8 | 57/68 (84%) | 0/204 (0%) | 0.773 | 116/136 (85%) |
| facebook/dinov2-base (before the fix) | 68 / 204 | 0.934 | 0.6 | 31/68 (46%) | 0/204 (0%) | 0.399 | 92/136 (68%) |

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
| b02-vague-bakery | 576x576 | 3 | Baker, Customer | 1 | 1 | 2 | 2 | 1 |
| b03-vague-saving | 432x768 | 12 | Penny | 6 | 9 | 3 | 8 | 6 |
| b04-vague-music-video | 768x432 | 12 | Mara | 9 | 11 | 1 | 6 | 3 |
| b09-budget-app | 576x576 | 6 | Priya | 4 | 4 | 2 | 2 | 1 |
| b25-jewellery-loop | 576x576 | 3 | Silver Necklace, Velvet Pillow | 0 | 0 | 3 | 0 | 0 |
| b26-startup-recruiting | 432x768 | 8 | Dana | 7 | 7 | 1 | 2 | 1 |

## Notes

- The gate's thresholds are uncalibrated defaults and the scorers are models judging another model's images; nothing here is a human judgement (that needs the hand labels).
- Storyboards come from the storyboard eval report (qwen3:8b), including ones whose continuity check did not pass; shots name characters loosely, and names without a bible entry are extras: neither conditioned on nor scored.
- Identity is scored against two reference portraits the candidate was not conditioned on (the first portrait is the FLUX.2 reference image).
- Run note (added by hand after the run): this run follows the identity fix of 2026-11-27 (identity features SigLIP 2 image embeddings of the crops instead of DINOv2, threshold 0.8x instead of 0.6x; no prompt revision when only identity failed). Every first-attempt request is the earlier run's (same references, prompts, seeds), so those 100 images came from the job table and the first-attempt numbers differ by the scoring alone; attempt-2 prompts are new LLM answers. The earlier run's report is keyframes-ollama-qwen3-8b-2026-11-27-before-identity-fix.md (compared above). Two detector queries differ from that run (new LLM answers: b02 Baker 'woman' -> 'baker', b04 Mara 'woman' -> 'young woman'); re-scoring both cases' first-attempt candidates with the old queries changes no shot outcome, with either feature set (checked in an independent review). The person-versus-person table counts 4 persons (Customer, Mara, Priya, Dana: 68 own crops, 204 other-person crops); Baker's query 'baker' has no person word, so Baker is in neither side. Its highest other-person ratio (0.773) is close to the 0.8 threshold: little margin.
