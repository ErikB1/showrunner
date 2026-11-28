# Keyframe scorer validation: SigLIP 2, DINOv2 + OWLv2, CSD, LAION aesthetic

- **date**: 2026-11-27 13:35 UTC
- **dataset**: generated: 4 characters x 4 settings (watercolour), 3 reference portraits each, 8 3D-render scenes, 8 + 8 conditioning pairs; 52 images
- **image model**: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4
- **scorers**: alignment: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, identity: facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415, detector: google/owlv2-base-patch16-ensemble@cfd3195ba4ea9592eec887ded089f4c08eff231d, style: yuxi-liu-wired/CSD@cd2dac3ad9398e42906127bc44988a6de47abe68, aesthetic: laion-aesthetic-v2-linearMSE@21dd590f3ccd+openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41
- **code**: sha256:f545b9137740 over studio/scoring/*.py, studio/media/flux2.py, evals/scoring.py

## Generation (FLUX.2 klein 4B, GGUF Q6_K + NF4 text encoder)

Peak VRAM allocated by torch over the generated images: 7328 MiB (excludes the CUDA context). Determinism, over 4 scenes: identical bytes when regenerated in one process (the second time after unload + reload) 4/4; identical to the copy stored by an earlier process 0/4, mean absolute pixel difference to it 0.01 (max 2), 0.02 (max 2), 0.01 (max 2), 0.01 (max 2) levels of 255. Images cached by request key, so a rerun only regenerates what is missing (times are those of the run that generated each image).

| setting | images | seconds: median [min, max] |
|---|---|---|
| 768x768, 4 steps | 44 | 6.355 [6.290, 6.641] |
| 768x768, 4 steps, 1 reference image | 8 | 10.404 [10.366, 10.576] |
| 512x512, 4 steps | 1 | 4.108 (peak 6791.7 MiB) |
| 1024x576, 4 steps | 1 | 6.403 (peak 7336.4 MiB) |

## Alignment (SigLIP 2 match probability)

Positives: each watercolour scene image with its own prompt. Negatives: the same image with another scene's prompt. AUC = P(own prompt scores higher). Own-prompt scores: median [min, max] 1.000 [0.988, 1.000]; other prompts: 0.000 [0.000, 0.940].

| negatives | positives / negatives | AUC |
|---|---|---|
| any other scene prompt | 16 / 240 | 1.000 |
| same character, other setting | 16 / 48 | 1.000 |
| same setting, other character | 16 / 48 | 1.000 |

## Alignment floor: share of pairs at or above it

| floor | own prompt | same character, other setting | same setting, other character | any other prompt |
|---|---|---|---|---|
| 0.02 | 16/16 | 34/48 | 2/48 | 36/240 |
| 0.1 (default) | 16/16 | 24/48 | 0/48 | 24/240 |
| 0.3 | 16/16 | 9/48 | 0/48 | 9/240 |
| 0.5 | 16/16 | 4/48 | 0/48 | 4/240 |

## Character identity (ratio to the references' mutual similarity)

Each of the 16 watercolour scenes is scored against its own character's 3 reference portraits (positive) and each other character's (3 negatives per scene). Reference mean pairwise cosine (crop features): Mira 0.943 (crops 3/3); Otto 0.907 (crops 3/3); Juno 0.944 (crops 3/3); Bolt 0.551 (crops 1/3).

| features | positives / negatives | AUC | own: median [min, max] | other: median [min, max] | own pass (ratio >= 0.6) | other pass (ratio >= 0.6) | own character detected |
|---|---|---|---|---|---|---|---|
| DINOv2 on OWLv2 crop | 16 / 48 | 0.992 | 0.916 [0.353, 1.299] | 0.131 [-0.018, 0.514] | 13/16 | 0/48 | 15/16 |
| DINOv2 on whole image | 16 / 48 | 0.987 | 0.660 [0.298, 0.980] | 0.093 [0.023, 0.553] | 10/16 | 0/48 | - |

## Style (CSD ratio to the style references)

Style references: the 12 watercolour reference portraits (mutual cosine 0.681). Positives: 16 watercolour scenes; negatives: 8 scenes of the same characters as glossy 3D renders. Pass: ratio >= 0.55.

| positives / negatives | AUC | watercolour | 3D render | pass watercolour | pass 3D |
|---|---|---|---|---|---|
| 16 / 8 | 1.000 | 0.767 [0.635, 0.844] | 0.342 [0.175, 0.396] | 16/16 | 0/8 |

## Aesthetic (LAION head)

Each scene image vs a copy downscaled 6x, blurred and JPEG-compressed at quality 15. A sanity check that the head prefers clean images, not a measure of taste.

| pairs | clean > degraded | AUC | clean | degraded |
|---|---|---|---|---|
| 16 | 16/16 | 1.000 | 6.898 [6.413, 7.371] | 5.427 [5.139, 5.932] |

## Gate with default thresholds (uncalibrated)

Per scene prompt: its own image, and the image of another character in the same setting, both scored against the prompt and the prompt's character references (crops). Defaults: {"min_alignment": 0.1, "min_character_ratio": 0.6, "min_style_ratio": 0.55, "require_detection": false, "weights": {"alignment": 1.0, "consistency": 1.0, "style": 0.5, "aesthetic": 0.5}, "calibrated": false}.

| candidates | right image passes | wrong-character image passes |
|---|---|---|
| 16 shots x 2 | 13/16 | 0/16 |

## Reference-image conditioning (identity ratio)

Same prompt and seed generated without and with the character's first reference portrait as a FLUX.2 reference image; identity scored (crops) against the other two portraits only, so the conditioning image is not in the reference set.

| pairs | with reference > without | without | with reference |
|---|---|---|---|
| 8 | 6/8 | 0.883 [0.554, 1.702] | 0.932 [0.620, 1.649] |

## Notes

- Small and synthetic: 4 characters, 4 settings, 2 styles, images from one model (FLUX.2 klein) judged by other models. The AUCs say the scorers separate these deliberately different cases; they do not say how they rank near-misses (a character with the wrong scarf colour), and nothing here is a human judgement.
- The gate thresholds are uncalibrated defaults; the pass rates above are at those defaults on this set only. Calibration against human labels is not done yet (it needs the hand labels).
- SigLIP 2 reads at most 64 text tokens; these prompts fit, long storyboard prompts with verbatim character descriptions may be truncated.
- Identity negatives are other characters with different species / clothing, the easy case; same-species look-alikes are not tested.
- The gate defaults (alignment 0.1, character ratio 0.6, style ratio 0.55) were read off this same set, between the matching and non-matching scores: the pass rates at them are in-sample and optimistic.
- Identity misses, looked at by eye: the 3 own-character images below ratio 0.6 are plainly the right character to a person: Otto reading seated at a table (0.43) and two more Otto scenes framed from the waist up, against full-body reference portraits, and Juno sitting on the beach (0.35, not detected by OWLv2, so the whole image was scored). Pose and framing move DINOv2 features; references in the poses the shots use would help.
- Bolt (the robot) was detected in 1 of its 3 reference portraits with the query 'a boxy grey robot with round orange', so its reference set is mostly whole images (mutual cosine 0.55) and its ratios run high (up to 1.3).
- Generation is deterministic within a process (also across unload + reload), but a new process can differ by 1-2 levels of 255 on a few pixels; the job table returns the stored image for a repeated request, so this does not change cached results.
