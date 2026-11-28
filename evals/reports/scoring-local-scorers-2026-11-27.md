# Keyframe scorer validation: SigLIP 2 (+ OWLv2 crops), DINOv2, CSD, LAION aesthetic

- **date**: 2026-11-27 17:04 UTC
- **dataset**: generated: 4 characters x 4 settings (watercolour), 3 reference portraits each, 8 3D-render scenes, 8 + 8 conditioning pairs; 52 images
- **image model**: flux.2-klein-4b bfl@e7b7dc27f91d+gguf-q6_k@a09d5bb51ac4+te-nf4
- **scorers**: alignment: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, identity: google/siglip2-base-patch16-384@f775b65a79762255128c981547af89addcfe0f88, identity before the fix: facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415, detector: google/owlv2-base-patch16-ensemble@cfd3195ba4ea9592eec887ded089f4c08eff231d, style: yuxi-liu-wired/CSD@cd2dac3ad9398e42906127bc44988a6de47abe68, aesthetic: laion-aesthetic-v2-linearMSE@21dd590f3ccd+openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41
- **code**: sha256:1a808eea2cb5 over studio/scoring/*.py, studio/media/flux2.py, evals/scoring.py

## Generation (FLUX.2 klein 4B, GGUF Q6_K + NF4 text encoder)

Peak VRAM allocated by torch over the generated images: 7328 MiB (excludes the CUDA context). Determinism, over 4 scenes: identical bytes when regenerated in one process (the second time after unload + reload) 4/4; identical to the copy stored by an earlier process 0/4, mean absolute pixel difference to it 0.01 (max 2), 0.02 (max 2), 0.01 (max 2), 0.01 (max 2) levels of 255. Images cached by request key, so a rerun only regenerates what is missing (times are those of the run that generated each image).

| setting | images | seconds: median [min, max] |
|---|---|---|
| 768x768, 4 steps | 44 | 6.355 [6.290, 6.641] |
| 768x768, 4 steps, 1 reference image | 8 | 10.404 [10.366, 10.576] |
| 512x512, 4 steps | 1 | 4.133 (peak 6791.7 MiB) |
| 1024x576, 4 steps | 1 | 6.427 (peak 7336.4 MiB) |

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

Each of the 16 watercolour scenes is scored against its own character's 3 reference portraits (positive) and each other character's (3 negatives per scene). The first rows are the identity features the gate uses (SigLIP 2 image embeddings, default threshold 0.8); the DINOv2 rows are the features used before the 2026-11-27 identity fix, at the threshold they were used with (0.6). Reference mean pairwise cosine (SigLIP 2 crop features): Mira 0.984 (crops 3/3); Otto 0.978 (crops 3/3); Juno 0.989 (crops 3/3); Bolt 0.899 (crops 1/3).

| features | positives / negatives | AUC | own: median [min, max] | other: median [min, max] | threshold | own pass (ratio >= threshold) | other pass (ratio >= threshold) | own character detected |
|---|---|---|---|---|---|---|---|---|
| SigLIP 2 on OWLv2 crop | 16 / 48 | 0.999 | 0.942 [0.732, 1.009] | 0.629 [0.490, 0.735] | 0.8 | 15/16 | 0/48 | 15/16 |
| SigLIP 2 on whole image | 16 / 48 | 1.000 | 0.865 [0.836, 0.920] | 0.653 [0.590, 0.712] | 0.8 | 16/16 | 0/48 | - |
| DINOv2 on OWLv2 crop (before the fix) | 16 / 48 | 0.995 | 0.916 [0.353, 1.299] | 0.130 [-0.018, 0.514] | 0.6 | 13/16 | 0/48 | 15/16 |
| DINOv2 on whole image (before the fix) | 16 / 48 | 0.987 | 0.660 [0.298, 0.980] | 0.093 [0.023, 0.553] | 0.6 | 10/16 | 0/48 | - |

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

Per scene prompt: its own image, and the image of another character in the same setting, both scored against the prompt and the prompt's character references (crops). Defaults: {"min_alignment": 0.1, "min_character_ratio": 0.8, "min_style_ratio": 0.55, "require_detection": false, "weights": {"alignment": 1.0, "consistency": 1.0, "style": 0.5, "aesthetic": 0.5}, "calibrated": false}.

| candidates | right image passes | wrong-character image passes |
|---|---|---|
| 16 shots x 2 | 15/16 | 0/16 |

## Reference-image conditioning (identity ratio)

Same prompt and seed generated without and with the character's first reference portrait as a FLUX.2 reference image; identity scored (crops) against the other two portraits only, so the conditioning image is not in the reference set.

| pairs | with reference > without | without | with reference |
|---|---|---|---|
| 8 | 7/8 | 0.931 [0.884, 1.073] | 0.950 [0.907, 1.074] |

## Notes

- Small and synthetic: 4 characters, 4 settings, 2 styles, images from one model (FLUX.2 klein) judged by other models. The AUCs say the scorers separate these deliberately different cases; they do not say how they rank near-misses (a character with the wrong scarf colour), and nothing here is a human judgement.
- The gate thresholds are uncalibrated defaults; the pass rates above are at those defaults on this set only. Calibration against human labels is not done yet (it needs the hand labels).
- SigLIP 2 reads at most 64 text tokens; these prompts fit, long storyboard prompts with verbatim character descriptions may be truncated.
- Identity negatives are other characters with different species / clothing, the easy case; same-species look-alikes are not tested.
- The gate defaults (alignment 0.1, style ratio 0.55) were read off this same set, between the matching and non-matching scores: the pass rates at them are in-sample and optimistic. The character ratio 0.8 (SigLIP 2) was read off the keyframe images of 10 human characters (next note), where it passed 15 of 3424 other-character crops; on this set the other characters' highest ratio is in the identity table.
- Identity features (2026-11-27 fix): DINOv2's CLS feature, used until then, follows silhouette and pose more than the character. On the keyframes eval's and a live run's images of 10 human characters (392 own-character crops, 3424 crops of another character from another story scored against these references) DINOv2 had AUC 0.893 and at ratio 0.6 passed 178/392 own and 51/3424 other crops (a girl in a yellow raincoat 0.84x as a keeper in a navy coat and hat); SigLIP 2 image embeddings of the same crops had AUC 0.968 and at 0.8 passed 306/392 own and 15/3424 other. The own-character crops there are not labelled by a person (images the model was asked for and conditioned on), the threshold is in-sample, and the measurement scripts are outside the repository; the judge calibration uses hand labels.
- Identity misses on this set, looked at by eye: with DINOv2 the own-character images below 0.6 were plainly the right character (Otto seated or framed from the waist up against full-body portraits; Juno sitting on the beach); with SigLIP 2 the one miss is that Juno image, which OWLv2 does not detect, so the whole image is compared with crops of the references.
- Bolt (the robot) was detected in 1 of its 3 reference portraits with the query 'a boxy grey robot with round orange', so its reference set is mostly whole images (mutual cosine 0.55 with DINOv2, whose Bolt ratios run up to 1.3; about 0.90 with SigLIP 2).
- Generation is deterministic within a process (also across unload + reload), but a new process can differ by 1-2 levels of 255 on a few pixels; the job table returns the stored image for a repeated request, so this does not change cached results.
