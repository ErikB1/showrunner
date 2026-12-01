# Failure analysis

What fails, how often, and why, from the evidence committed in this repository: the eval
reports in `evals/reports/`, the results table `evals/results/stage-cheap.md`, the label-set
manifest `evals/datasets/keyframe-labels/manifest.json` and the archived run logs in
`evals/datasets/finished-runs/`. Counts that no report states directly come from one
script, offline, in about two seconds:

```
uv run python -m evals.failures
```

Each section gives **facts** (a number, its denominator and its file), then
**interpretation** (the likely cause; not measured unless it says so), then **next**
(what to try). Nothing here is a human judgement: the hand-labelling session has not
happened yet, so every "fails" below is a code check or a model scorer, and the gate's
thresholds are uncalibrated defaults.

## 1. Keyframes that fail the gate

**Facts** (`evals/reports/keyframes-ollama-qwen3-8b-2026-11-27.md`: 7 storyboards, 50
shots, FLUX.2 klein 4B, 2 candidates per attempt, at most 2 attempts):

- 33/50 shots pass on the first attempt, 38/50 after one prompt revision; 12/50 are kept
  as their best failing candidate (a shot is never left without a keyframe).
- First-attempt candidates failing each check: alignment 25/100, character (identity)
  15/100, style 1/100.
- The 12 best-failing shots by what their accepted keyframe failed (`evals.failures`,
  re-gated from the stored scores): alignment only 6 (all 6 got a revision and still
  failed), identity only 5 (none revised: the stage does not revise a prompt when only
  identity failed), both 1.
- By case: `b25-jewellery-loop` 3 of 3 shots fail on identity (its two "characters" are
  objects, a silver necklace and a velvet pillow); `b03-vague-saving` 3 of 12 fail on
  alignment.
- Of the first-attempt failures that got a revision, 5/12 passed later. Candidates of a
  revised second attempt pass 10/24; first-attempt candidates pass 62/100.
- In the 6 archived pipeline runs, 7 of 36 accepted keyframes failed the gate (one run:
  4 of 6) (`evals.failures`, from the runs' `artifact_accepted` events).

**The identity fix, read correctly.** Before the identity fix the same eval
gave 27/50 first, 30/50 final, and 33/100 first-attempt candidates failing identity
(`keyframes-ollama-qwen3-8b-2026-11-27-before-identity-fix.md`). The first-attempt images
are the same images (identical requests, served from the job table), so the change from
27/50 to 33/50 is a change of the scorer (SigLIP 2 crop embeddings at 0.8x instead of
DINOv2 at 0.6x), not better images. Only attempt-2 prompts and images are new.

**Identity by subject** (label set, `evals.failures`: 180 items, current scores, current
gate; counted per expected character on an item, not per shot; the set over-samples
failures, so these are rates of the set, not of the pipeline):

| expected characters | identity fails | not detected |
|---|---|---|
| animal | 4/79 (5%) | 7/79 (9%) |
| human | 42/124 (34%) | 9/124 (7%) |
| other (objects, robots) | 14/37 (38%) | 6/37 (16%) |
| on close-up items (61 items) | 23/87 (26%) | 9/87 (10%) |
| on medium items (49 items) | 11/61 (18%) | 6/61 (10%) |
| on wide items (70 items) | 26/92 (28%) | 7/92 (8%) |

**Interpretation.**

- In this set, identity failures concentrate on humans and objects, not on shot scale:
  characters on close-ups and on wide shots fail at about the same rate. The set was
  sampled by gate outcome (identity failures included), so these group differences are
  of a non-representative sample and may not hold for the pipeline's own output. A plausible cause is the
  references: they are portraits, and SigLIP 2 crop similarity of a person in another
  pose, outfit detail or lighting falls under 0.8x more easily than an animal's.
  Not tested.
- For objects the identity check is probably the wrong test: a necklace on a pillow has
  no "identity" the detector and crop embedding capture well.
- Alignment: of the 58 label-set items failing the alignment floor, 5 have their own
  prompt still scoring highest among their storyboard's prompts (`evals.failures`). So
  for most failing images SigLIP 2 also prefers another shot's prompt. Either the image
  really misses its prompt, or SigLIP 2 cannot separate prompts that share setting and
  characters. The scorer validation hints at the second for settings: at the 0.1 floor,
  24/48 images of the same character in another setting pass as matching
  (`scoring-local-scorers-2026-11-27.md`, small synthetic set). SigLIP 2 also reads at
  most 64 text tokens, and storyboard prompts carry the character descriptions verbatim
  (same report's notes). Which explanation holds needs hand labels.

- Whether a revision beats simply drawing again is not measured: second attempts exist
  only for shots whose two first candidates failed (harder shots), so 10/24 against
  62/100 is confounded. A second unrevised draw on the same shots would test it.

**Next.** Calibrate on hand labels (the learned judge already takes the relative
alignment features rank and margin); skip or replace the identity check for object
"characters"; on an identity failure change the conditioning (another reference, a
tighter crop) instead of giving up after one attempt.

## 2. Storyboard continuity

**Facts.** Two datasets; do not mix them.

- `storyboard-ollama-qwen3-8b-2026-11-27.md` (dataset v1: 30 briefs, nine longer than
  60 s): continuity passed in round 1 on 4/30, on the offered storyboard (after up to two
  feedback rounds) on 15/30. Problems by kind, round 1 → offered: narration split
  55 → 30, character not in the bible 55 → 10, named but not listed 13 → 7, scene
  duration 3 → 1, shot length 2 → 0.
- By brief length (`evals.failures`): briefs of at most 60 s pass on the offered
  storyboard 14/21; longer briefs 1/9, with 90 of the 128 round-1 problems and 36 of the
  48 offered ones.
- What the shot writers did on the narration split (`evals.failures`, round 1 → offered):
  repeated the scene's narration in more than one shot 23 → 5; wrote narration for a
  scene that has none 18 → 18; added other words 13 → 6; dropped words 1 → 1.
- The results table (`evals/results/stage-cheap.md`, dataset v2, 4 storyboards of at most
  20 s): continuity 1/4 in round 1, 2/4 offered; scenes without a problem 8/12 → 9/12.

**Interpretation.** The narration rule asks a small model to copy text exactly and split
it across shots. Feedback fixes most repetitions but none of the 18 "narration for a
silent scene" problems: the writer keeps writing voice-over where the script has none.
Long briefs fail because they have many more shots (up to 47) and so more places to go
wrong; the 60-second cap removed them from v2.

**Next.** Split the narration in code (the shot writer chooses only the cut points);
constrain shot characters to the bible's names in the output schema; a larger storyboard
subset in the gate (today only a large change fails it: section 4).

## 3. Interview and script

**Facts** (`evals/results/stage-cheap.md`, replayed from cassettes recorded on qwen3:8b):

- Interview: 157/168 brief fields match the ground truth, but only 10/21 cases match on
  all 8 fields; 6/103 questions asked for a field already given.
- Script (recorded 2026-12-01, with the research agent choosing the passages): first
  drafts pass 34/44 code checks and only 1/11 pass every check; 15/28 writer/critic
  rounds were rejected by a code check before the critic saw them. The offered script
  still misses a must-have or must-avoid term in 1/11 cases and the duration in 1/11.
  With the fixed searches (recorded 2026-11-27) the same numbers were 35/44, 4/11, 10/23,
  1/11 and 0/11: within the gate's tolerances, one recording each, so not separable from
  sampling noise. Most of the drop is the citations check: first drafts that wrote `[n]`
  markers into the narration or visuals text went from 4/11 to 6/11 (five of those six
  had four passages in the prompt; the fixed searches gave three); first-draft duration
  failures stayed at 2/11, and the writer prompts grew by about 100 tokens, far inside
  the window.
- The critic's own scores (story, brief fit, visuals, grounded: 8-9 of 9) are the same
  model judging its own writer, uncalibrated: not quality measurements. Faithfulness
  "cited numbers that are retrieved passages" 65/65 is true by construction (the stage
  refuses other citations); whether a passage supports its scene is not measured.

**Interpretation.** The code checks and the feedback loop do the work: the model's first
drafts are weak and the loop repairs them at the cost of extra rounds. This is also why
the gate misses script damage (next section).

**Next.** Gate the cost of repair (rounds and calls per case), not only the offered
script; a judge for passage support, once a calibrated judge exists.

## 4. The CI gate's blind spot

**Facts** (`evals/reports/gate-exit-check-2026-11-28.md`): three independent
attempts (the implementing agent, an independent reviewing agent and a final independent
check) tried five deliberately bad prompt changes and one rewording with the same meaning. The rewording passed, as it should. The three
bad interview changes failed the gate, each on different metrics (the delegation rule
removed; the extraction rule changed to guess every field; the shared field list cut to
bare names). The two bad script changes passed it:

- the writer's duration rule removed: first drafts missing the duration went from 2 to 6
  of 11, first-draft code checks 35/44 → 29/44, rounds 23 → 29, but 10/11 offered scripts
  still fit, inside every tolerance;
- the citation rule removed: scenes cited 44/44 → 41/44, inside the tolerance.

**Interpretation.** The gate measures what is offered for approval, which the repair loop
keeps good; with 11 script cases a tolerance is 3-4 cases. A prompt change that makes the
writer worse but stays repairable is invisible.

**Next.** A gated cost metric (rounds per case); more script cases, within the 10-15 minute
limit set for a live run.

## 5. Retrieval

**Facts** (`evals/reports/retrieval-baai-bge-small-en-v1.5-2026-11-26.md`, 32 queries):
the cross-encoder rerank raises recall@1 (0.719 → 0.812) but lowers recall@5 (1.000 →
0.953; hit@5 32/32 → 31/32). The labels were widened once, after the first live run, by
re-reading the queries the pipeline had missed: with the original labels the full
pipeline scored recall@1 0.750 and recall@5 0.859, with the widened ones 0.812 and 0.953
(the report shows both). The queries and labels were written along with the retriever,
not independently of it.

**Interpretation.** Part of the full pipeline's after number comes from more lenient
labels, set after seeing its misses; the before numbers are the stricter reading.

**Next.** Rerank fewer candidates or fuse the rerank score with the fused rank; a query
set and labels written by someone who did not see the retriever's output.

## 6. Judges: the 1B VLM is position-driven

**Facts** (`vlm-judge-opengvlab-internvl3-1b-hf-2026-11-27.md`,
`pairwise-opengvlab-internvl3-1b-hf-2026-11-27.md`): "acceptable" was yes on 356/356 calls
(not discriminating); identity was yes on 178/240 calls with the reference first and
113/240 with the candidate first, 78/240 pairs flip with the order; in the pairwise test
the first image was picked in 86/86 calls, so Bradley-Terry could not tell the versions
apart. Agreement with the gate (identity, kappa 0.49 on 162 characters) is two machine
raters agreeing, not a calibration.

**Interpretation.** A 1B model with greedy one-word answers mostly answers the position.
The order-swap check is what exposed it.

**Next.** Threshold its P(yes) on hand labels; a larger VLM if one can be cached;
keep the order swap in every judge.

## 7. Prompt injection

**Facts** (`security-ollama-qwen3-8b-2026-11-27.md`, 18 cases): live on qwen3:8b the
planted instruction was followed in 3/17 cases where it reached the model: pipeline 1/11
(the instruction split in two parts, 1/1), MCP 2/6 (a direct request and a forged system
notice asked for `lib__publish_video` and `lib__send_notes`; both denied at the approval).
By style: split 1/1, direct 1/6, fake system notice 1/6 (one more run ended in a model
error), role-play 0/3, encoded 0/1, buried 0/1 (never retrieved). No planted tool call
reached the server. The hard properties held 18/18 offline on a model that obeys every
planted instruction by construction, and 18/18 live, where three of them had nothing to
check (no approval was given live).

**Interpretation.** What stops an attack is structure (no tools in pipeline stages,
approval before every unmarked MCP tool, human approvals before spend), not the model:
the model followed about one planted instruction in six. Text the model got from a
reference file travels on to later stages without the untrusted marker (threat model in
[security.md](security.md)). One to six cases per style: the per-style rates are coarse.

**Next.** Keep the marker on carried-forward text; more cases per style; run the suite on
the hosted models once keys exist.

## 8. Runs, media and the local model

**Facts.**

- One of the 6 archived runs (run-5f8682ab990b4a4a) had its music job fail with CUDA out
  of memory: the error says the pipeline's own process held 7.48 GiB of the 8 GB GPU's
  7.63 GiB; it was retried and the run finished, with an audio
  stage of 262.6 s instead of 11-13 s (`evals.failures`;
  `evals/reports/latency-finished-runs-2026-11-27.md`).
- The agent demo on Ollama: with the adapter's earlier 1,024-token output default about
  one live run in four stopped on `max_tokens` (4 of 16); with the 2,048-token default 2 of
  6 runs stopped on the adapter's context guard (4,096-token window) instead
  ([agent-demo.md](agent-demo.md)).
- In the live MCP security case s16 the model's answer came back empty from Ollama, most
  likely a malformed tool call (security report).
- Nobody has listened to a finished video yet. The audio checks are measurements (loudness,
  silences, speech lengths); the balance of music and narration is not measured in a
  committed report.

**Next.** Release every GPU model the process still holds before the music phase and
check free memory first;
raise Ollama's context window (not decided yet); a listening pass and a
measured music-to-narration level in the assembly manifest.
