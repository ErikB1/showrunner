# Labelling session: hand labels, judge calibration, the learned judge

The gate's thresholds are uncalibrated and its scorers are models judging another model's
images. The judge calibration measures them against a person's judgement: 180 keyframe
candidates are labelled by hand (probably 30-60 minutes; see below), then one command reports how well the
gate, each metric and a learned judge agree with the labels. Nothing here has numbers until the
labels exist: the analysis refuses to run on no labels, and the trial labels a Claude agent
made while trying the page live in a separate file marked as test labels.

**1. Check the images** (they are on this machine only, in `data/keyframe-labelset/`,
git-ignored; the committed manifest `evals/datasets/keyframe-labels/manifest.json` has
their digests, prompts, scores and provenance):

```
uv run python -m evals.labelset check     # "missing: 0/279, corrupt: 0/279"
```

**2. Open the labelling page** (no database, no model, no GPU):

```
uv run python -m serve.labelling          # then open http://127.0.0.1:8000/label
```

(`--labeller NAME` to record another name than `author`; the page is also on
`showrunner serve` at `/label`.)

**3. Label.** One candidate at a time, large, with the shot's image prompt and each expected
character's reference images. Three kinds of question, each answered with a key:

- Does the image show what the prompt describes? `1` yes, `2` partly, `3` no
- For each character: is it the same character as in the references? `1` yes, `2` no,
  `3` not in the frame
- Is this acceptable as the keyframe for the shot? `1` yes, `2` no

The last answer saves and opens the next unlabelled item. `Backspace` goes back a
question, a click on a question changes it (`Enter` saves a change to an item labelled
before), `←` is the previous item, `→` or `S` skips. The order is fixed and random and
shows no scores or gate verdicts. The tab can be closed at any time: the page resumes at
the first item not labelled yet. Every answer is a new line in
`evals/datasets/keyframe-labels/labels.jsonl` (who, when, how long); re-labelling keeps the
old line and the latest one counts. How long it takes a person is not known yet: the
10-item trial was a Claude agent (labels in `labels-trial.jsonl`, all marked `test`), at
7-14 s an item on the page's clock, which is tool latency, not a person looking at an image,
its references and a prompt. Take that as a lower bound; at 10-20 s an item, 180 items are
30-60 minutes, and a session can stop and resume any time. The report gives the labeller's median and
90th-percentile time per item (the page records it). Commit `labels.jsonl` when done.

**4. Get the numbers:**

```
uv run python -m evals.run judges                                          # the report
uv run python -m evals.run judges --save-judge evals/reports/judge-logistic.json
```

It writes `evals/reports/judges-author-labels-v1-<date>.md` (and `.json`): the learned judge
(logistic regression and a small gradient-boosted model over the stored scores, grouped
cross-validation so no story is on both sides, AUC with a cluster-bootstrap interval, the
confusion at each fold's own operating point); every single metric's AUC, at the gate's
threshold and at its best threshold (in-sample, labelled so); Cohen's kappa with its
interval for the current gate, the gate as it ran, and the learned judges against the human
"acceptable"; per question, alignment against the alignment score and identity against the
identity ratio, close-ups apart; and what would change in the gate. The learned judge's
AUC comes with its chance range (the same cross-validation refitted on 200 random
permutations of the labels; about 2 minutes on the CPU): read "better than chance" against
that, since the bootstrap interval holds the fitted fold models fixed and is too narrow. `--save-judge` saves
the fitted judge as JSON; the gate uses it only when asked,
`GateConfig(judge=studio.scoring.load_judge(path))` (off by default: the gate is unchanged
until it is switched on). The scikit-learn models need the `judge` extra (`uv sync --extra judge`;
the dev environment has it).

**The set** (`evals/labelset_build.py`): 180 of the 628 scored keyframe candidates the
keyframes eval runs and 11 pipeline runs left behind, re-scored with
today's scorers so every item has the same features. Stratified by the identity era it was
gated with (DINOv2 before the identity fix: 79 items; SigLIP 2 after: 97; no
character: 4) and the current gate's outcome (pass 73, alignment fails 48, identity fails 44,
both 10, style 5), then spread over 20 story groups, subject kinds (human, animal, other)
and shot scales (61 close-ups, 49 medium, 70 wide). Failures are over-sampled on purpose:
rates in the report are rates of the set, not of the pipeline.

## The VLM judge and pairwise versions (Bradley-Terry)

A small local VLM (`OpenGVLab/InternVL3-1B-hf`, from the Hugging Face cache; `media`
extra, GPU) answers the same three questions as the labelling page, for each
of the 180 items (`studio/scoring/vlm.py`, `evals/vlm_judge.py`). It sees only the image,
the shot prompt, the character names and one reference picture per character: no
scores, no verdicts, no file names. Wherever it sees an ordered set of images, it is
asked twice: reference first, then candidate first. Strict parsing: a reply that does
not parse is counted, never mapped to an answer. Next to each answer the first reply
token's probability per option is kept (P(yes)).

The same judge then compares three keyframe pipeline versions on the existing images of
the keyframes eval (`evals/pairwise.py`; 7 briefs, 50 shots; nothing new is generated):
- A: the first candidate, no gate.
- B: the better aesthetic score, no gate.
- C: what the gate accepted after its retries.

Each pair of distinct images is asked in both orders. When the two orders disagree, the
pair counts as a tie. The result is a Bradley-Terry fit with intervals from resampling
whole briefs.

```
 judge what has no stored verdict yet (GPU, about 5 minutes for both), then report
HF_HUB_OFFLINE=1 uv run --extra media python -m evals.run vlm-judge pairwise --vlm-run
 the reports again from the stored verdicts (no model, no GPU)
uv run python -m evals.run vlm-judge pairwise
```

Verdicts are stored in `evals/datasets/keyframe-labels/vlm-verdicts.jsonl` and
`evals/datasets/keyframe-pairwise/vlm-verdicts.jsonl`. They are keyed by item, model
(revision, precision, wrapper code) and rubric hash, so a changed prompt or model never
reuses an old verdict. The pairwise images live in `data/keyframe-pairwise/`
(git-ignored); `uv run python -m evals.pairwise build --pool POOL.json` rebuilt them from the
label set's candidate pool.

**What the live run (2026-11-27, 1,016 + 86 calls, 0 unparseable) says:**
- **Acceptable: not discriminating.** The answer was yes on 356 of 356 calls. Its kappa
  against any rater will sit near 0. P(yes) averages 0.92.
- **Alignment.** Asked as all / some / none of the prompt (mapped to yes / partly /
  no): yes 146, partly 4, no 30 of 180.
- **Identity: a clear order bias.** The answer was yes on 178 of 240 calls with the
  reference first and on 113 of 240 with the candidate first. 78 of 240 flip with the
  order.
- **Pairwise: position-driven.** The judge picked the first image in 86 of 86 calls.
  Every comparison is a position tie, so the Bradley-Terry table (all strengths 0) means
  "could not tell apart", not "the versions are equal". The position-averaged
  probability gives 0.50 for every pair of versions.

Both reports say this at the top of their notes. Agreement with the current gate is shown
as a descriptive number, explicitly not a calibration. For example, VLM identity "yes"
against the gate's character check: kappa 0.49 on 162 characters.

**Not done yet (needs the hand labels).** Cohen's kappa of the VLM against the human "acceptable" answer:
`uv run python -m evals.run judges` adds four VLM rows once `labels.jsonl` exists (both orders
agree, inconsistent counted as no, each order alone). The trial labels are never read.

**Backlog:**
- Per-question kappa of the VLM against the human alignment and identity answers.
- A VLM rater thresholded on P(yes), fitted on the hand labels (its only chance to be
  useful, given the flat greedy answers).
- A pairwise set on about 15 briefs (the plan's number; the keyframes eval ran 7).
- A larger or better VLM, if one is cached; the 1B model is what was available offline.
