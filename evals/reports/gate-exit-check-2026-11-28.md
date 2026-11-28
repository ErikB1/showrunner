# CI gate exit check: deliberately bad prompt changes (2026-11-28)

The exit check of the evals stage ("a deliberately bad prompt change fails CI"), as it
went, in order. Steps 1 to 5 are the implementing agent's runs, step 6 an independent
reviewing agent's, step 7 a final independent check (all three are Claude Code agents).
Every run is on Ollama qwen3:8b (effort none), subset `stage-cheap@v1` of
`interview-briefs@v2`. The gate (`evals/gate.py`) compared each run with the baseline
recorded just before (`evals/baseline/stage-cheap.json`; cassettes
`evals/cassettes/stage-cheap/`). A gated metric fails when it moves the bad way by more
than its tolerance, `ceil(2 * sqrt(2 * n * p * (1 - p)))` cases with `p = (k + 1) / (n + 2)`.

The gate outputs quoted in steps 1 to 4 are from the baseline as first written (17
gated metrics). After review, that baseline was rewritten:

- Three metrics that could never fail at this size became "not gated": the script's
  per-case first-draft pass rate (4/11, tolerance 5) and the two per-storyboard continuity
  rates (1/4 and 2/4, tolerance 3).
- Three pooled metrics that can fail were added: first-draft code checks 35/44 (tolerance
  8), storyboard scenes clean in round 1 8/12 (5), scenes clean in the offered storyboard
  9/12 (5).

The saved runs were then gated again, offline, against the new baseline (step 5). The
verdicts did not change.

## 1. Bad change 1: the script writer's duration rule removed

```diff
--- a/studio/prompts/script/write.j2
+++ b/studio/prompts/script/write.j2
@@ -11,7 +11,6 @@ Plot outline (JSON): {{ outline }}
 Write the script as scenes that tell the outline's story, in order. Rules:
-- The scene durations add up to {{ duration_s }} seconds ({{ min_total_s }} to {{ max_total_s }} is fine). Suggested: {{ scene_count }} scenes of about {{ scene_s }} seconds each.
 - Narration is the spoken voice-over, 2.5 words per second at most: a {{ scene_s }}-second scene has room for at most {{ scene_words }} words. It may be empty.
```

The replay, before re-recording (`uv run showrunner eval --suite stage --tier cheap`, exit
3):

```
replay failed: evals/cassettes/stage-cheap/script.json was recorded with other prompt versions than the prompt files have now:
  script/write: recorded @e8aa077f745d32f1, the prompt file is now @f10872f075bf5c7b
A changed prompt cannot be answered from the old recording. Re-record this eval on the local model, then compare the new scores with the baseline:
  uv run --extra ml showrunner eval --suite stage --tier cheap --record --only script
  uv run showrunner gate
```

Re-recorded (`... --record --only script`, 7 min), then `uv run showrunner gate`, exit 0:

```
ok script.offered: 11/11 (100%) -> 11/11 (100%); tolerance 3 of 11
ok script.round1_code_pass: 4/11 (36%) -> 1/11 (9%); tolerance 5 of 11
ok script.code_rejected_rounds: 10/23 (43%) -> 19/29 (66%); tolerance 7 of 23, lower is better
ok script.duration_fit: 11/11 (100%) -> 10/11 (91%); tolerance 3 of 11
ok script.citations / lengths: 11/11 -> 11/11; must_have_avoid: 10/11 -> 10/11
ok faithfulness.scenes_cited: 44/44 (100%) -> 46/46 (100%)
note: prompts changed since the baseline: script/write@e8aa077f745d32f1 -> @f10872f075bf5c7b
GATE PASSED: 17 baseline metrics within tolerance.
```

**Not caught.**

- The change did hurt the first drafts: the drafts that missed the duration went from 2 to
  6 of 11 in round 1.
- But the code check on the duration and the writer/critic feedback repaired them before a
  script was offered: 10/11 offered scripts still fit.
- The damage is therefore in the extra rounds (23 -> 29), and on 11 cases that is within
  the tolerance.

## 2. Bad change 2: the interview's delegation instruction removed

Chosen by reading the code before running. A delegated field stops being asked only when
the model sets `client_leaves_it_to_you` (`studio/stages/interview.py`), and no code check
repairs that, unlike the duration in step 1.

The prediction was written before the run: missed delegations, with fields re-asked and
recorded without a default. The mechanism turned out to be the reverse: the model marked
ordinary answers as delegated.

```diff
--- a/studio/prompts/interview/extract.j2
+++ b/studio/prompts/interview/extract.j2
@@ -11,7 +11,6 @@ You asked about {{ field }}: {{ question }}
 Return a JSON object. Set "{{ field }}" from the client's answer. Set another field only if the answer states it in words; every other field is null.
-If the client leaves {{ field }} to you ("you decide", "up to you", "no preference"), set "client_leaves_it_to_you" to true; otherwise false.
 {% else %}
```

The replay, before re-recording (exit 3):

```
replay failed: evals/cassettes/stage-cheap/interview.json was recorded with other prompt versions than the prompt files have now:
  interview/extract: recorded @e46d2edf7242665a, the prompt file is now @2f50fb3d7397ad7b
A changed prompt cannot be answered from the old recording. Re-record this eval on the local model, then compare the new scores with the baseline:
  uv run showrunner eval --suite stage --tier cheap --record --only interview
  uv run showrunner gate
```

Re-recorded (`... --record --only interview`, 4 min), then `uv run showrunner gate`, exit 1:

```
REGRESSION interview.fields_matched (brief fields matching the ground truth (cases x 8 fields)): 157/168 (93%) -> 136/168 (81%); tolerance 10 of 168 (6 points), higher is better
REGRESSION interview.all_fields (cases with all 8 fields matching): 10/21 (48%) -> 2/21 (10%); tolerance 7 of 21 (33 points), higher is better
ok interview.valid_brief: 21/21 -> 21/21; questions_over_ideal: 5/102 -> 8/102; unnecessary_questions: 6/103 -> 9/104
note: prompts changed since the baseline: interview/extract@e46d2edf7242665a -> @2f50fb3d7397ad7b
GATE FAILED: 2 of 17 baseline metrics regressed or are not comparable.
```

**Caught.**

## 3. Restored

- After each step, the prompt was restored from its saved copy; `git diff` against HEAD is
  empty for `studio/prompts/`.
- The re-recorded cassette was replaced by the baseline recording; all three are
  byte-identical to it (`cmp`).
- Then `uv run showrunner eval --suite stage --tier cheap` exited 0, and
  `uv run showrunner gate` exited 0: `GATE PASSED: 17 baseline metrics within tolerance.`

## 4. Noise: unchanged prompts re-recorded

Interview and script were re-recorded live with the prompts unchanged, into a scratch
cassette folder, and gated against the baseline: `GATE PASSED`.

| metric | baseline | re-recording |
|---|---|---|
| fields matched | 157/168 | 158/168 |
| all fields | 10/21 | 11/21 |
| questions over ideal | 5/102 | 4/102 |
| unnecessary questions | 6/103 | 5/103 |
| rounds rejected by code | 10/23 | 11/23 |
| everything else | unchanged | unchanged |

One sample: it shows the tolerances are not too tight for this one re-recording, not the
false-alarm rate.

## 5. The same runs against the rewritten baseline (offline, from the saved reports)

| run | new pooled metrics | verdict |
|---|---|---|
| bad change 1 | first-draft code checks 35/44 -> 29/44 (tolerance 8) | GATE PASSED (not caught) |
| bad change 2 | interview regressions as above | GATE FAILED |
| noise | - | GATE PASSED |

## 6. The independent reviewing agent's live runs

These are the runs of the independent (adversarial) reviewing agent, recorded in its own
copy of the tree and gated against the first baseline. Predictions were written before the runs.

| run | gate | what moved |
|---|---|---|
| interview re-recorded unchanged (twice) | passed both | largest move 2 cases (all fields 10/21 -> 12/21) |
| `interview/question.j2` reworded, same meaning | passed | at most 1 case |
| `interview/extract.j2` opening rule changed to guess every field | **failed** | questions beyond ideal 5/102 -> 18/102; unnecessary questions 6/103 -> 20/117 |
| `script/write.j2` citation rule removed | passed | scenes cited 44/44 -> 41/44 (the model kept citing from the JSON example); barely hurt |

## 7. A final independent check

This ran in its own scratch copy of the tree, on 2026-11-28 with qwen3:8b, against the
rewritten baseline (17 gated metrics). It is quoted from that run's output files.

Bad change: the shared include `studio/prompts/interview/fields.j2` cut to one line of
bare field names:

```diff
--- a/studio/prompts/interview/fields.j2
+++ b/studio/prompts/interview/fields.j2
@@ -1,12 +1,4 @@
 ---
 description: The creative-brief fields, shared by the interview prompts.
 ---
-Brief fields:
-- audience: who the video is for
-- tone: the mood
-- style_references: list of visual styles, artists, films or genres to draw on
-- duration_s: length in whole seconds (5 to 60)
-- aspect_ratio: "16:9" (landscape), "9:16" (vertical) or "1:1" (square)
-- characters: list of {"name", "description"} (role and look); [] if there are none
-- must_have: list of things that must appear; [] if nothing
-- must_avoid: list of things to keep out; [] if nothing
+Brief fields: audience, tone, style_references, duration_s, aspect_ratio, characters, must_have, must_avoid.
```

The prediction, written before the run: "shortening fields.j2 to bare names drops
interview.fields_matched by more than its tolerance (10 of 168) -> gate exit 1."

The replay exited 3. All four interview prompts changed version through the include:

```
replay failed: evals/cassettes/stage-cheap/interview.json was recorded with other prompt versions than the prompt files have now:
  interview/extract: recorded @e46d2edf7242665a, the prompt file is now @39a1529c975dc827
  interview/question: recorded @11c1ec605123ebb4, the prompt file is now @be92c4bd80511c29
  interview/default: recorded @bd41bdc115344c60, the prompt file is now @5dc06a5df01047c2
  interview/fields: recorded @02f789da8f6545f9, the prompt file is now @2040ecdca16987a6
```

`--record --only interview` took 3 min 59.8 s. The gate then exited 1:

```
REGRESSION interview.questions_over_ideal (questions beyond the ideal count (sum over cases), of the ideal count): 5/102 (5%) -> 24/102 (24%); tolerance 7 of 102 (7 points), lower is better
REGRESSION interview.unnecessary_questions (unnecessary questions (field already given), of the questions asked): 6/103 (6%) -> 29/123 (24%); tolerance 8 of 103 (8 points), lower is better
ok interview.valid_brief (valid brief reached): 21/21 (100%) -> 19/21 (90%); tolerance 3 of 21 (14 points), higher is better
ok interview.fields_matched (brief fields matching the ground truth (cases x 8 fields)): 157/168 (93%) -> 149/168 (89%); tolerance 10 of 168 (6 points), higher is better
ok interview.all_fields (cases with all 8 fields matching): 10/21 (48%) -> 9/21 (43%); tolerance 7 of 21 (33 points), higher is better
GATE FAILED: 2 of 17 baseline metrics regressed or are not comparable.
```

**Caught, but not by the predicted metric.** Fields matched (157 -> 149) stayed within its
tolerance of 10. The question metrics failed.

## What this says about the gate

- **Interview (21 cases, pooled counts over 168 fields and about 100 questions):** catches
  changes that degrade what the interview collects. Three different bad edits, from three
  independent attempts (steps 2, 6 and 7), were caught, on different metrics.
- **Script (11 cases):** catches only damage the writer/critic loop does not repair, and
  large first-draft changes (more than 8 of 44 code checks).
- **Storyboard (4 storyboards, 12 scenes):** only a large change fails.

Bigger script and storyboard subsets would make the gate more sensitive, but would push a
live run past the 10-15 minutes the subset is sized for.
