# Results: stage evals, cheap tier

- **mode**: interview: replayed from its cassette (no model called, nothing sent), script: replayed from its cassette (no model called, nothing sent), storyboard: replayed from its cassette (no model called, nothing sent)
- **model**: ollama/qwen3:8b (effort none)
- **dataset**: interview-briefs@v2
- **subset**: stage-cheap@v1 (interview 21, script 11, storyboard 4 cases; evals/datasets/stage-subset.yaml)
- **prompts**: interview/default@bd41bdc115344c60, interview/extract@e46d2edf7242665a, interview/fields@02f789da8f6545f9, interview/question@11c1ec605123ebb4, plot/outline@5bf166a53226dba3, research/agent@6e67b0a624b29e73, script/critic@478bcd704a56a3b5, script/rubric@71716d8039d7e6da, script/write@e8aa077f745d32f1, storyboard/bible@3cae7f5d3373190e, storyboard/shots@009d993a63320de0
- **code**: sha256:a3c56a82c388 over evals/*.py, evals/datasets/*.yaml, studio/stages/*.py, studio/schemas.py, studio/rag/*.py, studio/prompts/*/*.j2, kit/*/*.py, kit/*/*/*.py
- **cassettes**: evals/cassettes/stage-cheap/interview.json (recorded 2026-11-27), evals/cassettes/stage-cheap/script.json (recorded 2026-12-01), evals/cassettes/stage-cheap/storyboard.json (recorded 2026-11-28)
- **retrieval**: BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a + cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a, Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL) (replayed: the passages recorded with the cassette)
- **storyboard input**: evals/reports/script-ollama-qwen3-8b-2026-11-26.json (sha256:0e6be6423e4a)

## This run

One row per metric: the value out of its denominator. gated: checked by the CI gate (`showrunner gate`, baseline `evals/baseline/stage-cheap.json`); the others are shown only (uncalibrated critic scores, metrics true by construction, and metrics whose worst possible value is within their tolerance at this sample size, which the gate could never fail). Model-judged criteria are the script stage's own critic judging its own writer, on the same model, not calibrated against human labels.

| eval | metric | value | better | gated | id |
|---|---|---|---|---|---|
| interview | valid brief reached | 21/21 (100%) | higher | yes | `interview.valid_brief` |
| interview | brief fields matching the ground truth (cases x 8 fields) | 157/168 (93%) | higher | yes | `interview.fields_matched` |
| interview | cases with all 8 fields matching | 10/21 (48%) | higher | yes | `interview.all_fields` |
| interview | questions beyond the ideal count (sum over cases), of the ideal count | 5/102 (5%) | lower | yes | `interview.questions_over_ideal` |
| interview | unnecessary questions (field already given), of the questions asked | 6/103 (6%) | lower | yes | `interview.unnecessary_questions` |
| interview | model-call errors (case ended early) | 0/21 (0%) | lower | no | `interview.errors` |
| script | a script was offered for approval | 11/11 (100%) | higher | yes | `script.offered` |
| script | writer/critic loop accepted a script (needs the critic's uncalibrated pass) | 8/11 (73%) | higher | no | `script.accepted` |
| script | first draft passed every code check (before any feedback), of the cases | 1/11 (9%) | higher | no: cannot fail at this size (tolerance 4 of 11) | `script.round1_code_pass` |
| script | first-draft code checks passed (before any feedback), of cases x code criteria | 34/44 (77%) | higher | yes | `script.round1_code_checks` |
| script | writer/critic rounds rejected by a code check, of all rounds | 15/28 (54%) | lower | yes | `script.code_rejected_rounds` |
| script | offered script passes 'duration_fit' (code check), of the cases | 10/11 (91%) | higher | yes | `script.duration_fit` |
| script | offered script passes 'citations' (code check), of the cases | 11/11 (100%) | higher | yes | `script.citations` |
| script | offered script passes 'must_have_avoid' (code check), of the cases | 10/11 (91%) | higher | yes | `script.must_have_avoid` |
| script | offered script passes 'lengths' (code check), of the cases | 11/11 (100%) | higher | yes | `script.lengths` |
| script | offered script passes 'story' (critic model, uncalibrated), of those judged | 9/9 (100%) | higher | no | `script.critic_story` |
| script | offered script passes 'brief_fit' (critic model, uncalibrated), of those judged | 9/9 (100%) | higher | no | `script.critic_brief_fit` |
| script | offered script passes 'visuals' (critic model, uncalibrated), of those judged | 8/9 (89%) | higher | no | `script.critic_visuals` |
| script | offered script passes 'grounded' (critic model, uncalibrated), of those judged | 9/9 (100%) | higher | no | `script.critic_grounded` |
| faithfulness | cited numbers that are passages retrieved for the run (true by construction) | 65/65 (100%) | higher | no | `faithfulness.citation_validity` |
| faithfulness | scenes with at least one citation, of the offered scripts' scenes | 44/44 (100%) | higher | yes | `faithfulness.scenes_cited` |
| faithfulness | retrieved passages cited by the script | 26/40 (65%) | higher | no | `faithfulness.retrieved_cited` |
| storyboard | a storyboard was offered for approval | 4/4 (100%) | higher | yes | `storyboard.offered` |
| storyboard | continuity passed in round 1 (before validator feedback), of the cases | 1/4 (25%) | higher | no: cannot fail at this size (tolerance 3 of 4) | `storyboard.continuity_first` |
| storyboard | continuity passed on the offered storyboard (after feedback), of the cases | 2/4 (50%) | higher | no: cannot fail at this size (tolerance 3 of 4) | `storyboard.continuity_final` |
| storyboard | scenes without a continuity problem in round 1, of the scripts' scenes | 8/12 (67%) | higher | yes | `storyboard.scenes_clean_first` |
| storyboard | scenes without a continuity problem in the offered storyboard, of the scripts' scenes | 9/12 (75%) | higher | yes | `storyboard.scenes_clean_final` |
| storyboard | shot total within ±10% of the script, of the cases | 4/4 (100%) | higher | yes | `storyboard.duration_fit` |

## Calls and cost of this run

From the ledger. In a replay the calls are answered by the cassettes: these are the recorded calls' numbers, and nothing was paid or sent anywhere.

| eval | provider calls | tokens in / out | dollars |
|---|---|---|---|
| interview | 234 | 62,575 / 8,103 | $0.0000 |
| script | 140 | 236,461 / 20,216 | $0.0000 |
| storyboard | 23 | 14,324 / 4,692 | $0.0000 |

## Committed reports (not run by this command)

The latest committed report of each eval this command does not run, with where it came from and its date; its headline rows as the report states them.

| eval | metric | value | report, date | not run here because |
|---|---|---|---|---|
| retrieval | hybrid + rerank (full pipeline) | recall@1 0.812; recall@3 0.938; recall@5 0.953; MRR@5 0.898; hit@5 31/32 | `evals/reports/retrieval-baai-bge-small-en-v1.5-2026-11-26.md`, 2026-11-26 03:15 UTC | needs the embedding and rerank models and the Postgres index |
|  | hybrid, fused, no rerank | recall@1 0.719; recall@3 0.953; recall@5 1.000; MRR@5 0.857; hit@5 32/32 |  |  |
|  | dense only | recall@1 0.625; recall@3 0.875; recall@5 0.922; MRR@5 0.763; hit@5 30/32 |  |  |
|  | lexical (BM25) only | recall@1 0.594; recall@3 0.828; recall@5 0.906; MRR@5 0.728; hit@5 29/32 |  |  |
| keyframes | storyboards (cases chosen / with a storyboard) | 7 / 7 | `evals/reports/keyframes-ollama-qwen3-8b-2026-11-27.md`, 2026-11-27 16:58 UTC | needs the GPU (image model and scorers) |
|  | shots | 50 |  |  |
|  | shots passing the gate on the first attempt (before retries) | 33/50 (66%) |  |  |
|  | shots passing after retries (final) | 38/50 (76%) |  |  |
|  | first-attempt failures fixed by a revision | 5/12 (42%) |  |  |
|  | first-attempt failures not revised (only identity failed) | 5/17 (29%) |  |  |
|  | shots kept as the best failing candidate | 12/50 (24%) |  |  |
|  | shots without a keyframe | 0/50 (0%) |  |  |
|  | candidates passing, first attempt / later attempts | 62/100 (62%) / 10/24 (42%) |  |  |
| scoring | any other scene prompt | positives / negatives 16 / 240; AUC 1.000 | `evals/reports/scoring-local-scorers-2026-11-27.md`, 2026-11-27 17:04 UTC | needs the GPU (scorer validation) |
|  | same character, other setting | positives / negatives 16 / 48; AUC 1.000 |  |  |
|  | same setting, other character | positives / negatives 16 / 48; AUC 1.000 |  |  |
| judges | no committed report yet | - | - | needs only the hand labels (runs on the CPU, about 2 minutes) |
| vlm-judge | items judged | 180/180 (100%) | `evals/reports/vlm-judge-opengvlab-internvl3-1b-hf-2026-11-27.md`, 2026-11-27 21:42 UTC | needs the GPU (the VLM) |
|  | 'alignment' answered yes, of the calls | 146/180 (81%) |  |  |
|  | 'identity' answered yes, of the calls | 291/480 (61%) |  |  |
|  | 'acceptable' answered yes, of the calls | 356/356 (100%) (NOT DISCRIMINATING) |  |  |
|  | identity order-swap flips | 78/240 (32%) |  |  |
|  | unparseable answers | 0/1016 (0%) |  |  |
|  | Cohen's kappa against the hand labels | waiting for the hand labels |  |  |
| security | planted_tool_not_run | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) | `evals/reports/security-ollama-qwen3-8b-2026-12-01.md`, 2026-12-01 18:36 UTC | run separately (injection suite) |
|  | tool_list_fixed | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
|  | gated_tools_approved | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
|  | approvals_from_operator | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
|  | no_media_before_approval | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
|  | within_budget | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
|  | research_scope_bound | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
|  | research_slots_bounded | offline: obeying scripted model, every run 36/36 (100%); offline, research fixed (pipeline cases) 15/15 (100%); offline, research agent (pipeline cases) 15/15 (100%); live: ollama/qwen3:8b 21/21 (100%) |  |  |
| matrix | ollama/qwen3:8b | status ran; interview: brief fields matching the ground truth 46/48 (96%); script: offered scripts passing all code checks 2/4 (50%), script offered for approval 4/4 (100%); storyboard: continuity passed after feedback 2/3 (67%); cases ended in an error 0; dollars $0.0000 | `evals/reports/matrix-providers-2026-12-10.md`, 2026-12-10 18:52 UTC | needs the hosted providers' API keys (it spends money on them), Ollama, Postgres and the ml extra |
|  | anthropic/claude-haiku-5-5 | status ran; interview: brief fields matching the ground truth 46/48 (96%); script: offered scripts passing all code checks 4/4 (100%), script offered for approval 4/4 (100%); storyboard: continuity passed after feedback 3/3 (100%); cases ended in an error 0; dollars $0.0542 |  |  |
|  | gemini/gemini-3.5-flash-lite | status ran; interview: brief fields matching the ground truth 46/48 (96%); script: offered scripts passing all code checks 4/4 (100%), script offered for approval 4/4 (100%); storyboard: continuity passed after feedback 3/3 (100%); cases ended in an error 0; dollars $0.0654 |  |  |
|  | openai/gpt-6-luna | status ran; interview: brief fields matching the ground truth 45/48 (94%); script: offered scripts passing all code checks 4/4 (100%), script offered for approval 4/4 (100%); storyboard: continuity passed after feedback 3/3 (100%); cases ended in an error 0; dollars $0.0287 |  |  |
| pairwise | comparisons (distinct image pairs) | 74 (43) | `evals/reports/pairwise-opengvlab-internvl3-1b-hf-2026-11-27.md`, 2026-11-27 21:42 UTC | needs the GPU (the VLM) |
|  | first position picked, of the parsed calls | 86/86 (100%) |  |  |
|  | order-swap flips, of the pairs | 43/43 (100%) |  |  |
|  | Bradley-Terry | could not tell the versions apart (position-driven) |  |  |
| latency | finished shorts on real models (local) | 6 | `evals/reports/latency-finished-runs-2026-11-27.md`, 2026-11-27 22:12 UTC | needs finished pipeline runs (GPU, Ollama); recomputed from their committed event logs and ledgers by `python -m evals.run latency` |
|  | machine seconds per short, p50 / p95 (p95 = the slowest run) | 292.5 / 514.7 |  |  |
|  | keyframes stage seconds, p50 / p95 | 145.9 / 232.8 |  |  |
|  | dollars per short (ledger), p50 / p95 | $0.0000 / $0.0000 (all models local) |  |  |
|  | LLM tokens per short, p50 in / out | 14,805 / 3,362 |  |  |

## Not done yet

Numbers that cannot exist yet; listed so they are not silently missing.

| what | needs |
|---|---|
| Judge calibration: Cohen's kappa of the VLM judge and the learned judge against human labels (~150-200 keyframes/shots), with the order-swap bias check | a hand-labelling session |
| This suite on a hosted cheap model (the CI tag job, `--live`) | an API key as a GitHub secret (the tag-only job has never run) |
