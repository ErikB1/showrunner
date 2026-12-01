# Run the pipeline

Interview → research → plot → script → storyboard → keyframes → narration, music, clips →
finished video; durable (checkpointed in Postgres).

The studio pipeline (`studio/graph.py`, a LangGraph `StateGraph`) runs the interview, the
research stage (retrieval from the bundled screenwriting corpus plus your own reference
files), the plot outline and the script (a writer/critic loop with a rubric), waits for
you to approve the script, draws the storyboard and waits for you to approve that, makes
one gated keyframe per shot, then the narration and a music bed, one clip per shot and the
finished short: one mp4 with crossfades, the narration on its scenes, the music ducked
under it, normalised loudness and burned-in subtitles, plus a manifest of everything that
went into it.
Every step is checkpointed in Postgres, so a run survives its process. Start the database (Postgres 16 + pgvector, host port **5433**) and point the
code at it:

```
docker compose up -d db
export SHOWRUNNER_DATABASE_URL=postgresql://showrunner:showrunner@localhost:5433/showrunner
uv sync --extra ml --extra media
```

The `ml` extra is the real retriever (sentence-transformers embedder and reranker), the
`media` extra FLUX.2 klein 4B, the local scorers, Kokoro and ACE-Step (one 8 GB GPU). Name
both in one `uv sync`: a later plain `uv sync` removes extras it is not given (`uv run`
keeps them). Without either extra, `--provider offline` (below) runs the whole pipeline on
the deterministic test model:

```
printf '%s\n' "kids aged 6-9" playful "Studio Ghibli" "30 seconds" "16:9" \
    "Pip: a small red fox with a blue scarf" "a snowy forest" none approve approve |
    uv run showrunner run "A video about a fox" --provider offline
```

(the eight lines answer the interview's eight questions, then approve the script and the
storyboard; about 15 s, ends in a 160x90 mp4 under `runs/videos/`, at fictional prices).

ffmpeg and ffprobe must be on the `PATH` for every provider (clips and assembly; tested
with ffmpeg 6.1). The local models are downloaded once, anonymously, from Hugging Face
(pinned revisions; generation then reads the cache only):

```
uv run python -c "from studio.media.flux2 import download_flux2; download_flux2()"       # 11.6 GB
uv run python -c "from studio.media.kokoro import download_kokoro; download_kokoro()"    # 0.35 GB
uv run python -c "from studio.media.acestep import download_acestep; download_acestep()" # 6.0 GB
```

```
uv run showrunner run "A 30-second vertical video for kids about a fox" --provider ollama \
    [--reference notes.md ...] [--research fixed]
uv run showrunner resume <run_id>      # any later process, after a kill or Ctrl-C; from another
                                       # directory use `uv run --project <repo> showrunner resume ...`
uv run showrunner trace <run_id>       # the run's trace as a text tree
uv run showrunner keyframes <run_id>   # keyframes and video again: every job a cache hit, $0
```

The research stage runs as a tool-using agent by default: it writes its own searches over
the library and your reference files and chooses which passages to keep, within caps
fixed in code; `--research fixed` restores the fixed searches built from the brief. The
mode is recorded in the run, so `resume` keeps it (a run that recorded none resumes in
fixed mode); agent mode needs a model with tool calling. Details and measurements:
[research-agent.md](research-agent.md).

What `run` does, in order:

1. prints the run id and asks each interview question, reading the answer from the
   terminal (or one line per answer from stdin when it is not a TTY, so runs can be
   scripted), then prints the validated brief. A video lasts 5 to 60 seconds: a longer
   (or shorter) answer is explained and asked again;
2. retrieves up to four reference passages and lists them, outlines the plot, and writes
   the script;
3. shows the script for approval (scenes with durations, visuals, narration and cited
   passages, the sources, and any problems the writer/critic loop left open). Type
   `approve`, or `revise: <what to change>` to have it rewritten with your notes (at
   most twice);
4. draws the storyboard (`studio/stages/storyboard.py`): one call writes the character
   bible (the piece's visual style and each character's fixed look, used word for word
   in every later image prompt); then one shot writer per scene runs in parallel
   (LangGraph `Send`), each seeing only its scene, its neighbours' visuals and the
   bible; a single merge node orders the shots, gives them ids (`sc02-sh01`) and runs a
   deterministic continuity check (every scene covered, shot durations adding up to the
   scene's, 2-8 s per shot, the scene's narration split across its shots word for word,
   only bible characters and every named one listed, no jump cut, no must-avoid term,
   text lengths). Only the scenes at fault go back to their writers, with the problems,
   for at most two more rounds;
5. shows the storyboard for approval (bible, then each scene's shots: framing, who is on
   screen, setting, action, image prompt, narration; the continuity result and any
   problems left). `approve`, or `revise: <notes>` (at most twice: bible and shots are
   redrawn with your notes);
6. makes the keyframes (`studio/stages/keyframes.py`), in phases across all shots so one
   8 GB GPU holds one model at a time (the LLM is released from Ollama with
   `keep_alive: 0`, the image model and scorers are unloaded between phases):
   - one LLM call per bible character names what it is ("red fox", "old man"): the
     detector's query for the character's crop (on the 48 characters of the storyboard
     eval, qwen3:8b named a subject for all 48, where the look's first words often do
     not: "Late 30s, slender build, ..."); a detected box under 2% of the frame is not
     taken for the character;
   - three reference portraits per bible character from its fixed look and the bible's
     style: the first is passed to FLUX.2 klein as a reference image with every shot the
     character is in, the other two are what identity is scored against;
   - two candidates per shot (seeds derived from the prompt, so the same storyboard always
     makes the same requests), each scored (SigLIP 2 alignment, DINOv2 identity on OWLv2
     crops, CSD style, LAION aesthetic; scores written to the image's manifest) and gated
     (uncalibrated thresholds);
   - a shot with no passing candidate gets a new prompt from the LLM, written from the
     gate's reasons, and two new candidates (at most two attempts); a shot that still
     fails keeps its best failing candidate, marked as such (the clips stage animates only
     shots that passed, below). A character name a shot lists without a bible entry (an extra,
     "the crowd") is neither conditioned on nor scored;
   - every image runs as an idempotent media job (Postgres job table, content-addressed
     artifact store), checked against the run's and the stage's ceilings (below) before
     it is made;
7. speaks the narration and makes the music (`studio/stages/audio.py`), **before** the
   clips, because a clip's length depends on how long its scene's line takes to say:
   - one line per script scene with narration, by **Kokoro-82M** (Apache-2.0; its ONNX
     export, 0.35 GB, run with onnxruntime on the **CPU**, so it never needs the GPU;
     24 kHz mono), its length read from the WAV;
   - **timing**: a line starts 0.3 s into its scene and must end 0.4 s before the scene
     does. A line that does not fit is sped up (at most 1.15x, at assembly); if it still
     does not fit, its scene is lengthened by what is missing, spread over the scene's
     shots and rounded up to whole frames (24 fps). Shots never get shorter, so a word is
     never cut; the short is then longer than the storyboard (printed);
   - one music bed by **ACE-Step 1.5 turbo** (MIT; 6.0 GB; its diffusion transformer
     without the language-model planner, as its own small-GPU tier runs it), from a caption
     built from the brief's tone and style, for the short's length plus 8 s (the model
     often ends its piece early; the assembly trims and fades it). The LLM is released
     from Ollama first, and the three parts of the music model are loaded and freed in
     turn (peak about 4.5 GB);
8. makes one clip per shot from its accepted keyframe (`studio/stages/clips.py`), as long
   as its slot plus the 0.4 s crossfade into the next shot, at the brief's aspect ratio
   (1280x720, 720x1280 or 960x960, 24 fps). The plan's rule is kept in the stage: a
   **paid** image-to-video model is used only for shots whose keyframe **passed the
   gate**; every other shot gets a **Ken-Burns** clip (a slow zoom or pan with ffmpeg
   `zoompan`, $0, CPU), so the short is always complete. No hosted video model is wired
   (no key to verify one), so today every clip is Ken-Burns; the rule is tested with a
   priced fake video provider. A shot without a keyframe (only after a budget stop)
   borrows its neighbour's;
9. assembles the short (`studio/stages/assemble.py`, one ffmpeg job): the clips joined with
   `xfade` crossfades, a fade from and to black, the narration lines placed at their
   scenes (`atempo` where the timing asked for it), the music ducked under the narration
   (`sidechaincompress`), the mix normalised to **-16 LUFS** integrated / -1.5 dBTP
   (two-pass `loudnorm`), subtitles cut from the narration and burned in (ASS via
   libass); H.264 + AAC in `runs/videos/<run_id>/pass-1/<run_id>.mp4`, with
   `manifest.json` beside it: every artifact that went into it (character references,
   keyframes with their scores and gate result, clips with their route, narration lines,
   music, the video) with model, version, seed, prompt and cost, the timing plan and the
   ffprobe of the file;
10. prints the approved script and storyboard, per shot the gate result, attempts and
   scores, the pass's images and cache hits, the path of the contact sheet
   (`runs/keyframes/<run_id>/pass-1/index.html`: references, each shot's accepted
   keyframe with its prompt, scores and gate result, every candidate marked pass / fail),
   the run's cost from the ledger and a "Budget (spent / ceiling)" table: per stage its
   model calls, tokens and dollars against the stage's ceilings, and the run's total
   against `--max-dollars`; last, the finished video's path, duration, size and streams,
   its manifest, and the run's cost.

Every narration line, the music, every clip and the finished video are media jobs like the
images (the job table, the ledger, the ceilings), so a resume after a kill pays for
nothing twice and a second run of the same storyboard costs $0.

Measured on one live run (2026-11-27, `--provider ollama`, qwen3:8b, RTX 4060 Laptop 8 GB,
the 30-second fox brief, one command, no kill): 5 min 7 s from the request to the mp4
(interview to storyboard approval 92 s, keyframes 184 s with two prompt revisions, audio
13 s, clips 10 s, assembly 6 s); 30.00 s, 1280x720 H.264 + 48 kHz stereo AAC, -16.0 LUFS
integrated, true peak -1.5 dBTP; three narration lines of 18-24 words took 5.4-8.8 s
(2.7-3.4 words a second, none needed a tempo change); 5 of 6 shots passed the gate, the
sixth is a Ken-Burns of its best failing candidate. `showrunner keyframes <run_id>` then
took 3.5 s: $0, 19 image and 11 media cache hits, the same mp4 bytes. Nobody has listened
to it: the audio checks are measurements only (loudness, silences, speech lengths).

**Budgets.** `--max-dollars` (default $2.00) is the run's dollar ceiling over **every**
stage's model calls and media jobs (the ledger's total for the run); each stage also has
its own ceilings on dollars, tokens, model calls and wall-clock per step, in one place
(`STAGE_BUDGETS` in `studio/budgets.py`; the media tail's `audio`, `clips` and
`assemble` stages have dollar ceilings only, for hosted fallbacks: local models cost $0).
They are checked before every model call and media job. A reached ceiling stops the run with a typed stop (exit 3, "the run stopped
in/before the X stage"); the run is saved at its last step, and
`showrunner resume <run_id> --max-dollars N` continues it with a higher ceiling (for that
process; pass it again on a later resume) without paying again for what was already made
(images come back from the job table at $0). A writer/critic loop stopped by a ceiling
keeps its best draft (its critic may then be skipped; the approval shows refine outcome
`budget`), and the run stops before the next stage.

`showrunner keyframes <run_id>` runs the keyframes stage again on a finished run's
approved storyboard, then the media tail on its keyframes. It replays the first pass: the
revised prompts are reused (no LLM call) and so are the scores of images already scored
(no scorer call; the gate is recomputed from the stored numbers), so with unchanged inputs
every request (images, narration, music, clips, the video) is a cache hit of the job
table, no model is loaded, and the pass's own ledger lines (labels `keyframes_pass` and
`media_pass`) show $0 and one cache hit per job. It writes
`runs/keyframes/<run_id>/pass-<n>/index.html` and `runs/videos/<run_id>/pass-<n>/`.

`--reference PATH` (repeatable, `.txt` / `.md`) adds your own material: it is indexed
for this run only (other runs never retrieve it) and searched alongside the corpus.

`resume` continues on the model the run started with (`--provider` / `--model` override
it): a question or approval that was pending is shown again, a step cut off mid-call is
re-run (a killed script step re-runs its writer/critic loop), a finished run's result is
printed. A process killed inside the storyboard's fan-out re-runs only the shot writers
that had not finished: LangGraph saves each finished parallel task's result with the
checkpoint as it finishes, and the resume skips those tasks (measured in the Postgres test
below: of three writers, the two that had finished are not called or billed again; the
resume prints their lines again because LangGraph replays their saved updates). Provider selection is as for `agent-demo` ([agent-demo.md](agent-demo.md): `--provider`, `--model`,
`--base-url`). `--provider offline` is a deterministic **test model** (`serve/offline.py`:
rule-based answers, a fictional price, the RAG fakes in schemas of their own, the fake
image provider at a fictional $0.004 per image and deterministic fake scorers whose
alignment rule fails each scene's "medium shot" once so the revision path runs), not a
real model; it needs neither the `ml` nor the `media` extra nor any download. Its media tail
is fake narration (a tone per word at 2.5 words a second) and fake music (a chord), at
fictional prices, with the real ffmpeg clips and assembly at 160x90, so an offline run
also ends with a real, playable (tiny) mp4.

**Retrieval index.** With a real provider the corpus is ingested (idempotently, nothing
re-embedded when unchanged) into the Postgres schema `rag`, which the retrieval evals also
read; reference files go into a separate schema, `rag_user`. Without the `ml` extra a
real-provider run stops before it starts with one line saying how to install it; the
same for the `media` extra.

**Files.** A run keeps its files under `runs/` in the directory where `run` was started
(the absolute path is recorded with the run, so `resume` and `trace` work from anywhere):
the ledger `runs/ledger/<run_id>.jsonl` (continued by every process of the run; a resume
refuses to run if it is missing), the event log `runs/events/<run_id>.jsonl` (every
stage's typed events, the media jobs, scores, keyframe acceptances and the storyboard
approval), the images, clips and audio `runs/artifacts/` with their manifests, the
contact sheets `runs/keyframes/`, the finished videos `runs/videos/`, and the spans in `runs/traces.jsonl` (or over OTLP when
`OTEL_EXPORTER_OTLP_ENDPOINT` is set, e.g. to Langfuse; not verified, no keys; media jobs
are in the event log and the ledger, not in the trace). Media jobs are rows of the
Postgres job table (schema `media`; offline runs `media_offline`). The cache is the job
table **plus** the directory's `runs/artifacts/`: a run started in another directory finds
the jobs done but not their images and makes (and, for a paid provider, pays for) them
again; a local model's GPU output can then differ in a few pixels and the job rows point
at the new images.

One process at a time may hold a run: a second `resume` of a busy run is refused (exit
7). Other exit codes: 0 finished, 2 configuration error, 3 a budget ceiling stopped
the run (saved; resume with a higher `--max-dollars`), 4 a stage failed (the run is
saved), 6 interview incomplete (question cap), 8 input ended at a pause (the run is
saved), 130 interrupted by Ctrl-C (the run is saved).

`SHOWRUNNER_DATABASE_URL=... uv run pytest tests/postgres` runs the kill-and-resume tests
of these commands: real subprocesses on the offline model, SIGKILLed at a question, in a
model call, at the script approval, inside the writer, at the storyboard approval and
inside the storyboard fan-out (one shot writer hanging, the others finished), inside a
keyframes image job and inside a prompt revision, inside a narration line, the music, a
clip and the assembly (the resume finishes with its video; every media job is charged once
in the ledger and the event log passes the trajectory assertions), resumed from another
directory, a second pass ($0, one cache hit per image, line, clip and the video; the same
mp4 bytes), plus Ctrl-C at a question in a pipe and in a real terminal (these tests need
ffmpeg and skip without it).

Trajectory assertions (`evals/trajectory.py`, pure functions over a run's event log and
ledger): a score was recorded for each accepted keyframe before it was accepted; no media
job started before the storyboard approval; no paid call was made once the run had reached
its dollar ceiling, nor once a stage had reached its own (`stage_ceilings`).
