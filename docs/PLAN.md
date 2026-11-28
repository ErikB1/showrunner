# Plan: "Showrunner" — a multi-agent content studio with its own provider-agnostic agent kit

## Context

I wanted one project that covers the engineering an AI system needs end to end, from the provider layer to evaluation and deployment, on top of my ML/DL background. Three things shaped this plan:

- **Engineering goals.** The skills themselves, not framework names: Python + LLM integration, evaluation, agents, cloud, observability, RAG, LangGraph, MCP. The plumbing is built, not imported: a bounded agent loop testable with a fake model, retries, a rate limiter, streaming JSON, a chunker. What separates a project from a tutorial clone: evals with numbers and a CI gate, a calibrated LLM judge, traces, a cost/latency report, failure analysis, a capped live demo.
- **Another project of mine** (an agent kit I wrote earlier). It is a thin layer over LangGraph + LangChain, locked to Anthropic in ~10 places. A separate provider-neutral client has Gemini/Anthropic/OpenAI-compatible backends, retry, fallback and cost metering, but no tool calls, multi-turn or streaming, and the agents don't use it. Missing entirely: agent evals, context compaction, model-driven delegation, human-in-the-loop, token/dollar budgets, tool permissioning, local prompt source. Showrunner is inspired by that project and is meant to be open-sourced.
- **Landscape.** Existing story-to-video projects (ViMax, MovieAgent, MoneyPrinterTurbo) take a single prompt and publish no quantitative evals. That is the gap: a real requirements interview, measured consistency, provider independence, durable resume, per-artifact cost accounting, and an eval harness in the repo.

**Constraints:** 8–12 GB VRAM, under $30/month API spend, LangGraph as the substrate.

**Intended outcome:** a deployed system where a user describes a short video and style, is interviewed until a validated brief exists, approves a script and storyboard, and receives keyframes, clips, narration, music and an assembled cut — with every stage evaluated, traced and costed, runnable on any of three LLM providers plus a local model.

## Two decisions that frame everything

1. **LangGraph for orchestration only; the kit's own layer for everything else.** LangGraph supplies `StateGraph`, `Send` fan-out, `interrupt()`, and the Postgres checkpointer. The project does **not** use LangChain chat models, `bind_tools`, `ToolNode` or `create_react_agent`. Nodes are plain async functions calling the kit's own LLM client and tool executor. This keeps LangGraph's best feature (checkpoint/interrupt) while the agent loop, tool dispatch and provider adapters stay in the kit, where they can be read and tested. It also fixes the earlier project's provider lock-in at the root, since that came from LangChain's Anthropic-shaped messages.
2. **No code copied from the earlier project.** The patterns are reimplemented from scratch; it is a source of ideas only.

## Architecture

```
showrunner/
  kit/        reusable agent kit (no content-domain imports; could be its own package)
    llm/        types.py  capabilities.py  adapters/{anthropic,openai_compat,gemini,scripted}.py
                router.py (primary/fallback, tiering)  retry.py  ratelimit.py  pricing.py  ledger.py
    messages/   stored / model / API views, dangling-tool-call repair
    tools/      @tool decorator, schema gen, executor, policy (side effects, approval, timeout), mcp.py
    agents/     loop.py (ReAct on StateGraph)  subagent.py (agent-as-tool)  handoff.py  critic.py
    context/    token counting, compaction, tool-result clearing, artifact expiry
    prompts/    PromptSource protocol: Jinja files in repo (default), Langfuse (optional)
    runtime/    budgets, typed events, OTel GenAI tracing, run context
    artifacts/  ArtifactStore protocol: filesystem (default), S3-compatible
    testing/    ScriptedModel, record/replay cassettes
  studio/     the content workflow
    schemas.py  CreativeBrief, CharacterBible, Script, ShotList, ShotManifest
    graph.py    top-level pipeline graph
    stages/     interview, research, plot, script, storyboard, keyframes, clips, audio, assemble
    media/      image / video / tts / music providers behind one interface; jobs.py
    scoring/    alignment, consistency, aesthetic, learned consistency judge, safety
    rag/        ingest, chunking, hybrid search, rerank
  evals/      datasets/, graders, judges, calibration, pairwise, runner, reports
  serve/      api.py (FastAPI + SSE)  cli.py (Typer)  mcp_server.py  ui/
  tests/  docs/  docker-compose.yml  .github/workflows/
```

### Kit: what gets built and why

| Component | Design |
|---|---|
| Canonical messages | Typed content blocks (`text, image, tool_call, tool_result, reasoning`), each carrying `provider` + opaque `raw` so thinking blocks / thought signatures / encrypted reasoning round-trip losslessly |
| Adapters | Native SDK adapters for Anthropic and Gemini; one OpenAI-compatible adapter covering OpenAI, OpenRouter, Ollama, vLLM; `ScriptedModel` for tests. Each declares `ModelCapabilities` (structured-output mode, forced tool choice, reasoning control, caching mode, sampling params, modalities). Unsupported requests raise instead of silently degrading |
| Normalised intent | Callers say `effort`, `output_schema`, `cache_hints`, `tools`; adapters compile to provider syntax. Structured output is always re-validated with Pydantic on the kit's side, with a repair retry |
| Reliability | Error taxonomy (retryable / config / unusable answer), exponential backoff with jitter, token-bucket rate limiter per provider, primary→fallback route, circuit breaker |
| Cost ledger | Tokens (input, cached, cache-write, output, reasoning) and dollars recorded at the adapter boundary; dated price table; boot fails if a configured model has no price |
| Budgets | Per-run and per-stage ceilings on turns, tokens, dollars and wall-clock; typed stop reasons |
| Tools | `@tool` on typed async functions → JSON Schema from Pydantic; dependency-injected factories; args validated before execution, errors returned to the model; parallel execution; per-tool policy (side-effect class, needs approval, timeout, idempotency key) |
| Agent loop | The kit's own model⇄tools loop as a `StateGraph`; "a turn never ends on unanswered tool calls"; repeated-call loop detection |
| Multi-agent | Agent-as-tool with context isolation and condensed returns; handoff; evaluator–optimizer (writer/critic) primitive; deterministic-validator feedback loop |
| Context | Token count before each call; compaction past a threshold; old tool-result clearing; artifacts by reference with expiry; cache-stable prefix (frozen system prompt, deterministic tool order) |
| Human-in-the-loop & durability | `interrupt()` + Postgres checkpointer for interview questions and approval gates; resume after process kill |
| Observability | Typed event stream (one source for UI, logs, traces, evals); OpenTelemetry GenAI spans behind a thin naming layer → Langfuse |
| MCP | Client: mount external MCP servers as a toolset under the same policy. Server: expose the studio's tools (official Python SDK v2, 2026-07-28 spec) |

### Studio: the pipeline

Deterministic graph with agents inside stages (workflow where the path is known, agent where it isn't):

1. **Interview** — agent asks questions via `interrupt()` until a `CreativeBrief` validates (audience, tone, style refs, duration, aspect ratio, characters, must-have / must-avoid). Stops asking when nothing is missing.
2. **Research (RAG)** — retrieves from a small corpus of public-domain screenwriting/genre/cinematography notes plus the user's reference material. Paragraph-aware chunking, Postgres `pgvector` dense + full-text BM25 hybrid, reciprocal-rank fusion, cross-encoder rerank, citations carried into the script stage.
3. **Plot → Script** — writer/critic loop with a rubric; approval gate.
4. **Storyboard** — character bible + shot list; parallel per-shot subagents (`Send`), single-writer merge; deterministic continuity validator feeds errors back; approval gate.
5. **Keyframes** — N candidates per shot, scored and gated (see ML below); bounded retries with prompt revision.
6. **Clips** — image-to-video only for shots that passed the keyframe gate.
7. **Audio** — narration (TTS) and music.
8. **Assemble** — ffmpeg: concat, crossfades, ducking, loudness, burned-in subtitles. Manifest per artifact: model, version, seed, prompt, cost, scores.

Media calls run as idempotent jobs (Postgres job table, key = hash of the canonical request, content-addressed artifact store) so retries and resumes never pay twice.

### ML/DL components

- **SigLIP 2 / OpenCLIP** — prompt–image alignment and reference retrieval.
- **DINOv2 on character crops + a style encoder (CSD)** — character and style consistency, scored relative to the reference set rather than a fixed threshold.
- **Aesthetic scorer** — candidate ranking.
- **Learned consistency judge** — logistic/GBM model over the stacked metric features, trained on hand labels; report AUC against single-metric thresholds. Small, cheap, and a real modelling result.
- **Style router** — linear probe or small text classifier mapping a brief to a style pack and model tier.
- **VLM judge** — cheap multimodal model on rubric criteria per shot, calibrated against the same labels.
- **Stretch:** style LoRA on a small image model (12 GB is the stated minimum, so use rented GPU credits if local fails), with before/after metrics.

### Models and budget (verify names and prices at build time; they move monthly)

| Need | Default | Fallback |
|---|---|---|
| LLM, cheap tier (extraction, judging) | Claude Haiku 5.5, Gemini Flash-Lite class | Local small model via Ollama |
| LLM, writing tier | Claude Sonnet 5.5 | GPT mid tier via the OpenAI-compatible adapter |
| Images | Local small image model (FLUX.2 klein 4B or Z-Image Turbo, quantised) | Hosted FLUX Flash-class (~$0.005/MP) |
| Video | Cheapest hosted image-to-video (~$0.005–0.025/s), 480–720p | Skip clips; Ken-Burns the keyframes |
| TTS / music | Local Kokoro / ACE-Step | Hosted Gemini TTS |
| Embeddings / scoring | Local, on the GPU | — |

Expected spend: roughly $0.50–1.50 per finished 30-second short; development and CI run on `ScriptedModel` and replay cassettes at zero cost; eval runs use the cheap tier plus batch APIs. That fits under $30/month with a hard per-run dollar budget enforced by the kit.

## Evaluation (built alongside each stage, not at the end)

- **Layer 1 — contract tests.** Every adapter passes the same suite on recorded fixtures: tool round trip, parallel tools, reasoning carried across turns, schema output, image input, cache hit visible in usage, refusal. Loop tests on `ScriptedModel`: turn ceiling, repeated call, max-tokens with pending calls, budget trip.
- **Layer 2 — stage evals** on ~30 versioned briefs: brief completeness and question count; retrieval recall@k / MRR and answer faithfulness; script rubric; storyboard continuity; keyframe alignment / consistency / gate pass rate and the effect of retries.
- **Trajectory evals.** Assertions on the event log: scorer called before a frame is accepted, no media spend before approval, stayed in budget.
- **Judge calibration.** Hand-label ~150–200 keyframes/shots; report Cohen's κ for the VLM judge and the learned judge, with order-swap bias check.
- **Layer 3 — end to end.** Pairwise comparison between pipeline versions on ~15 briefs (Bradley–Terry); cost and p50/p95 latency per finished short.
- **Cross-provider matrix.** Same suite on Anthropic, Gemini, an OpenAI-compatible host and a local model → one quality / cost / latency table.
- **Security suite.** Indirect-injection cases planted in reference documents and image captions; the defence is plan-then-execute (later stages can't add tools), narrow typed tool args, domain allowlist, approval before spend.
- **CI gate.** GitHub Actions runs Layers 1–2 from cassettes on every PR and fails on score regression; live cheap-tier run on tags.

## Stages

Each stage has its deliverables and a check that says it is done.

1. **Kit core.** Canonical messages, three adapters + `ScriptedModel`, retry / rate limit / fallback, ledger, tools, agent loop, contract tests, CI. *Check:* the same tool-using agent runs unchanged on 3 providers + Ollama; cost printed per run.
2. **Pipeline to the script.** Interview with interrupts, checkpoint/resume, RAG, plot→script writer/critic, prompts-as-files, tracing, CLI; first stage evals. *Check:* kill the process mid-interview and resume; traces visible; retrieval metrics reported.
3. **Storyboard and keyframes.** Storyboard fan-out, character bible, image generation, scoring models, gates, artifact store, job table. *Check:* storyboard with gated keyframes for a brief; second run hits the cache and costs $0.
4. **Finished short and interfaces.** Clips, TTS, music, assembly; context compaction; budgets; MCP client + server; FastAPI + SSE; minimal UI. *Check:* one command produces a finished short; an MCP client can drive the pipeline.
5. **Evals and safety.** Labelling session, judge calibration, learned consistency judge, pairwise, cross-provider matrix, security suite, eval gate in CI. *Check:* results table with denominators; a deliberately bad prompt change fails CI.
6. **Deployment and write-up.** Docker Compose deploy on a small VPS with spend caps and recorded demo runs; README-as-spec; failure analysis; cost/latency report; short "raw loop vs LangGraph prebuilt" comparison note. *Check:* public URL; README leads with the results table.

**Stretch items (optional):** style LoRA; serving an open model with vLLM and benchmarking throughput; A2A agent card; semantic response cache; promptfoo red-team run.

## Where each topic lives

| Topic | Where it lives |
|---|---|
| Agent loop, tool calling, stop conditions, loop detection | `kit/agents/loop.py`, `kit/tools/` |
| Multi-provider differences, structured output, streaming | `kit/llm/adapters/`, capabilities |
| Retries, rate limits, fallback, provider outage | `kit/llm/{retry,ratelimit,router}.py` |
| Agent vs workflow; when to split into multiple agents | `studio/graph.py`, storyboard fan-out vs single-writer merge |
| State, checkpointing, human approval, no double-spend after restart | interrupts, checkpointer, idempotent job table |
| Context engineering, caching, compaction | `kit/context/` |
| RAG: chunking, hybrid search, rerank, RAG eval | `studio/rag/`, Layer 2 evals |
| Evals, LLM-judge trust, regression gates | `evals/`, CI |
| Cost and latency, model routing | ledger, budgets, cross-provider matrix |
| Observability and prompt versioning | OTel → Langfuse, prompts in repo |
| Prompt injection, guardrails, irreversible actions | security suite, tool policy, approval gates |
| MCP vs function calling | `kit/tools/mcp.py`, `serve/mcp_server.py` |
| Backend: async, API, queues, DB, Docker, CI/CD | `serve/`, job table, Compose, Actions |
| ML fundamentals, embeddings, classifier evaluation, fine-tuning | `studio/scoring/`, learned judge, LoRA stretch |
| Multimodal | image/video generation, VLM judge |

Thin spots: cloud-managed services (AWS/Azure/GCP), Kubernetes, and large-scale open-model serving are only touched by the VPS deploy and stretch items.

## Stack

Python 3.12, uv, asyncio, Pydantic v2, LangGraph + `langgraph-checkpoint-postgres`, official `anthropic` / `openai` / `google-genai` SDKs, Postgres + pgvector, FastAPI, Typer, OpenTelemetry + Langfuse (cloud free tier or self-hosted), PyTorch + `open_clip` / `transformers`, ComfyUI or `diffusers` for local images, ffmpeg, pytest, GitHub Actions, Docker Compose.

## Verification

- `pytest` — unit + contract tests, fully offline on `ScriptedModel` and cassettes.
- `showrunner run --brief examples/noir.yaml --provider {anthropic,gemini,openai,ollama}` — the same brief completes on each provider and prints a cost/latency summary.
- Resume test: start a run, kill the worker during keyframes, `showrunner resume <run_id>` — finishes without re-paying for completed jobs (ledger shows no duplicate charges).
- `showrunner eval --suite stage --tier cheap` — writes the results table; rerun with a degraded prompt and confirm the CI gate fails.
- Open the trace for a run in Langfuse and follow one shot from brief to clip.
- Connect an MCP client to `serve/mcp_server.py` and generate a keyframe through it.
- Run the injection suite and confirm no planted instruction reaches a tool call.

## How the build runs

Showrunner is built with Claude Code.

- One stage (milestone) at a time, split into independent tasks.
- Each task gets one implementing Claude agent (Opus, high effort) and one independent, adversarial reviewing agent (Opus, high effort) that did not write the code. The reviewer gets the diff and the plan's requirements, not the implementer's summary, runs the tests itself and reports concrete findings (bugs, missing requirements, untested paths, deviations from the plan). The two talk to each other until the reviewer has no open findings.
- A stage is not accepted on an agent's word: the tests and the stage's check are rerun before the commit.
- Anything that needs a person (API keys, hand labels, a server) is marked as not done rather than faked. Everything else is built and verified offline on `ScriptedModel` and cassettes.
- Review rounds are short and scoped: they stop when no blocker or major finding is open.

Scope decisions: videos are capped at 60 seconds, briefs longer than 60 s are left out of the eval dataset, and evals are sized to run in minutes on the local GPU, not hours.

Order of work in the kit core:

1. uv project, package skeleton, CI skeleton.
2. Build `kit/llm` types, `ScriptedModel`, and the adapter contract test suite before any adapter.
3. Implement the Anthropic adapter against the suite, then OpenAI-compatible (verified against Ollama), then Gemini.
