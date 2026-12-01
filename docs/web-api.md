# Web API, live events and a minimal UI

`showrunner serve` serves the studio over HTTP (`serve/api.py`, FastAPI) with a live
event stream (server-sent events) and a one-page UI (`serve/ui/`: plain HTML, CSS and
JavaScript, no build step, nothing loaded from the network). It is a thin layer over the
same `RunService` as the MCP server, so runs are shared with `showrunner run` / `resume`
and `showrunner mcp` (database, lease, ledger, files).

```
export SHOWRUNNER_DATABASE_URL=postgresql://showrunner:showrunner@localhost:5433/showrunner
uv run showrunner serve --provider offline        # http://127.0.0.1:8000/ (no GPU, no keys)
uv run showrunner serve --provider ollama --port 8001 --files ~/showrunner-runs
```

`--provider`, `--model`, `--base-url`, `--max-dollars` and `--files` are as for `mcp` ([mcp.md](mcp.md)).
Open the page, describe the video and start: it shows the live events, the interview's
question, the script and the storyboard with approve / revise, the keyframes with their
gate result and scores (and a link to the contact sheet), the finished video once a run
has one, and the run's cost.

**No authentication.** Anyone who can reach the port can start runs and spend their
dollar budgets, so it binds to `127.0.0.1`; another `--host` is refused unless
`--allow-remote` is also given, and then it prints a warning.

| method and path | what it does |
|---|---|
| `POST /runs` `{request, max_dollars?}` | starts a run (202, its view) |
| `GET /runs` | the runs in this server's files directory, newest first |
| `GET /runs/{id}?wait_s=` | the run's view: status, pending pause (with `pause_id`), progress, result, cost; `wait_s` ≤ 30 waits for a running step to settle |
| `POST /runs/{id}/answer` `{pause_id, answer}` | answers the interview question |
| `POST /runs/{id}/review` `{pause_id, decision, notes?}` | approve / revise (notes required) at the script or storyboard gate |
| `POST /runs/{id}/continue` `{max_dollars?}` | re-runs a step that stopped or failed, optionally with a new dollar ceiling |
| `GET /runs/{id}/events` | the run's typed events (SSE, below) |
| `GET /runs/{id}/keyframes` | per shot: gate result, attempt, scores, image digest |
| `GET /runs/{id}/keyframes/{shot_id}` | the shot's accepted keyframe (PNG) |
| `GET /runs/{id}/contact-sheet/` | the keyframes contact sheet (HTML and its images) |
| `GET /runs/{id}/video` | the finished video (404 `no_video` until there is one; range requests) |

Actions return at once (202) and run in the background. Errors are JSON
`{"error", "detail", "view"}`: 404 `not_found` (also `no_keyframes`, `no_video`), 409
`running` (this server is working on the run), `busy` (another process holds it),
`no_pause` (it does not wait for that input), `stale_pause` (the `pause_id` names a pause
the run has left: never applied to the next one) or `conflict`; 503 `setup`
(configuration); malformed input 422. The OpenAPI schema is at `/openapi.json` (the
Swagger and ReDoc pages are switched off: they load their scripts from a CDN).

**The event stream.** `GET /runs/{id}/events` streams the run's event log
(`runs/events/<run_id>.jsonl`: the typed events of `kit/runtime/events.py` that every
process of the run appends, the same ones the tracer gets). Each message has `id:` (the
event's position in the log, from 1), `event:` (its type) and `data:` (its JSON). A
client gets the history first, then live events; to resume it sends the last id it saw
(`Last-Event-ID`, which a browser's `EventSource` does by itself, or `?after=N`) and
gets exactly the events after it: the log only grows, so there are no gaps or
duplicates. When the run settles (waits for you, finishes, stops or fails) the stream
sends `event: end` with `{"status", "last_event_id"}` and closes; after acting, open it
again with `?after=`. `end` reports where the run stands when the stream looks: a pause
that another client ends first gets no `end`, and the stream goes on with the next
events. Followers only read the log: a slow or vanished client never blocks or fails the
run. (A step re-run after a crash re-emits its events, with the same `Event.key`.)

```
curl -N http://127.0.0.1:8000/runs/<run_id>/events
```

Tests: `tests/unit/serve/test_api.py` (offline: status codes, the stream's history,
resume, disconnect and two followers on a fake service, the UI's routes),
`tests/postgres/test_api.py` (a full run in process on the real service, and a
`showrunner serve --provider offline` subprocess driven over HTTP by two clients).
