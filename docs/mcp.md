# MCP: drive the studio from an MCP client, mount MCP servers as tools

Both sides use the official `mcp` Python SDK, version 2.3.0 (`MCPServer` / `Client`),
which speaks protocol revision **2026-07-28** (the per-request envelope, found with
`server/discover`) and falls back to the `initialize` handshake (2025-11-25 and older)
for older peers.

**Server** (`serve/mcp_server.py`, `showrunner mcp`). The studio's runs as MCP tools:

| tool | arguments | what it does |
|---|---|---|
| `start_run` | `request`, `max_dollars?` | starts a run; returns its view at once |
| `get_run` | `run_id`, `wait_s` (0-30) | status, the pending question or script / storyboard to review, progress, result, cost |
| `answer_question` | `run_id`, `pause_id`, `answer` | answers the interview question the run waits at |
| `review` | `run_id`, `pause_id`, `decision` (`approve` / `revise`), `notes?` | decides at the script or storyboard gate |
| `continue_run` | `run_id` | re-runs a step that did not finish (a killed process) |
| `run_keyframes_pass` | `run_id` | a further keyframes pass (unchanged inputs: every image a cache hit, $0) |
| `list_keyframes` | `run_id` | per shot: gate result, attempt, scores, image digest |
| `get_keyframe` | `run_id`, `shot_id` | the shot's accepted keyframe as an image, with its prompt and scores |

Arguments are typed and narrow (run ids and shot ids by pattern, decisions enumerated);
there is no free-form tool. An answer or a decision names the pause it answers
(`pause.pause_id` from `get_run`): a repeated or late one, for a pause the run has
already left, is refused, so a client retry can never answer the next question or
approve a storyboard nobody has seen. **How a client waits:** a tool that runs the pipeline returns
at once (`status: running`) and the stage runs in a background task of the server; the
client calls `get_run` with `wait_s` (at most 30 s, well under client timeouts) until the
status is `waiting_for_answer`, `waiting_for_review`, `finished`, `stopped`, `failed` or
`busy`. The runs are the same as `showrunner run`'s (database, lease, ledger, files;
the shared code is `serve/runs.py`), so a run started over MCP can be resumed in a
terminal and the other way round; a run another process holds is reported `busy` and
left alone. Progress lines go to stderr (stdout is the stdio transport).

```
export SHOWRUNNER_DATABASE_URL=postgresql://showrunner:showrunner@localhost:5433/showrunner
uv run showrunner mcp --provider offline                 # stdio (the default)
uv run showrunner mcp --provider ollama --files ~/showrunner-runs
uv run showrunner mcp --provider offline --transport http --port 8765   # http://127.0.0.1:8765/mcp
```

`--provider`, `--model`, `--base-url` and `--max-dollars` are as for `run` ([pipeline.md](pipeline.md)); `--files`
is where new runs keep their files (default `runs/` in the working directory, which a
desktop app may set to anything, so give an absolute path). HTTP listens on 127.0.0.1
only and has no authentication.

**Connect a desktop MCP client** (Claude Desktop and similar: the `mcpServers` entry of
its JSON configuration, e.g. `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "showrunner": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/showrunner", "showrunner", "mcp",
               "--provider", "ollama", "--files", "/path/to/showrunner-runs"],
      "env": {
        "SHOWRUNNER_DATABASE_URL": "postgresql://showrunner:showrunner@localhost:5433/showrunner"
      }
    }
  }
}
```

Then ask the app for a video: it calls `start_run`, relays the interview's questions to
you, shows you the script and storyboard to approve, and fetches keyframes with
`get_keyframe`. Clients that speak streamable HTTP connect to the `--transport http` URL.

**Client** (`kit/tools/mcp.py`). Mounts an external MCP server (stdio subprocess or
streamable HTTP) as a kit toolset; its tools are called through the same executor as
local tools, so the same policy applies (side-effect class, approval, timeout), arguments
are validated against the server's JSON Schema before anything is sent, and failures come
back to the model as tool errors:

```python
from kit.tools import SideEffect, ToolPolicy, Toolset
from kit.tools.mcp import MCPMount, StdioServer

server = StdioServer("uv", ["run", "showrunner", "mcp", "--provider", "offline"])
async with MCPMount(
    server,
    prefix="studio",
    policies={"get_run": ToolPolicy(side_effect=SideEffect.READ, repeatable=True)},
) as mount:
    agent = Agent(name="director", model=model, tools=Toolset.union(local, mount.toolset))
    ...  # studio__start_run, studio__get_run, ...; the connection lives for the block
```

Trust model: a mounted server is **untrusted input**.

- Every mounted tool runs under the conservative policy (irreversible side effects,
  approval before each call) unless the mount names it in `read_only=` or `policies=`;
  the server's own `readOnlyHint` / `destructiveHint` annotations are ignored.
- Tool names are namespaced, `<prefix>__<name>` (characters some providers reject become
  `_`), so a server cannot shadow a local tool; a real clash makes building the toolset
  fail instead of silently picking one. Tools whose names or schemas cannot be used are
  left out and listed in `mount.skipped`.
- The tool list is read once, when the mount opens. Nothing the server sends later
  (results, `list_changed` notifications, its `instructions`) changes the tool list or
  any policy. Results are data: text and images go to the model as the tool's result
  (images only as PNG, JPEG or WebP; anything else, and every image with
  `images=False` for a model without image input, becomes a text placeholder, so a
  result cannot make the provider refuse the request); structured content goes to the
  application as an item, and to the model as JSON text only when the result has
  nothing else; descriptions are cut to 1,024 characters and marked with the server's
  prefix. Argument schemas are kept as the server gives them (refs inlined, titles
  dropped) and enforced before every call.
- A server that reports an error, exits, breaks the connection or times out produces a
  tool error (for a tool with side effects: "may or may not have happened"), never a
  crashed run; once the connection is lost every later call fails at once. The
  connection runs in its own task, so a transport failure cannot cancel the agent.

**Tests.** `tests/unit/tools/test_mcp_client.py` runs the client against a small test
server (`tests/unit/tools/mcp_test_server.py`) as a stdio subprocess, driven by an agent
on `ScriptedModel`: list and call, approval pause and resume, invalid arguments, a tool
error, a server that exits mid-call, a timeout, a result that reads like instructions, a
name collision, an "image" of type `text/html`, a map-typed schema, schemas too deep or
invalid to mount. `tests/postgres/test_mcp_client_http.py` runs the same scenarios over
streamable HTTP on 127.0.0.1 (in `tests/postgres/` only because that directory lifts the
test-wide socket guard; it needs no database). `tests/postgres/test_mcp_server.py` is
the exit check: `showrunner mcp --provider offline` as a subprocess, driven from the
request through the interview, both gates (one revision) and the keyframes to a fetched
keyframe image, then a second keyframes pass ($0, all cache hits); once with the SDK's
`Client` (plus a run another process holds, reported `busy`; a stale answer and a
repeated approval, refused) and once by a
`ScriptedModel` agent with the server mounted through `kit.tools.mcp`.
