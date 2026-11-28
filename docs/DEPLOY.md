# Deploying the public demo

The public demo is `showrunner serve --public` in a container behind Caddy, with Postgres
beside it. What visitors see is a **recording**: the replay page streams the event log of
a real finished run (recorded on 2026-11-27 on a local 8 GB GPU) over the same
server-sent-event shape a live run uses, and shows what that run produced: the interview
questions and answers, the plot and script, the storyboard, each keyframe with its gate
scores, the cost ledger and the finished 30-second video. Every screen and every API
response says it is a recording (`"recording": true, "live": false`), with the original
date, models and real durations (4 min 10 s for the run; the replay takes about 53 s).

Visitors cannot start runs, answer, approve, read real runs, open the labelling page or
spend anything. The live run routes exist only behind an operator token, under a global
spend cap.

Everything below up to the server was built and run on the development machine (see
[What was verified](#what-was-verified-and-what-never-ran)). **The VPS, the domain, the
TLS certificate, the public URL and live runs on hosted providers have never been run.**

## What a small VPS can run live

Honestly: **nothing of the full pipeline.** The image is built without the `media` and
`ml` extras (no torch): the keyframes come from FLUX.2 klein, narration from Kokoro, music
from ACE-Step and retrieval from local embedders, all local models that need the extras
and, for images and music, a GPU. Clips and the final video also need ffmpeg, which the
image leaves out to stay small. So on the VPS:

* without an operator token (the default): recordings only. No database connection is
  even opened.
* with an operator token and `SHOWRUNNER_PROVIDER=offline`: the live routes answer, the
  cap is checked first, then a start fails with `503 setup` (ffmpeg missing).
* with a hosted provider (`anthropic`, `openai`, `gemini`) and its key: a start fails with
  `503 setup` (the `ml` / `media` extras are missing). The code refuses rather than
  pretending.

Live runs work on a machine with the extras, ffmpeg and a GPU (the development machine):
`showrunner serve --public` there gives the same token, cap and public surface. Putting
that machine behind the public domain (a tunnel) is not set up and not described here.

## On a fresh small VPS

Any 1 vCPU / 1-2 GB RAM / 10 GB disk Linux server will do (the app image is 322 MB,
Postgres and Caddy add about 500 MB of images; the app used 160 MB of RAM here, Postgres 35 MB, Caddy 15 MB).

1. **Docker.** Install Docker Engine with the compose plugin:
   <https://docs.docker.com/engine/install/> (then `docker compose version`).
2. **DNS.** Point an `A` (and `AAAA`, if the server has IPv6) record for your domain, e.g.
   `demo.example.org`, at the server. Open ports 22, 80 and 443 in any firewall; nothing
   else is needed (Postgres has no published port, the app's port is published on the
   server's loopback only).
3. **Code.**

   ```sh
   git clone <this repository> showrunner && cd showrunner
   ```

4. **Settings.**

   ```sh
   cp deploy/.env.example deploy/.env && chmod 600 deploy/.env
   # edit deploy/.env:
   #   SHOWRUNNER_SITE=demo.example.org
   #   SHOWRUNNER_DB_PASSWORD=<output of: openssl rand -hex 24>
   ```

   Compose refuses to start while `SHOWRUNNER_DB_PASSWORD` or `SHOWRUNNER_SITE` is empty.
5. **Start.**

   ```sh
   docker compose -f deploy/compose.yml --env-file deploy/.env up -d --build
   docker compose -f deploy/compose.yml --env-file deploy/.env ps   # all three healthy/up
   curl -s http://127.0.0.1:18081/healthz      # {"status":"ok","mode":"public",...}
   curl -s -o /dev/null -w '%{http_code}\n' https://demo.example.org/   # 200 once Caddy has its certificate
   ```

   Caddy requests a Let's Encrypt certificate on its first start (DNS must already point
   at the server and port 80 must be reachable), renews it by itself and redirects HTTP to
   HTTPS. Its log (`docker compose ... logs proxy`) says when issuance failed.

## Live runs later: the operator token and provider keys

Only worth doing on a host that can run the pipeline (see above). In `deploy/.env`:

```sh
SHOWRUNNER_OPERATOR_TOKEN=<output of: openssl rand -hex 32>   # at least 32 characters
SHOWRUNNER_PROVIDER=anthropic          # or openai, gemini, offline
ANTHROPIC_API_KEY=...                  # the provider's key
```

then `docker compose -f deploy/compose.yml --env-file deploy/.env up -d` (recreates the
app). The start line in `docker compose ... logs app` says `live runs with the operator
token under a cap of ...`, or `live runs off (<why>)` when the token or the key is
missing (the server then serves the recordings only). Drive runs over the API with the
token in the `Authorization` header, never in a URL:

```sh
TOKEN=...   # from deploy/.env
curl -s https://demo.example.org/spend -H "Authorization: Bearer $TOKEN"
curl -s https://demo.example.org/runs -H "Authorization: Bearer $TOKEN" \
     -H 'Content-Type: application/json' -d '{"request": "A 30-second short about ..."}'
```

The routes are those of `serve/api.py` (`/runs/{id}`, `/answer`, `/review`, `/continue`,
`/events`, ...). The browser studio UI of the local server is not served in public mode
(an `EventSource` cannot send the header): its files are not public either; the replay
page is the public UI.

If the database is unreachable when the app starts with a token, the app logs `live runs
off (cannot open the checkpoint database ...)` and serves the recordings only; restart
the app (`docker compose ... restart app`) once the database is healthy to get the live
routes back.

To remove live access, empty `SHOWRUNNER_OPERATOR_TOKEN` and `up -d` again. To rotate the
token, set a new one and `up -d`.

## The caps

| setting (`deploy/.env`)         | default | what it limits                                      |
|---------------------------------|---------|-----------------------------------------------------|
| `SHOWRUNNER_DAY_CAP_DOLLARS`    | 1.00    | all live runs together, per UTC day                 |
| `SHOWRUNNER_TOTAL_CAP_DOLLARS`  | 5.00    | all live runs together, ever                        |
| `SHOWRUNNER_MAX_LIVE_RUNS`      | 1       | live actions running at once (1-8)                  |
| per run (`max_dollars` of a start, default 2.00, at most 20) | | one run, as before |
| per stage (`studio/budgets.py`) |         | each stage of a run, as before                      |

How the global cap holds (`serve/spend.py`): spend is read from the ledgers on the `runs`
volume (one JSON-lines file per run, written before a call's result is used), so a
restart resets nothing. Before an action runs a run's pipeline, the server grants it a
dollar ceiling, one action at a time: what the run already spent plus the smaller of
the room left under both caps (minus what other running actions may still spend) and
what the run's own ceiling leaves. That ceiling is the run's budget for the action, and
the pipeline checks it before every model call and every media job, so all runs together
stay within the caps up to the cost of the calls in flight when the ceiling is reached:
one per action, or one per parallel worker where a stage fans out (the storyboard's
scene workers). A refused action gets `429` with
`spend_cap` or `too_many_runs`; a ledger entry of unknown cost blocks live actions until
someone looks. `GET /spend` (operator) shows spend and room.

To change a cap, edit `deploy/.env` and `docker compose -f deploy/compose.yml --env-file
deploy/.env up -d`. Resetting spend means moving ledger files out of the `runs` volume:
do not, unless you mean to.

## Updating

```sh
cd showrunner && git pull
docker compose -f deploy/compose.yml --env-file deploy/.env up -d --build
```

The recordings are part of the image (`demo/recordings/`). To add one, package a finished
run on a machine that has it (`scripts/package_recording.py <run_id>`; it checks the
bundle and refuses one with private paths or names), commit, update.

## Backups

The `runs` volume holds the ledgers (the spend cap's memory) and live runs' files; the
database holds live runs' checkpoints. In demo-only mode both are empty.

```sh
# database
docker compose -f deploy/compose.yml --env-file deploy/.env exec -T db \
    pg_dump -U showrunner showrunner | gzip > db-$(date +%F).sql.gz
# runs volume (ledgers)
docker run --rm -v showrunner-demo_runs:/data:ro -v "$PWD":/backup alpine:3.20 \
    tar czf /backup/runs-$(date +%F).tgz -C /data .
```

Restore (never run): stop the app, `gunzip -c db-....sql.gz | docker compose ... exec -T
db psql -U showrunner showrunner` into an empty database, and untar into the volume.

## The public surface

* Anonymous: `GET` on `/`, `/demo`, the replay page's three files under `/ui/`,
  `/recordings...`, `/healthz`. Everything else is `404` without an operator
  token configured, `401` with one. Checked by a middleware before any route
  (`serve/public.py`), so a new route is private until it is added to the public list.
* The token: compared in constant time; read from `Authorization: Bearer` only (not a
  query string, not a cookie); not in any log (the app has no access log, the proxy has
  none configured) or response.
* Request bodies: at most 16 KiB at the app (declared or chunked), 64 KB at the proxy.
  At most 64 concurrent replay streams and 200 concurrent connections per app. With no
  per-client rate limit, one client holding 64 streams (a replay lasts about 53 s and
  `EventSource` reconnects) makes everyone else get `503` until it lets go.
* Recordings and their files are looked up by id in what was loaded and checked at
  start (every file listed with its size and SHA-256, no symlinks, nothing outside the
  bundle); no request path reaches the filesystem.
* Headers: a same-origin Content-Security-Policy, `nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, HSTS from the proxy.
* The container runs as uid 10001 on a read-only root filesystem with no capabilities;
  only the `runs` volume and a small `/tmp` are writable.

Not done (backlog): rate limiting per client (Caddy has none built in; a VPS firewall or a
Caddy plugin would add it), an operator UI that sends the token, live runs from the VPS
(needs a GPU host), image signing, automatic database backups.

## What was verified and what never ran

Verified on the development machine on 2026-11-28, with the image built from this
repository (`showrunner-demo:local`, 322 MB) and the stack of `deploy/compose.yml` under
its own project name `showrunner-demo` (`SHOWRUNNER_SITE=:80`, host ports 18080 / 18443 /
18081):

| what                                                                 | result |
|----------------------------------------------------------------------|--------|
| image builds from `uv.lock` without dev deps or extras; no torch, diffusers, transformers, sentence-transformers or scikit-learn in it | built, checked in the build |
| image runs as uid 10001; root filesystem read-only; no home path or user name in the installed code | checked |
| `compose up`: db healthy, app healthy (its healthcheck), proxy up; empty DB password or site refused by compose | yes |
| replay page through Caddy in headless Chrome: replay in progress, then the finished video plays (30 s, 1280x720) | screenshots taken |
| anonymous `POST /runs`, `GET /runs`, `/label`, `/openapi.json` through the proxy | 404 |
| with a token: no / wrong / query-string token | 401 |
| with a token, offline provider: start | 503 setup (no ffmpeg in the image) |
| with a token and a seeded test ledger over the day cap: start, then again after `docker restart` | 429 `spend_cap` both times |
| body of 70 KB through the proxy / 30 KB straight to the app | 413 / 413 |
| token in the app or proxy logs | not found |
| the `pg_dump` backup command above against the stack's database | wrote a dump |
| a live offline run stopped by the cap, the next action refused, still refused after a restart; parallel starts (Postgres test `tests/postgres/test_spend_cap.py`, on the host, not in the container) | passes |

Never run:

| what | why |
|------|-----|
| a VPS, the DNS record, Let's Encrypt issuance and renewal, HTTPS and the HTTP-to-HTTPS redirect | no server or domain yet; locally Caddy served plain HTTP on `:80` |
| the public URL | does not exist yet |
| live runs on a hosted provider (with real keys) | no hosted API keys; and the image cannot run the pipeline's local models |
| a live run inside the container | the image has no media extra, ffmpeg or GPU |
| the runs-volume backup, the restore commands, the update procedure | not exercised |
