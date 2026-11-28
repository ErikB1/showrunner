"""Package a finished real run as a demo recording (``demo/recordings/<run_id>/``).

    SHOWRUNNER_DATABASE_URL=... uv run python scripts/package_recording.py RUN_ID [--out DIR]

Reads the run's state from the checkpoint database and its files (event log, ledger,
artifact store, video) from the files directory the state records, and writes the bundle
that :mod:`serve.recordings` loads: ``recording.json``, ``events.jsonl`` (the pipeline
pass only: events of later keyframes passes are left out), ``keyframes/<shot>.jpg`` (the
accepted keyframes re-encoded as JPEG at their own size, metadata stripped) and
``video.mp4`` (stream copy, metadata stripped, ``faststart``). Nothing from the run's
files directory is copied verbatim except the event lines, and the result is checked:
the bundle must load and :func:`serve.recordings.privacy_problems` must find nothing
(with this machine's user name and home directory as markers), else the script fails and
removes what it wrote. Needs ffmpeg.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import JsonlSink, Ledger
from kit.llm.pricing import default_price_table
from kit.runtime import postgres_checkpointer
from serve.recordings import (
    BUNDLE_FILE,
    DEFAULT_RECORDINGS_DIR,
    EVENTS_FILE,
    RECORDING_FORMAT,
    load_recording,
    privacy_problems,
)
from serve.runs import _viewer, event_file, ledger_file, run_files

SHOT_FIELDS = (
    "id", "scene", "duration_s", "framing", "setting", "action", "image_prompt", "narration",
)  # fmt: skip
PASS = re.compile(r":p([0-9]+)(?::|$)")


def _iso(at: datetime) -> str:
    return at.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True, capture_output=True
    )


def _probe(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return json.loads(out)


def pipeline_events(path: Path, pass_number: int) -> list[dict[str, Any]]:
    """The run's events of the pipeline pass (later keyframes passes left out)."""
    kept = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        event = json.loads(raw)
        found = PASS.search(str(event.get("invocation_id") or ""))
        if found and int(found.group(1)) > pass_number:
            continue
        kept.append(event)
    return kept


def _stages(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = {}
    for e in events:
        at = datetime.fromisoformat(e["at"])
        s = stages.setdefault(e.get("stage") or "run", {"first": at, "last": at, "events": 0})
        s["last"] = max(s["last"], at)
        s["events"] += 1
    return [
        {
            "stage": name,
            "started_at": _iso(s["first"]),
            "finished_at": _iso(s["last"]),
            "duration_s": round((s["last"] - s["first"]).total_seconds(), 1),
            "events": s["events"],
        }
        for name, s in stages.items()
    ]


def _models(events: list[dict[str, Any]]) -> dict[str, list[str]]:
    llm: list[str] = []
    media: list[str] = []
    for e in events:
        if e["type"] == "model_call_started":
            ref = f"{e['provider']}/{e['model']}"
            if ref not in llm:
                llm.append(ref)
        elif e["type"] == "media_job_started":
            ref = f"{e['kind']}: {e['provider']}/{e['model']}"
            if ref not in media:
                media.append(ref)
    return {"llm": llm, "media": media}


def _cost(ledger_path: Path, run_id: str, until: datetime) -> dict[str, Any]:
    entries = [e for e in JsonlSink(ledger_path).load() if e.at <= until]
    summary = Ledger(table=default_price_table(), entries=entries).summary(run_id)
    (run,) = summary["runs"]
    keep = (
        "calls",
        "cost",
        "cost_complete",
        "unknown_cost_calls",
        "tokens",
        "media_calls",
        "cache_hits",
    )
    rows = [
        {
            "stage": r["stage"],
            "provider": r["provider"],
            "model": r["model"],
            "purpose": r["purpose"],
            **{k: r[k] for k in keep if k in r},
        }
        for r in run["rows"]
    ]
    return {
        "currency": summary["currency"],
        "totals": {k: run["totals"][k] for k in keep if k in run["totals"]},
        "rows": rows,
        "warnings": run["warnings"],
    }


def _shot(shot: Mapping[str, Any], board: Mapping[str, Any]) -> dict[str, Any]:
    attempt = next(
        (a for a in shot["attempts"] if a["number"] == shot.get("accepted_attempt")), None
    )
    candidates = []
    for a in shot["attempts"]:
        for c in a["candidates"]:
            scores = c.get("scores") or {}
            candidates.append(
                {
                    "attempt": a["number"],
                    "accepted": c["digest"] == shot.get("accepted"),
                    "passed": c.get("passed"),
                    "alignment": scores.get("alignment"),
                    "aesthetic": scores.get("aesthetic"),
                    "identity": [
                        {"name": ch.get("name"), "ratio": ch.get("ratio")}
                        for ch in scores.get("characters") or []
                    ],
                    "style_ratio": (scores.get("style") or {}).get("ratio"),
                    "failures": c.get("failures") or [],
                }
            )
    accepted = next((c for c in candidates if c["accepted"]), None)
    return {
        "id": shot["id"],
        "status": shot["status"],
        "attempt": shot.get("accepted_attempt"),
        "attempts": len(shot["attempts"]),
        "prompt": attempt["prompt"] if attempt is not None else None,
        "narration": board.get("narration"),
        "alignment": accepted["alignment"] if accepted else None,
        "aesthetic": accepted["aesthetic"] if accepted else None,
        "failures": accepted["failures"] if accepted else [],
        "candidates": candidates,
        "image": f"keyframes/{shot['id']}.jpg" if shot.get("accepted") else None,
    }


async def _state(run_id: str) -> Mapping[str, Any]:
    async with postgres_checkpointer() as saver:
        state = await _viewer(saver).state(run_id)
    if not state.exists or not state.finished:
        raise SystemExit(f"run {run_id} is not a finished run in the checkpoint database")
    return state.values


def package(run_id: str, values: Mapping[str, Any], out_root: Path) -> Path:
    files, _, _ = run_files(values, run_id)
    work = values["keyframes_result"]
    pass_number = int(work["pass_number"])
    events = pipeline_events(event_file(files, run_id), pass_number)
    first = datetime.fromisoformat(events[0]["at"])
    last = datetime.fromisoformat(events[-1]["at"])
    interview = values["interview_result"]
    script = values["script_result"]
    board = values["storyboard_result"]
    shots_by_id = {s["id"]: s for s in board["storyboard"]["shot_list"]["shots"]}
    assembly = values["assemble_result"]

    out = out_root / run_id
    if out.exists():
        shutil.rmtree(out)
    (out / "keyframes").mkdir(parents=True)
    try:
        with (out / EVENTS_FILE).open("w", encoding="utf-8") as fh:
            for e in events:
                fh.write(json.dumps(e, separators=(",", ":"), ensure_ascii=False) + "\n")
        shots = [_shot(s, shots_by_id.get(s["id"], {})) for s in work["shots"]]
        for s, raw in zip(shots, work["shots"], strict=True):
            if s["image"] is None:
                continue
            digest = raw["accepted"]
            source = FilesystemArtifactStore(files / "artifacts").path(digest)
            _ffmpeg("-i", str(source), "-map_metadata", "-1", "-q:v", "3",
                    "-frames:v", "1", "-update", "1", str(out / s["image"]))  # fmt: skip
        video_src = Path(assembly["path"])
        _ffmpeg("-i", str(video_src), "-map", "0", "-c", "copy", "-map_metadata", "-1",
                "-map_chapters", "-1", "-fflags", "+bitexact", "-movflags", "+faststart",
                str(out / "video.mp4"))  # fmt: skip
        probe = _probe(out / "video.mp4")
        video = next(s for s in probe["streams"] if s["codec_type"] == "video")
        notes = [
            "This is a recording of a real run, replayed: nothing on this page calls a model.",
            "Every model ran locally on one 8 GB GPU (LLM through Ollama), so the run cost $0.",
            "The interview was answered automatically by the end-to-end check that made the "
            "run (the answers follow the questions within a second in the log); the "
            "questions, answers and everything after them are the run's real output.",
            "The event log covers the pipeline pass. A later keyframes pass of the same run "
            "(every job a cache hit) is left out.",
        ]
        meta: dict[str, Any] = {
            "format": RECORDING_FORMAT,
            "run_id": run_id,
            "recording": True,
            "live": False,
            "title": script["script"]["title"],
            "request": values["request"],
            "recorded_at": _iso(first),
            "finished_at": _iso(last),
            "duration_s": round((last - first).total_seconds(), 1),
            "models": _models(events),
            "stages": _stages(events),
            "notes": notes,
            "interview": {
                "questions": [
                    {k: q.get(k) for k in ("number", "field", "question", "answer")}
                    for q in interview["transcript"]
                ],
                "brief": interview["brief"],
            },
            "plot": values["plot_result"]["outline"],
            "script": {
                "title": script["script"]["title"],
                "version": script["version"],
                "outcome": script["outcome"],
                "reviews": values.get("script_reviews") or [],
                "scenes": [
                    {k: sc.get(k) for k in ("duration_s", "visuals", "narration")}
                    for sc in script["script"]["scenes"]
                ],
                "sources": [s.get("title") for s in script.get("sources") or []],
            },
            "storyboard": {
                "version": board["version"],
                "outcome": board["outcome"],
                "reviews": values.get("storyboard_reviews") or [],
                "style": board["storyboard"]["bible"]["style"],
                "characters": board["storyboard"]["bible"]["characters"],
                "shots": [
                    {k: s.get(k) for k in SHOT_FIELDS}
                    for s in board["storyboard"]["shot_list"]["shots"]
                ],
            },
            "keyframes": {
                "pass": pass_number,
                "width": work["width"],
                "height": work["height"],
                "generated": work["generated"],
                "cache_hits": work["cache_hits"],
                "budget_trip": work["budget_trip"],
                "gate": work["gate"],
                "shots": shots,
            },
            "cost": _cost(ledger_file(files, run_id), run_id, last),
            "video": {
                "file": "video.mp4",
                "duration_s": round(float(probe["format"]["duration"]), 2),
                "width": video["width"],
                "height": video["height"],
                "max_dollars": str(Decimal(str(values.get("max_dollars") or "0"))),
            },
        }
        listed = {}
        for path in sorted(p for p in out.rglob("*") if p.is_file()):
            rel = path.relative_to(out).as_posix()
            listed[rel] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        meta["files"] = listed
        text = json.dumps(meta, indent=1, ensure_ascii=False) + "\n"
        (out / BUNDLE_FILE).write_text(text, encoding="utf-8")
        load_recording(out)
        problems = privacy_problems(out, [getpass.getuser(), str(Path.home())])
        if problems:
            raise SystemExit("the bundle is not clean:\n  " + "\n  ".join(problems))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run_id")
    parser.add_argument("--out", type=Path, default=DEFAULT_RECORDINGS_DIR)
    args = parser.parse_args()
    values = asyncio.run(_state(args.run_id))
    out = package(args.run_id, values, args.out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}"
          f" ({size / 1e6:.1f} MB)", file=sys.stderr)  # fmt: skip


if __name__ == "__main__":
    main()
