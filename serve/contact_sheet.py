"""A static HTML contact sheet of a keyframes pass: one page to look at a run's keyframes.

:func:`write_contact_sheet` writes ``<out>/index.html`` and copies the images it shows
into ``<out>/img/<digest>.png`` (so the directory is self-contained: open the file in a
browser). It shows the character references (conditioning image marked) and the style
references, then per shot: the accepted keyframe, the gate result (passed, best failing
candidate, no keyframe), the attempt it came from and its prompt, its scores, the gate's
reasons for a failure, and every candidate of every attempt as a thumbnail marked pass /
fail, so the gate's decisions can be checked by eye.
"""

from __future__ import annotations

import asyncio
import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from kit.artifacts import ArtifactStore
from studio.stages.keyframes import KeyframesWork, ShotKeyframe

__all__ = ["write_contact_sheet"]

_CSS = """
:root { --bg: #fafaf7; --fg: #1d1d1b; --muted: #6b6b66; --card: #ffffff; --line: #deded8;
        --ok: #1f7a3a; --bad: #a3361f; --warn: #8a6100; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161615; --fg: #ececea; --muted: #9a9a94; --card: #1f1f1d; --line: #34342f;
          --ok: #5fc27e; --bad: #f08a6d; --warn: #e0b34f; }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px; background: var(--bg); color: var(--fg);
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1200px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 28px 0 10px; }
.meta { color: var(--muted); }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
.card img.key { width: 100%; height: auto; border-radius: 4px; display: block; }
.refs { display: flex; gap: 8px; flex-wrap: wrap; }
.refs img { height: 120px; border-radius: 4px; border: 2px solid transparent; }
.refs img.cond { border-color: var(--warn); }
.thumbs { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
.thumbs figure { margin: 0; text-align: center; font-size: 11px; color: var(--muted); }
.thumbs img { height: 56px; border-radius: 3px; border: 2px solid var(--line); display: block; }
.thumbs img.pass { border-color: var(--ok); } .thumbs img.fail { border-color: var(--bad); }
.thumbs img.chosen { outline: 2px solid var(--fg); outline-offset: 1px; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 10px; font-weight: 600;
         font-size: 12px; color: var(--card); }
.badge.passed { background: var(--ok); } .badge.failed { background: var(--bad); }
.badge.no_keyframe, .badge.pending { background: var(--muted); }
.prompt { font-size: 13px; margin: 8px 0; } .small { font-size: 12px; color: var(--muted); }
ul.reasons { margin: 6px 0 0; padding-left: 18px; font-size: 12px; color: var(--bad); }
"""

_LABEL = {
    "passed": "passed the gate",
    "failed": "best failing candidate",
    "no_keyframe": "no keyframe",
    "pending": "pending",
}


def _e(text: object) -> str:
    return html.escape(str(text))


def _scores(scores: Mapping[str, Any] | None) -> str:
    if not scores:
        return "no scores"
    parts = [f"alignment {scores['alignment']:.3f}"]
    for c in scores.get("characters") or []:
        seen = "" if c.get("detected") else " (not detected)"
        parts.append(f"{_e(c['name'])} {c['ratio']:.2f}x{seen}")
    if scores.get("style"):
        parts.append(f"style {scores['style']['ratio']:.2f}x")
    parts.append(f"aesthetic {scores['aesthetic']:.2f}")
    return ", ".join(parts)


class _Images:
    """Collects the images a page shows; :meth:`write` copies them next to it."""

    def __init__(self) -> None:
        self.digests: list[str] = []

    async def src(self, digest: str) -> str:
        if digest not in self.digests:
            self.digests.append(digest)
        return f"img/{digest}.png"

    async def write(self, store: ArtifactStore, out: Path, page: str) -> Path:
        blobs = {d: await store.get(d) for d in self.digests}

        def write() -> Path:
            (out / "img").mkdir(parents=True, exist_ok=True)
            for digest, data in blobs.items():
                path = out / "img" / f"{digest}.png"
                if not path.exists():
                    path.write_bytes(data)
            index = out / "index.html"
            index.write_text(page, encoding="utf-8")
            return index

        return await asyncio.to_thread(write)


async def _shot_card(shot: ShotKeyframe, work: KeyframesWork, images: _Images) -> str:
    source = next(s for s in work.storyboard.shots if s.id == shot.id)
    out = [f'<div class="card"><div><b>{_e(shot.id)}</b> '
           f'<span class="badge {shot.status}">{_LABEL[shot.status]}</span></div>']  # fmt: skip
    chosen = shot.candidate(shot.accepted) if shot.accepted else None
    if shot.accepted is not None:
        out.append(f'<img class="key" src="{await images.src(shot.accepted)}" alt="">')
    attempt = next((a for a in shot.attempts if a.number == shot.accepted_attempt), None)
    cast = ", ".join(shot.characters) or "nobody"
    extras = f"; extras (not scored): {_e(', '.join(shot.extras))}" if shot.extras else ""
    out.append(
        f'<div class="small">{_e(source.framing)}; on screen: {_e(cast)}{extras}; '
        f"attempt {shot.accepted_attempt or '-'} of {len(shot.attempts)}</div>"
    )
    if attempt is not None:
        out.append(f'<div class="prompt">{_e(attempt.prompt)}</div>')
    if chosen is not None:
        out.append(f'<div class="small">{_scores(chosen.scores)}</div>')
        if chosen.failures:
            out.append(
                '<ul class="reasons">'
                + "".join(f"<li>{_e(r)}</li>" for r in chosen.failures)
                + "</ul>"
            )
    thumbs = []
    for a in shot.attempts:
        for c in a.candidates:
            cls = "pass" if c.passed else "fail"
            cls += " chosen" if c.digest == shot.accepted else ""
            title = _e(f"attempt {a.number}: {_scores(c.scores)}")
            mark = "pass" if c.passed else "fail"
            thumbs.append(
                f'<figure><img class="{cls}" src="{await images.src(c.digest)}" '
                f'title="{title}" alt=""><figcaption>a{a.number} {mark}</figcaption></figure>'
            )
    if thumbs:
        out.append('<div class="thumbs">' + "".join(thumbs) + "</div>")
    if len(shot.attempts) > 1:
        first = shot.attempts[0]
        out.append(f'<div class="small">first prompt: {_e(first.prompt)}</div>')
    out.append("</div>")
    return "\n".join(out)


async def write_contact_sheet(
    work: KeyframesWork, store: ArtifactStore, out: Path, *, title: str
) -> Path:
    """Write the contact sheet of ``work`` (a finished pass) into ``out``; returns the
    path of ``index.html``."""
    images = _Images()
    shots = work.shots
    passed = sum(s.status == "passed" for s in shots)
    failed = sum(s.status == "failed" for s in shots)
    none = sum(s.status == "no_keyframe" for s in shots)
    body = [
        f"<h1>{_e(title)}</h1>",
        f'<div class="meta">run {_e(work.run_id)} &middot; keyframes pass {work.pass_number} '
        f"&middot; {len(shots)} shots: {passed} passed the gate, {failed} best failing, "
        f"{none} without a keyframe &middot; {work.width}x{work.height}, "
        f"{work.config.candidates} candidate(s) per attempt, at most "
        f"{work.config.max_attempts} attempt(s) &middot; gate thresholds uncalibrated</div>",
    ]
    if work.budget_trip:
        body.append(f'<p class="meta">Budget reached: {_e(work.budget_trip)}</p>')
    body.append(f'<h2>Style</h2><div class="small">{_e(work.storyboard.bible.style)}</div>')
    own = {d for r in work.references for d in r.digests}
    style_only = [d for d in work.style_references if d not in own]
    if style_only:  # without characters: images of the style alone
        imgs = [f'<img src="{await images.src(d)}" alt="">' for d in style_only]
        body.append(f'<div class="refs">{"".join(imgs)}</div>')
    if work.references:
        body.append(
            "<h2>Character references</h2>"
            '<div class="small">outlined: the conditioning image passed with each shot; '
            "the others are what identity is scored against</div>"
        )
        for ref in work.references:
            character = work.storyboard.bible.find(ref.name)
            look = character.look if character else ""
            imgs = [
                f'<img class="{"cond" if d == ref.conditioning else ""}" '
                f'src="{await images.src(d)}" alt="">'
                for d in ref.digests
            ]
            body.append(
                f'<div class="card" style="margin-bottom:12px"><b>{_e(ref.name)}</b> '
                f'<span class="small">{_e(look)}</span>'
                f'<div class="refs">{"".join(imgs)}</div></div>'
            )
    body.append("<h2>Shots</h2>")
    body.append('<div class="grid">')
    for shot in shots:
        body.append(await _shot_card(shot, work, images))
    body.append("</div>")
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(title)}</title><style>{_CSS}</style></head>"
        f"<body><main>{''.join(body)}</main></body></html>\n"
    )
    return await images.write(store, out, page)
