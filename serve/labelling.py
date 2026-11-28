"""The labelling page: a person labels the keyframe label set, one item at a time.

On the studio server (``showrunner serve ...``: ``http://127.0.0.1:8000/label``) or on its
own, without Postgres or a model (the usual way)::

    uv run python -m serve.labelling                       # http://127.0.0.1:8000/label
    uv run python -m serve.labelling --labeller erik --port 8010

Labels append to ``evals/datasets/keyframe-labels/labels.jsonl`` (:mod:`evals.labels`).
``--test`` marks every label as a test label and needs another ``--labels`` file: a try of
the page never lands in the hand-label file.

Endpoints
---------
==================================  ==========================================================
``GET  /label``                     the page (``serve/ui/label.html``)
``GET  /labels/session``            labeller, order of the items, which are labelled, images
                                    missing on disk
``GET  /labels/items/{item_id}``    one item as the labeller sees it: image, the shot's prompt,
                                    the expected characters with their reference images, and
                                    this labeller's latest answer (no scores, no verdicts)
``POST /labels/items/{item_id}``    save an answer (appends a line; the latest counts)
``GET  /labels/images/{digest}``    an image of the set (candidates and references only)
==================================  ==========================================================

The order is the set's fixed random order (:meth:`evals.labelset.LabelSet.order`); the
page starts at the first item this labeller has not labelled, so closing the tab and
coming back resumes.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from evals.labels import (
    LABELS_PATH,
    TRIAL_LABELS_PATH,
    Label,
    append_label,
    latest,
    load_labels,
    now_iso,
    validate_for,
)
from evals.labelset import MANIFEST_PATH, LabelItem, LabelSet, images_dir, load_labelset

__all__ = ["LabelSession", "add_label_routes", "build_label_app", "main"]

UI_DIR = Path(__file__).with_name("ui")
ItemId = Annotated[str, PathParam(pattern=r"^kf-[0-9a-f]{10}$")]
Digest = Annotated[str, PathParam(pattern=r"^[0-9a-f]{64}$")]


@dataclass
class LabelSession:
    """What the page labels and where the answers go."""

    labelset: LabelSet
    images: Path
    labels_path: Path
    labeller: str = "author"
    test: bool = False
    _digests: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        hand_label_file = self.labels_path.resolve() == LABELS_PATH.resolve()
        if self.test and hand_label_file:
            raise ValueError("test labels never go to the hand-label file: pass --labels")
        if not self.test and self.labels_path.resolve() == TRIAL_LABELS_PATH.resolve():
            raise ValueError(f"{TRIAL_LABELS_PATH.name} holds test labels: use --test")
        # a label with this labeller's name must validate (the name's pattern)
        Label(item="kf-0000000000", labeller=self.labeller, at="", alignment="no",
              acceptable="no", labelset="")  # fmt: skip
        self._digests = set(self.labelset.all_digests())

    @classmethod
    def default(
        cls,
        *,
        labeller: str = "author",
        labels_path: Path = LABELS_PATH,
        test: bool = False,
        manifest: Path = MANIFEST_PATH,
        images: Path | None = None,
    ) -> LabelSession:
        return cls(load_labelset(manifest), images or images_dir(), labels_path, labeller, test)

    @property
    def stamp(self) -> str:
        return f"v{self.labelset.version}:{self.labelset.fingerprint()}"

    def counting(self) -> dict[str, Label]:
        labels = [
            lab
            for lab in load_labels(self.labels_path)
            if lab.labelset == self.stamp and lab.test == self.test
        ]
        return latest(labels, self.labeller)

    def item(self, item_id: str) -> LabelItem:
        it = self.labelset.by_id.get(item_id)
        if it is None:
            raise HTTPException(404, f"no item {item_id}")
        return it

    def image_path(self, digest: str) -> Path:
        if digest not in self._digests:
            raise HTTPException(404, "not an image of the label set")
        path = self.images / f"{digest}.png"
        if not path.is_file():
            raise HTTPException(
                404, f"image missing on disk: {path} (python -m evals.labelset check)"
            )
        return path

    def missing(self) -> int:
        return sum(not (self.images / f"{d}.png").is_file() for d in self._digests)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alignment: Literal["yes", "partly", "no"]
    identity: dict[str, Literal["yes", "no", "absent"]] = {}
    acceptable: Literal["yes", "no"]
    seconds: float | None = Field(default=None, ge=0, le=86400)


def _image_url(digest: str) -> str:
    return f"/labels/images/{digest}"


def _public(session: LabelSession, it: LabelItem, counting: dict[str, Label]) -> dict[str, Any]:
    """The item as the labeller sees it: nothing about scores, verdicts or strata."""
    order = session.labelset.order()
    label = counting.get(it.id)
    return {
        "id": it.id,
        "position": order.index(it.id) + 1,
        "total": len(order),
        "prompt": it.prompt,
        "image": _image_url(it.digest),
        "width": it.width,
        "height": it.height,
        "characters": [
            {
                "name": ch.name,
                "references": [
                    _image_url(d)
                    for d in dict.fromkeys(
                        ([ch.conditioning] if ch.conditioning else []) + ch.references
                    )
                ],
            }
            for ch in it.characters
        ],
        "label": None
        if label is None
        else {
            "alignment": label.alignment,
            "identity": label.identity,
            "acceptable": label.acceptable,
            "at": label.at,
        },
    }


def add_label_routes(app: FastAPI, session: LabelSession) -> None:
    """The labelling page and its API on ``app`` (see the module docstring)."""

    @app.get("/label", include_in_schema=False)
    async def label_page() -> FileResponse:
        return FileResponse(UI_DIR / "label.html", headers={"Cache-Control": "no-cache"})

    @app.get("/labels/session")
    async def label_session() -> dict[str, Any]:
        counting = session.counting()
        order = session.labelset.order()
        return {
            "labeller": session.labeller,
            "test": session.test,
            "labels_file": session.labels_path.name,
            "labelset": session.stamp,
            "total": len(order),
            "order": order,
            "labelled": [i for i in order if i in counting],
            "images_missing": session.missing(),
        }

    @app.get("/labels/items/{item_id}")
    async def label_item(item_id: ItemId) -> dict[str, Any]:
        return _public(session, session.item(item_id), session.counting())

    @app.post("/labels/items/{item_id}")
    async def save_label(item_id: ItemId, body: Answer) -> dict[str, Any]:
        it = session.item(item_id)
        label = Label(
            item=it.id,
            labeller=session.labeller,
            at=now_iso(),
            alignment=body.alignment,
            identity=dict(body.identity),
            acceptable=body.acceptable,
            seconds=round(body.seconds, 2) if body.seconds is not None else None,
            test=session.test,
            labelset=session.stamp,
        )
        try:
            validate_for(label, it)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        append_label(session.labels_path, label)
        counting = session.counting()
        return {
            "saved": label.model_dump(),
            "labelled": len(counting),
            "total": len(session.labelset.items),
        }

    @app.get("/labels/images/{digest}", include_in_schema=False)
    async def label_image(digest: Digest) -> FileResponse:
        return FileResponse(
            session.image_path(digest),
            media_type="image/png",
            headers={"Cache-Control": "max-age=86400, immutable"},
        )


def build_label_app(session: LabelSession) -> FastAPI:
    """The labelling page alone (no run service, no database, no model)."""
    app = FastAPI(title="Showrunner labelling", docs_url=None, redoc_url=None)
    add_label_routes(app, session)
    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")
    return app


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m serve.labelling", description="The labelling page.")
    p.add_argument("--labeller", default="author", help="who labels (default: author)")
    p.add_argument("--labels", type=Path, default=None, help=f"label file (default: {LABELS_PATH})")
    p.add_argument(
        "--test", action="store_true", help="mark labels as test labels (needs --labels)"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    import uvicorn

    from serve.api import is_local

    if not is_local(args.host):
        print("error: the labelling page binds to localhost only", file=sys.stderr)
        return 2
    try:
        session = LabelSession.default(
            labeller=args.labeller,
            labels_path=args.labels or (TRIAL_LABELS_PATH if args.test else LABELS_PATH),
            test=args.test,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    missing = session.missing()
    if missing:
        print(
            f"warning: {missing} image(s) of the label set are missing in {session.images} "
            "(python -m evals.labelset check)",
            file=sys.stderr,
        )
    print(
        f"labelling as {session.labeller!r}{' (TEST labels)' if session.test else ''} into "
        f"{session.labels_path}: http://{args.host}:{args.port}/label",
        file=sys.stderr,
        flush=True,
    )
    uvicorn.run(build_label_app(session), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
