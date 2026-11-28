"""The labelling page's API (``serve/labelling.py``) on a small synthetic label set, in
process: what the page sees (never scores or verdicts), saving and the history rule,
images limited to the set, test labels kept out of the hand-label file, the page's routes,
and the routes on the studio app."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from evals.labels import LABELS_PATH, load_labels
from evals.labelset import LabelSet, item_id
from serve.api import build_app
from serve.labelling import UI_DIR, LabelSession, build_label_app
from tests.unit.evals.labelset_fixtures import synthetic_labelset


def _with_real_images(labelset: LabelSet, images: Path) -> LabelSet:
    """The set with each item's digest replaced by the digest of bytes written to disk."""
    images.mkdir(parents=True, exist_ok=True)
    items = []
    for n, it in enumerate(labelset.items):
        data = f"image-{n}".encode()
        digest = hashlib.sha256(data).hexdigest()
        (images / f"{digest}.png").write_bytes(data)
        for d in it.image_digests()[1:]:
            (images / f"{d}.png").write_bytes(b"ref")
        items.append(it.model_copy(update={"digest": digest, "id": item_id(digest)}))
    return labelset.model_copy(update={"items": items})


@pytest.fixture
def session(tmp_path: Path) -> LabelSession:
    labelset = _with_real_images(synthetic_labelset(n=12, groups=3), tmp_path / "images")
    return LabelSession(labelset, tmp_path / "images", tmp_path / "labels.jsonl", "author")


@pytest.fixture
def client(session: LabelSession) -> TestClient:
    return TestClient(build_label_app(session))


def _answer(item: dict[str, Any], acceptable: str = "yes") -> dict[str, Any]:
    return {
        "alignment": "partly",
        "identity": {c["name"]: "yes" for c in item["characters"]},
        "acceptable": acceptable,
        "seconds": 6.5,
    }


def test_session_and_an_item_reveal_no_scores(client: TestClient, session: LabelSession) -> None:
    s = client.get("/labels/session").json()
    assert (s["total"], s["labelled"], s["images_missing"]) == (12, [], 0)
    assert s["order"] == session.labelset.order()
    item = client.get(f"/labels/items/{s['order'][0]}").json()
    assert (item["position"], item["label"]) == (1, None)
    text = json.dumps(item)
    for secret in ('alignment"', "ratio", "passed", "stratum", "gate", "aesthetic", "score"):
        assert secret not in text, secret
    assert set(item) == {"id", "position", "total", "prompt", "image", "width", "height",
                         "characters", "label"}  # fmt: skip
    assert client.get(item["image"]).status_code == 200
    for ch in item["characters"]:
        assert ch["references"]
        assert all(client.get(u).status_code == 200 for u in ch["references"])


def test_saving_appends_and_the_latest_counts(client: TestClient, session: LabelSession) -> None:
    order = client.get("/labels/session").json()["order"]
    first = client.get(f"/labels/items/{order[0]}").json()
    r = client.post(f"/labels/items/{order[0]}", json=_answer(first, "yes"))
    assert r.status_code == 200, r.text
    assert r.json()["labelled"] == 1
    r = client.post(f"/labels/items/{order[0]}", json=_answer(first, "no"))
    assert r.json()["labelled"] == 1  # a re-label, not a second item
    lines = load_labels(session.labels_path)
    assert [lab.acceptable for lab in lines] == ["yes", "no"]
    assert all(lab.labeller == "author" and not lab.test for lab in lines)
    assert (lines[0].labelset, lines[0].seconds) == (session.stamp, 6.5)
    again = client.get(f"/labels/items/{order[0]}").json()
    assert again["label"]["acceptable"] == "no"
    assert client.get("/labels/session").json()["labelled"] == [order[0]]


def test_bad_answers_are_refused(client: TestClient, session: LabelSession) -> None:
    order = client.get("/labels/session").json()["order"]
    with_char = next(i for i in order if session.labelset.by_id[i].characters)
    item = client.get(f"/labels/items/{with_char}").json()
    wrong = _answer(item) | {"identity": {"Somebody": "yes"}}
    assert client.post(f"/labels/items/{with_char}", json=wrong).status_code == 422
    assert (
        client.post(
            f"/labels/items/{with_char}", json=_answer(item) | {"acceptable": "maybe"}
        ).status_code
        == 422
    )
    assert client.post("/labels/items/kf-ffffffffff", json=_answer(item)).status_code == 404
    assert client.get("/labels/items/not-an-id").status_code == 422
    assert not session.labels_path.exists()


def test_only_images_of_the_set_are_served(
    client: TestClient, session: LabelSession, tmp_path: Path
) -> None:
    outsider = hashlib.sha256(b"secret").hexdigest()
    (session.images / f"{outsider}.png").write_bytes(b"secret")
    assert client.get(f"/labels/images/{outsider}").status_code == 404
    assert client.get("/labels/images/../labels.jsonl").status_code == 404
    gone = session.labelset.items[0].digest
    (session.images / f"{gone}.png").unlink()
    assert client.get(f"/labels/images/{gone}").status_code == 404
    assert client.get("/labels/session").json()["images_missing"] == 1


def test_test_labels_never_reach_the_hand_label_file(session: LabelSession, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hand-label file"):
        LabelSession(session.labelset, session.images, LABELS_PATH, "trial", test=True)
    trial = LabelSession(
        session.labelset, session.images, tmp_path / "trial.jsonl", "claude-trial", test=True
    )
    c = TestClient(build_label_app(trial))
    order = c.get("/labels/session").json()["order"]
    item = c.get(f"/labels/items/{order[0]}").json()
    assert c.post(f"/labels/items/{order[0]}", json=_answer(item)).status_code == 200
    assert c.get("/labels/session").json()["test"] is True
    assert all(lab.test for lab in load_labels(tmp_path / "trial.jsonl"))
    # a counting session on the same file does not count test labels
    viewer = LabelSession(
        session.labelset, session.images, tmp_path / "trial-counting-view.jsonl", "claude-trial"
    )
    assert viewer.counting() == {}
    with pytest.raises(ValueError, match="labeller"):
        LabelSession(session.labelset, session.images, tmp_path / "x.jsonl", "bad name!")


def test_the_page_calls_only_routes_that_exist(client: TestClient) -> None:
    script = (UI_DIR / "label.js").read_text()
    routes = re.findall(r'(\w+): \["(GET|POST)", "([^"]+)"\]', script)
    assert len(routes) == 3
    served = {
        (method, route.path)
        for route in client.app.routes  # type: ignore[attr-defined]
        for method in getattr(route, "methods", None) or ()
    }
    for _, method, path in routes:
        assert (method, path) in served, (method, path)
    assert len(re.findall(r"(?<![A-Za-z])fetch\(", script)) == 1
    used = set(re.findall(r'\bcall\("(\w+)"', script))
    assert used <= {name for name, _, _ in routes}
    page = client.get("/label")
    assert page.status_code == 200
    assert "Keyframe labels" in page.text
    assets = re.findall(r'(?:src|href)="([^"#]+)"', page.text)
    assert sorted(assets) == ["/ui/label.css", "/ui/label.js"]
    assert client.get("/ui/label.js").status_code == 200


def test_the_studio_app_serves_the_page_when_given_a_session(session: LabelSession) -> None:
    app = build_app(lambda: nullcontext(object()), labels=session)  # type: ignore[arg-type,return-value]
    paths = {getattr(r, "path", None) for r in app.routes}
    assert {"/label", "/labels/session", "/labels/items/{item_id}"} <= paths
    plain = build_app(lambda: nullcontext(object()))  # type: ignore[arg-type,return-value]
    assert "/label" not in {getattr(r, "path", None) for r in plain.routes}
