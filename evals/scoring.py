"""A small validation of the keyframe scorers on images generated on this machine.

    uv sync --extra media      # or a scratch environment (UV_PROJECT_ENVIRONMENT=...)
    python -m evals.scoring --images /tmp/scoring-images

Generates a fixed set of images with the local FLUX.2 klein provider (cached by request
key under ``--images``, so a rerun only scores), frees the image model, then measures:

* **alignment** (SigLIP 2): each scene image's own prompt vs other prompts (AUC), with
  hard negatives (same character / other setting; same setting / other character);
* **identity** (SigLIP 2 image embeddings of OWLv2 crops, ratio to the references'
  mutual similarity): own character's references vs other characters' (AUC), with and
  without crops, the detection rate, and the gate's pass rates at its default ratio;
  DINOv2 (the identity features before 2026-11-27) on the same crops for comparison;
* **style** (CSD ratio): watercolour scenes vs 3D-render scenes against watercolour
  references (AUC);
* **aesthetic** (LAION head): clean vs degraded copies (AUC);
* **reference conditioning**: identity ratio of scenes generated with one reference
  image vs without (same prompt and seed);
* **generation**: seconds per image, peak VRAM, determinism (same request twice).

All of it is one model's images scored by other models, with a handful of characters:
small denominators, no human labels. See the report's notes for what it does not show.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import io
import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.report import EvalReport, Table, source_hash, write_report
from kit.artifacts import FilesystemArtifactStore
from studio.media.flux2 import MODEL, MODEL_VERSION, Flux2KleinProvider
from studio.scoring import (
    CharacterRefs,
    GateConfig,
    KeyframeScorer,
    ReferenceSet,
    gate,
    short_query,
)

__all__ = ["auc", "main"]

STYLE_A = "storybook watercolour illustration, soft pastel colours"
STYLE_B = "glossy 3D cartoon render, saturated colours, studio lighting"
CHARACTERS = {
    "Mira": "a small red fox with a green knitted scarf and amber eyes",
    "Otto": "an elderly man with a long white beard, round glasses and a blue raincoat",
    "Juno": "a young woman with short purple hair, freckles and a yellow jacket",
    "Bolt": "a boxy grey robot with round orange eyes and a single antenna",
}
SETTINGS = [
    "walking through a snowy pine forest",
    "standing on a busy city street at night with neon signs",
    "sitting on a sandy beach at sunset",
    "reading a book in a cozy library with tall bookshelves",
]
REF_SEEDS = (1, 2, 3)


@dataclass(frozen=True)
class Item:
    group: str
    character: str
    setting: int | None
    style: str
    seed: int
    prompt: str
    reference: bool = False


def scene_prompt(character: str, setting: int, style: str) -> str:
    return f"{CHARACTERS[character]}, {SETTINGS[setting]}. {style}"


def ref_prompt(character: str) -> str:
    return (
        f"{CHARACTERS[character]}, full-body character portrait, standing, plain light "
        f"background. {STYLE_A}"
    )


def items() -> list[Item]:
    out = []
    for c in CHARACTERS:
        out += [Item("ref", c, None, STYLE_A, s, ref_prompt(c)) for s in REF_SEEDS]
    for ci, c in enumerate(CHARACTERS):
        for s in range(len(SETTINGS)):
            seed = 100 + 10 * ci + s
            out.append(Item("scene", c, s, STYLE_A, seed, scene_prompt(c, s, STYLE_A)))
    for ci, c in enumerate(CHARACTERS):
        for s in (0, 2):
            seed = 200 + 10 * ci + s
            out.append(Item("style_b", c, s, STYLE_B, seed, scene_prompt(c, s, STYLE_B)))
    for ci, c in enumerate(CHARACTERS):
        for s in (1, 3):
            seed = 300 + 10 * ci + s
            p = scene_prompt(c, s, STYLE_A)
            out.append(Item("cond_off", c, s, STYLE_A, seed, p))
            out.append(Item("cond_on", c, s, STYLE_A, seed, p, reference=True))
    return out


def auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """P(positive > negative) over all pairs, ties counting one half (Mann-Whitney)."""
    if not positives or not negatives:
        raise ValueError("AUC needs positives and negatives")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def f3(x: float) -> str:
    return f"{x:.3f}"


def spread(values: Sequence[float]) -> str:
    return f"{statistics.median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def _load_index(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _save_index(path: Path, index: dict[str, Any]) -> None:
    path.write_text(json.dumps(index, indent=1))


async def generate_all(
    provider: Flux2KleinProvider, store: FilesystemArtifactStore, index_path: Path
) -> tuple[dict[Item, str], list[dict[str, Any]]]:
    index = _load_index(index_path)
    digests: dict[Item, str] = {}
    runs: list[dict[str, Any]] = []
    for item in items():
        refs: tuple[str, ...] = ()
        if item.reference:
            first = next(i for i in digests if i.group == "ref" and i.character == item.character)
            refs = (digests[first],)
        request = provider.request(item.prompt, seed=item.seed, references=refs)
        if request.key not in index:
            out = await provider.generate(request, idempotency_key=request.key)
            ref = await store.put(out.data, media_type=out.media_type)
            index[request.key] = {"digest": ref.digest, "metadata": dict(out.metadata)}
            _save_index(index_path, index)
            print(f"generated {item.group} {item.character} {item.setting}", flush=True)
        digests[item] = index[request.key]["digest"]
        runs.append({"group": item.group, **index[request.key]["metadata"]})
    return digests, runs


async def check_determinism(
    provider: Flux2KleinProvider, store: FilesystemArtifactStore, digests: dict[Item, str]
) -> dict[str, Any]:
    """Regenerate scenes twice in this process (the second time after unload + reload) and
    compare with the stored copies (generated by whichever process first made them)."""
    out: dict[str, Any] = {"n": 0, "same_process_equal": 0, "equal_to_stored": 0, "diffs": []}
    for item in [i for i in digests if i.group == "scene"][:4]:
        request = provider.request(item.prompt, seed=item.seed)
        first = await provider.generate(request, idempotency_key="determinism-1")
        provider.unload()
        second = await provider.generate(request, idempotency_key="determinism-2")
        stored = await store.get(digests[item])
        out["n"] += 1
        out["same_process_equal"] += first.data == second.data
        out["equal_to_stored"] += first.data == stored
        out["diffs"].append(pixel_diff(first.data, stored))
    return out


def pixel_diff(a: bytes, b: bytes) -> dict[str, float]:
    """Mean and max absolute difference of two same-size images, in 0..255 levels."""
    image_mod = importlib.import_module("PIL.Image")
    pa = image_mod.open(io.BytesIO(a)).convert("RGB").tobytes()
    pb = image_mod.open(io.BytesIO(b)).convert("RGB").tobytes()
    diffs = [abs(x - y) for x, y in zip(pa, pb, strict=True)]
    return {"mean": sum(diffs) / len(diffs), "max": float(max(diffs))}


async def timing_samples(provider: Flux2KleinProvider) -> dict[str, Any]:
    """One image at 512x512 and one at 1024x576 (seconds, peak VRAM)."""
    out = {}
    for width, height in ((512, 512), (1024, 576)):
        r = provider.request(
            f"{CHARACTERS['Mira']}, in a meadow. {STYLE_A}", seed=9, width=width, height=height
        )
        g = await provider.generate(r, idempotency_key=f"timing-{width}x{height}")
        out[f"{width}x{height}"] = {
            "generate_s": g.metadata["generate_s"],
            "peak_vram_mib": g.metadata["peak_vram_mib"],
        }
    return out


def degrade(data: bytes) -> bytes:
    image_mod = importlib.import_module("PIL.Image")
    filt = importlib.import_module("PIL.ImageFilter")
    im = image_mod.open(io.BytesIO(data)).convert("RGB")
    small = im.resize((im.width // 6, im.height // 6)).resize(im.size)
    blurred = small.filter(filt.GaussianBlur(3))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=15)
    jpeg = image_mod.open(io.BytesIO(buf.getvalue())).convert("RGB")
    out = io.BytesIO()
    jpeg.save(out, format="PNG")
    return out.getvalue()


async def score_all(
    store: FilesystemArtifactStore, digests: dict[Item, str]
) -> tuple[list[Table], dict[str, Any], list[dict[str, Any]], list[str]]:
    local = importlib.import_module("studio.scoring.local")
    alignment = local.SiglipAlignment()
    identity = alignment  # SigLIP 2 image embeddings are the identity features
    dino = local.DinoEmbedder()  # the identity features before 2026-11-27, for comparison
    aesthetic, detector, style = (
        local.LaionAesthetic(),
        local.OwlDetector(),
        local.CsdStyleEmbedder(),
    )
    scorer = KeyframeScorer(
        store,
        alignment=alignment,
        identity=identity,
        aesthetic=aesthetic,
        detector=detector,
        style=style,
    )
    whole = KeyframeScorer(store, alignment=alignment, identity=identity, aesthetic=aesthetic)
    dino_crop = KeyframeScorer(
        store, alignment=alignment, identity=dino, aesthetic=aesthetic, detector=detector
    )
    dino_whole = KeyframeScorer(store, alignment=alignment, identity=dino, aesthetic=aesthetic)
    by_group: dict[str, list[Item]] = {}
    for item in digests:
        by_group.setdefault(item.group, []).append(item)
    scenes = by_group["scene"]
    refs_of = {c: [digests[i] for i in by_group["ref"] if i.character == c] for c in CHARACTERS}
    cases: list[dict[str, Any]] = []
    tables: list[Table] = []
    summary: dict[str, Any] = {}
    notes: list[str] = []

    # ---------------------------------------------------------------- alignment
    def align(prompt: str, item: Item) -> float:
        return alignment.score(prompt, [store_bytes[digests[item]]])[0]

    store_bytes = {d: await store.get(d) for d in set(digests.values())}
    matched, any_other, same_char, same_setting = [], [], [], []
    for item in scenes:
        matched.append(align(item.prompt, item))
        for other in scenes:
            if other is item:
                continue
            s = align(other.prompt, item)
            any_other.append(s)
            if other.character == item.character:
                same_char.append(s)
            if other.setting == item.setting:
                same_setting.append(s)
    rows = [
        [
            "any other scene prompt",
            f"{len(matched)} / {len(any_other)}",
            f3(auc(matched, any_other)),
        ],
        [
            "same character, other setting",
            f"{len(matched)} / {len(same_char)}",
            f3(auc(matched, same_char)),
        ],
        [
            "same setting, other character",
            f"{len(matched)} / {len(same_setting)}",
            f3(auc(matched, same_setting)),
        ],
    ]
    tables.append(
        Table(
            "Alignment (SigLIP 2 match probability)",
            ["negatives", "positives / negatives", "AUC"],
            rows,
            note=(
                "Positives: each watercolour scene image with its own prompt. Negatives: "
                "the same image with another scene's prompt. AUC = P(own prompt scores "
                f"higher). Own-prompt scores: median [min, max] {spread(matched)}; other "
                f"prompts: {spread(any_other)}."
            ),
        )
    )
    floor = GateConfig().min_alignment
    floors = sorted({0.02, 0.1, 0.3, 0.5, floor})
    tables.append(
        Table(
            "Alignment floor: share of pairs at or above it",
            [
                "floor",
                "own prompt",
                "same character, other setting",
                "same setting, other character",
                "any other prompt",
            ],
            [
                [
                    f"{f:g}" + (" (default)" if f == floor else ""),
                    *(
                        f"{sum(x >= f for x in xs)}/{len(xs)}"
                        for xs in (matched, same_char, same_setting, any_other)
                    ),
                ]
                for f in floors
            ],
        )
    )
    summary["alignment"] = {
        "auc_any": auc(matched, any_other),
        "auc_same_character": auc(matched, same_char),
        "auc_same_setting": auc(matched, same_setting),
        "matched": matched,
        "mismatched": any_other,
        "matched_pass_rate_at_default_floor": sum(s >= floor for s in matched) / len(matched),
        "mismatched_pass_rate_at_default_floor": sum(s >= floor for s in any_other)
        / len(any_other),
    }

    # ---------------------------------------------------------------- identity
    cfg = GateConfig()
    # (mode, label, scorer, crops?, threshold): the default identity features at the
    # default threshold, then DINOv2 at the threshold it was used with (0.6) until the
    # 2026-11-27 identity fix, for comparison.
    id_modes = [
        ("crop", "SigLIP 2 on OWLv2 crop", scorer, True, cfg.min_character_ratio),
        ("whole", "SigLIP 2 on whole image", whole, False, cfg.min_character_ratio),
        ("dino_crop", "DINOv2 on OWLv2 crop (before the fix)", dino_crop, True, 0.6),
        ("dino_whole", "DINOv2 on whole image (before the fix)", dino_whole, False, 0.6),
    ]
    refsets: dict[str, dict[str, CharacterRefs]] = {m[0]: {} for m in id_modes}
    for c, ds in refs_of.items():
        for mode, _, sc, crops, _ in id_modes:
            query = short_query(CHARACTERS[c]) if crops else None
            refsets[mode][c] = await sc.character_refs(c, ds, query=query)
    id_rows = []
    for mode, label, sc, crops, thr in id_modes:
        pos, neg, detected = [], [], 0
        for item in scenes:
            for c in CHARACTERS:
                result = await sc.score(
                    digests[item], prompt=item.prompt, characters=[refsets[mode][c]]
                )
                (cs,) = result.characters
                (pos if c == item.character else neg).append(cs.ratio)
                if c == item.character:
                    detected += cs.detected
                    cases.append(
                        {
                            "check": f"identity-{mode}",
                            "artifact": digests[item],
                            "character": c,
                            "ratio": cs.ratio,
                            "detected": cs.detected,
                        }
                    )
        tpr = sum(r >= thr for r in pos)
        fpr = sum(r >= thr for r in neg)
        id_rows.append(
            [
                label,
                f"{len(pos)} / {len(neg)}",
                f3(auc(pos, neg)),
                spread(pos),
                spread(neg),
                f"{thr:g}",
                f"{tpr}/{len(pos)}",
                f"{fpr}/{len(neg)}",
                f"{detected}/{len(pos)}" if crops else "-",
            ]
        )
        summary[f"identity_{mode}"] = {
            "features": label,
            "threshold": thr,
            "auc": auc(pos, neg),
            "own_pass": tpr,
            "other_pass": fpr,
            "n_pos": len(pos),
            "n_neg": len(neg),
            "detected": detected,
        }
    ref_stats = {
        c: f"{r.references.mean_pairwise:.3f} (crops {sum(r.references.cropped)}/3)"
        for c, r in refsets["crop"].items()
    }
    tables.append(
        Table(
            "Character identity (ratio to the references' mutual similarity)",
            [
                "features",
                "positives / negatives",
                "AUC",
                "own: median [min, max]",
                "other: median [min, max]",
                "threshold",
                "own pass (ratio >= threshold)",
                "other pass (ratio >= threshold)",
                "own character detected",
            ],
            id_rows,
            note=(
                "Each of the 16 watercolour scenes is scored against its own character's 3 "
                "reference portraits (positive) and each other character's (3 negatives "
                "per scene). The first rows are the identity features the gate uses (SigLIP "
                f"2 image embeddings, default threshold {cfg.min_character_ratio:g}); the "
                "DINOv2 rows are the features used before the 2026-11-27 identity fix, at "
                "the threshold they were used with (0.6). Reference mean pairwise cosine "
                "(SigLIP 2 crop features): "
                + "; ".join(f"{c} {s}" for c, s in ref_stats.items())
                + "."
            ),
        )
    )

    # ---------------------------------------------------------------- style
    style_refs: ReferenceSet = await scorer.style_refs([d for ds in refs_of.values() for d in ds])
    s_pos, s_neg = [], []
    for group, bucket in (("scene", s_pos), ("style_b", s_neg)):
        for item in by_group[group]:
            result = await scorer.score(digests[item], prompt=item.prompt, style=style_refs)
            assert result.style is not None
            bucket.append(result.style.ratio)
    thr = cfg.min_style_ratio
    tables.append(
        Table(
            "Style (CSD ratio to the style references)",
            [
                "positives / negatives",
                "AUC",
                "watercolour",
                "3D render",
                "pass watercolour",
                "pass 3D",
            ],
            [
                [
                    f"{len(s_pos)} / {len(s_neg)}",
                    f3(auc(s_pos, s_neg)),
                    spread(s_pos),
                    spread(s_neg),
                    f"{sum(r >= thr for r in s_pos)}/{len(s_pos)}",
                    f"{sum(r >= thr for r in s_neg)}/{len(s_neg)}",
                ]
            ],
            note=(
                f"Style references: the 12 watercolour reference portraits (mutual cosine "
                f"{style_refs.mean_pairwise:.3f}). Positives: 16 watercolour scenes; "
                f"negatives: 8 scenes of the same characters as glossy 3D renders. Pass: "
                f"ratio >= {thr}."
            ),
        )
    )
    summary["style"] = {"auc": auc(s_pos, s_neg), "pos": s_pos, "neg": s_neg}

    # ---------------------------------------------------------------- aesthetic
    clean = aesthetic.score([store_bytes[digests[i]] for i in scenes])
    degraded = aesthetic.score([degrade(store_bytes[digests[i]]) for i in scenes])
    wins = sum(c > d for c, d in zip(clean, degraded, strict=True))
    tables.append(
        Table(
            "Aesthetic (LAION head)",
            ["pairs", "clean > degraded", "AUC", "clean", "degraded"],
            [
                [
                    str(len(clean)),
                    f"{wins}/{len(clean)}",
                    f3(auc(clean, degraded)),
                    spread(clean),
                    spread(degraded),
                ]
            ],
            note=(
                "Each scene image vs a copy downscaled 6x, blurred and JPEG-compressed at "
                "quality 15. A sanity check that the head prefers clean images, not a "
                "measure of taste."
            ),
        )
    )
    summary["aesthetic"] = {"auc": auc(clean, degraded), "pairs_won": wins, "n": len(clean)}

    # ---------------------------------------------------------------- gate, end to end
    right_pass = wrong_pass = 0
    for item in scenes:
        intruder = next(
            i for i in scenes if i.setting == item.setting and i.character != item.character
        )
        mine = refsets["crop"][item.character]
        good = await scorer.score(digests[item], prompt=item.prompt, characters=[mine])
        bad = await scorer.score(digests[intruder], prompt=item.prompt, characters=[mine])
        decision = gate([good, bad])
        right_pass += decision.verdict(good.artifact).passed
        wrong_pass += decision.verdict(bad.artifact).passed
        cases.append(
            {
                "check": "gate",
                "shot": item.prompt,
                "right": good.artifact,
                "wrong": bad.artifact,
                "best": decision.best,
                "reasons": decision.reasons(),
            }
        )
    tables.append(
        Table(
            "Gate with default thresholds (uncalibrated)",
            ["candidates", "right image passes", "wrong-character image passes"],
            [
                [
                    f"{len(scenes)} shots x 2",
                    f"{right_pass}/{len(scenes)}",
                    f"{wrong_pass}/{len(scenes)}",
                ]
            ],
            note=(
                "Per scene prompt: its own image, and the image of another character in the "
                "same setting, both scored against the prompt and the prompt's character "
                f"references (crops). Defaults: {json.dumps(GateConfig().as_json())}."
            ),
        )
    )
    summary["gate"] = {"right_pass": right_pass, "wrong_pass": wrong_pass, "n": len(scenes)}

    # ---------------------------------------------------------------- reference conditioning
    off, on = [], []
    for item in by_group["cond_off"]:
        twin = next(
            i
            for i in by_group["cond_on"]
            if (i.character, i.setting, i.seed) == (item.character, item.setting, item.seed)
        )
        held_out = refs_of[item.character][1:]  # the conditioning image is refs[0]
        refs = await scorer.character_refs(
            item.character, held_out, query=short_query(CHARACTERS[item.character])
        )
        for it, bucket in ((item, off), (twin, on)):
            result = await scorer.score(digests[it], prompt=it.prompt, characters=[refs])
            bucket.append(result.characters[0].ratio)
    better = sum(b > a for a, b in zip(off, on, strict=True))
    tables.append(
        Table(
            "Reference-image conditioning (identity ratio)",
            ["pairs", "with reference > without", "without", "with reference"],
            [[str(len(off)), f"{better}/{len(off)}", spread(off), spread(on)]],
            note=(
                "Same prompt and seed generated without and with the character's first "
                "reference portrait as a FLUX.2 reference image; identity scored (crops) "
                "against the other two portraits only, so the conditioning image is not "
                "in the reference set."
            ),
        )
    )
    summary["conditioning"] = {"off": off, "on": on, "better": better, "n": len(off)}

    for model in (alignment, dino, aesthetic, detector, style):
        model.unload()
    summary["models"] = {
        "alignment": alignment.name,
        "identity": identity.name,
        "identity before the fix": dino.name,
        "detector": detector.name,
        "style": style.name,
        "aesthetic": aesthetic.name,
    }
    return tables, summary, cases, notes


async def run(images: Path) -> tuple[Path, Path]:
    store = FilesystemArtifactStore(images / "artifacts")
    provider = Flux2KleinProvider(artifacts=store)
    started = time.monotonic()
    digests, runs = await generate_all(provider, store, images / "index.json")
    determinism = await check_determinism(provider, store, digests)
    timing = await timing_samples(provider)
    provider.unload()
    tables, summary, cases, notes = await score_all(store, digests)
    gen = [r["generate_s"] for r in runs if r.get("generate_s") and r["group"] != "cond_on"]
    gen_ref = [r["generate_s"] for r in runs if r.get("generate_s") and r["group"] == "cond_on"]
    peaks = [r["peak_vram_mib"] for r in runs if r.get("peak_vram_mib")]
    gen_rows = [
        ["768x768, 4 steps", str(len(gen)), spread(gen) if gen else "-"],
        [
            "768x768, 4 steps, 1 reference image",
            str(len(gen_ref)),
            spread(gen_ref) if gen_ref else "-",
        ],
    ]
    for size, t in timing.items():
        gen_rows.append(
            [f"{size}, 4 steps", "1", f"{t['generate_s']:.3f} (peak {t['peak_vram_mib']} MiB)"]
        )
    tables.insert(
        0,
        Table(
            "Generation (FLUX.2 klein 4B, GGUF Q6_K + NF4 text encoder)",
            ["setting", "images", "seconds: median [min, max]"],
            gen_rows,
            note=(
                f"Peak VRAM allocated by torch over the generated images: "
                f"{max(peaks):.0f} MiB (excludes the CUDA context). Determinism, over "
                f"{determinism['n']} scenes: identical bytes when regenerated in one process "
                f"(the second time after unload + reload) {determinism['same_process_equal']}/"
                f"{determinism['n']}; identical to the copy stored by an earlier process "
                f"{determinism['equal_to_stored']}/{determinism['n']}, mean absolute pixel "
                f"difference to it "
                + ", ".join(f"{d['mean']:.2f} (max {d['max']:.0f})" for d in determinism["diffs"])
                + " levels of 255. Images "
                "cached by request key, so a rerun only regenerates what is missing (times "
                "are those of the run that generated each image)."
            )
            if peaks
            else None,
        ),
    )
    notes += [
        "Small and synthetic: 4 characters, 4 settings, 2 styles, images from one model "
        "(FLUX.2 klein) judged by other models. The AUCs say the scorers separate these "
        "deliberately different cases; they do not say how they rank near-misses (a "
        "character with the wrong scarf colour), and nothing here is a human judgement.",
        "The gate thresholds are uncalibrated defaults; the pass rates above are at those "
        "defaults on this set only. Calibration against human labels is not done yet (it "
        "needs the hand labels).",
        "SigLIP 2 reads at most 64 text tokens; these prompts fit, long storyboard prompts "
        "with verbatim character descriptions may be truncated.",
        "Identity negatives are other characters with different species / clothing, the "
        "easy case; same-species look-alikes are not tested.",
        "The gate defaults (alignment 0.1, style ratio 0.55) were read off this same set, "
        "between the matching and non-matching scores: the pass rates at them are in-sample "
        "and optimistic. The character ratio 0.8 (SigLIP 2) was read off the keyframe "
        "images of 10 human characters (next note), where it passed 15 of 3424 "
        "other-character crops; on this set the other characters' highest ratio is in the "
        "identity table.",
        "Identity features (2026-11-27 fix): DINOv2's CLS feature, used until then, follows "
        "silhouette and pose more than the character. On the keyframes eval's and a live "
        "run's images of 10 human characters (392 own-character crops, 3424 crops of "
        "another character from another story scored against these references) DINOv2 "
        "had AUC 0.893 and at ratio 0.6 passed 178/392 own and 51/3424 other crops (a girl "
        "in a yellow raincoat 0.84x as a keeper in a navy coat and hat); SigLIP 2 image "
        "embeddings of the same crops had AUC 0.968 and at 0.8 passed 306/392 own and "
        "15/3424 other. The own-character crops there are not labelled by a person "
        "(images the model was asked for and conditioned on), the threshold is in-sample, "
        "and the measurement scripts are outside the repository; the judge calibration "
        "uses hand labels.",
        "Identity misses on this set, looked at by eye: with DINOv2 the own-character images "
        "below 0.6 were plainly the right character (Otto seated or framed from the waist "
        "up against full-body portraits; Juno sitting on the beach); with SigLIP 2 the one "
        "miss is that Juno image, which OWLv2 does not detect, so the whole image is "
        "compared with crops of the references.",
        "Bolt (the robot) was detected in 1 of its 3 reference portraits with the query 'a "
        "boxy grey robot with round orange', so its reference set is mostly whole images "
        "(mutual cosine 0.55 with DINOv2, whose Bolt ratios run up to 1.3; about 0.90 with "
        "SigLIP 2).",
        "Generation is deterministic within a process (also across unload + reload), but a "
        "new process can differ by 1-2 levels of 255 on a few pixels; the job table returns "
        "the stored image for a repeated request, so this does not change cached results.",
    ]
    summary.update(
        {"determinism": determinism, "timing": timing, "wall_s": time.monotonic() - started}
    )
    report = EvalReport(
        eval="scoring",
        title="Keyframe scorer validation: SigLIP 2 (+ OWLv2 crops), DINOv2, CSD, LAION aesthetic",
        subject="local-scorers",
        stamp={
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "dataset": (
                f"generated: {len(CHARACTERS)} characters x {len(SETTINGS)} settings "
                f"(watercolour), 3 reference portraits each, 8 3D-render scenes, 8 + 8 "
                f"conditioning pairs; {len(digests)} images"
            ),
            "image model": f"{MODEL} {MODEL_VERSION}",
            "scorers": [f"{k}: {v}" for k, v in summary["models"].items()],
            "code": source_hash(
                ["studio/scoring/*.py", "studio/media/flux2.py", "evals/scoring.py"]
            ),
        },
        tables=tables,
        summary=summary,
        cases=cases,
        notes=notes,
    )
    return write_report(report)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate the keyframe scorers on this GPU.")
    parser.add_argument("--images", type=Path, required=True, help="image cache directory")
    args = parser.parse_args(argv)
    args.images.mkdir(parents=True, exist_ok=True)
    md, js = asyncio.run(run(args.images))
    print(md, js, sep="\n")


if __name__ == "__main__":
    main()
