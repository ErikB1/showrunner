"""The local scoring models (``media`` extra; GPU if present).

=========================  ===========================================  ===========  =========
class                      weights (Hugging Face, pinned revision)      download     licence
=========================  ===========================================  ===========  =========
:class:`SiglipAlignment`   ``google/siglip2-base-patch16-384``          1.50 GB      Apache-2.0
:class:`DinoEmbedder`      ``facebook/dinov2-base``                     0.35 GB      Apache-2.0
:class:`OwlDetector`       ``google/owlv2-base-patch16-ensemble``       0.62 GB      Apache-2.0
:class:`CsdStyleEmbedder`  ``yuxi-liu-wired/CSD`` ``model.safetensors``  0.61 GB      MIT
                           (CSD ViT-L, Somepalli et al. 2024) on the
                           ``openai/clip-vit-large-patch14`` config
:class:`LaionAesthetic`    LAION aesthetic predictor v2 head            3.7 MB +     Apache-2.0
                           (``sac+logos+ava1-l14-linearMSE.pth``, from  CLIP L/14    (head);
                           ``camenduru/improved-aesthetic-predictor``,  1.71 GB     CLIP: MIT
                           sha256-checked against the original
                           ``christophschuhmann/improved-aesthetic-predictor``) on
                           ``openai/clip-vit-large-patch14`` (also the
                           config / processor of CSD)
=========================  ===========================================  ===========  =========

Total download on a clean Hugging Face cache: about 4.8 GB (4.5 GiB): CLIP L/14 1.71 GB,
SigLIP 2 1.50 GB, OWLv2 0.62 GB, CSD 0.61 GB, DINOv2 0.35 GB, the head 3.7 MB. On the
development machine CLIP L/14 was already cached, so only about 3.1 GB was fetched.

Weights are read from the Hugging Face cache only (``local_files_only``; nothing is
fetched at scoring time): fetch them once with :func:`download_scoring_models`. Every
model is loaded on its first call (construction is cheap and imports nothing
heavy until then) and can give its memory back with :meth:`unload` (the next call loads
it again): the keyframes stage alternates the GPU between these, the image model and
the LLM. On CUDA the weights run in float16, on CPU in float32. Each model serialises
its own calls with a lock (callers run them in worker threads).

Notes per model
---------------
* **SigLIP 2** scores ``sigmoid(logit)`` of (image, prompt): the model's match
  probability. Its text tower reads at most 64 tokens: longer prompts are truncated (the
  start of the prompt is what is scored). Text is lower-cased, as in its training.
  It is also the **identity** embedder (:meth:`SiglipAlignment.embed`: the image
  embedding of the crop, padded to a square), one model in memory for both. On the
  keyframe images of 10 human characters, DINOv2's CLS feature followed silhouette and
  pose more than the character: a girl in a yellow raincoat standing full-body scored
  0.84x as a keeper in a navy coat and hat, while the keeper herself, in her scenes,
  scored 0.10-0.70x. SigLIP 2's image embedding separated own from other characters
  better (AUC 0.968 vs 0.893 over 392 own / 3424 other-character crops; the
  measurement is in ``evals/reports/scoring-local-scorers-<date>.md``).
* **DINOv2** (:class:`DinoEmbedder`, kept for comparison in the scorer validation): the
  CLS embedding (after the final layer norm) of the crop, padded to a square (the
  processor's centre crop would cut a tall crop's head and feet).
* **OWLv2**: boxes above ``threshold`` for one text query, overlapping boxes merged
  (non-maximum suppression at IoU 0.5), best first.
* **CSD**: the weights are an OpenAI-CLIP ViT-L/14 visual tower fine-tuned for style,
  plus a 1024x768 style projection; they are mapped onto ``transformers``'
  ``CLIPVisionModel`` (same architecture, QuickGELU) and the style vector is
  ``normalize(pooled @ style_projection)``, as in the CSD reference code.
* **LAION aesthetic**: the MLP head on the normalised CLIP ViT-L/14 image embedding;
  scores are on the AVA 1-10 scale. For ranking only.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import io
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from studio.scoring.models import Box

__all__ = [
    "AESTHETIC_HEAD_SHA256",
    "SCORING_MODELS",
    "CsdStyleEmbedder",
    "DinoEmbedder",
    "LaionAesthetic",
    "OwlDetector",
    "SiglipAlignment",
    "download_scoring_models",
]

SIGLIP2 = ("google/siglip2-base-patch16-384", "f775b65a79762255128c981547af89addcfe0f88")
DINOV2 = ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415")
OWLV2 = ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d")
CLIP_L = ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41")
CSD = ("yuxi-liu-wired/CSD", "cd2dac3ad9398e42906127bc44988a6de47abe68")
AESTHETIC = ("camenduru/improved-aesthetic-predictor", "7b2449be1264fcd9a1cf92e3d30dd29af989c836")
AESTHETIC_FILE = "sac+logos+ava1-l14-linearMSE.pth"
AESTHETIC_HEAD_SHA256 = "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0"
"""sha256 of the head file in the original GitHub repository (checked on load)."""

SCORING_MODELS: dict[tuple[str, str], list[str]] = {
    SIGLIP2: ["*.json", "model.safetensors", "tokenizer.model"],
    DINOV2: ["*.json", "model.safetensors"],
    OWLV2: ["*.json", "model.safetensors", "merges.txt", "vocab.json"],
    CLIP_L: ["*.json", "model.safetensors", "merges.txt", "vocab.json"],
    CSD: ["model.safetensors", "config.json"],
    AESTHETIC: [AESTHETIC_FILE],
}
"""(repo, revision) -> the files the scorers read."""


def download_scoring_models() -> None:
    """Fetch every scoring model's files into the Hugging Face cache (anonymous)."""
    hub = importlib.import_module("huggingface_hub")
    for (repo, revision), patterns in SCORING_MODELS.items():
        hub.snapshot_download(repo, revision=revision, allow_patterns=patterns)


def _torch() -> Any:
    return importlib.import_module("torch")


def _open(data: bytes) -> Any:
    image_mod = importlib.import_module("PIL.Image")
    with image_mod.open(io.BytesIO(data)) as im:
        return im.convert("RGB")


def _crop_square(image: Any, box: Box | None) -> Any:
    """``image`` cropped to ``box`` (if any) and padded to a square with mid-grey."""
    image_mod = importlib.import_module("PIL.Image")
    if box is not None:
        image = image.crop((box.x0, box.y0, min(box.x1, image.width), min(box.y1, image.height)))
    side = max(image.width, image.height)
    canvas = image_mod.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def _normalize(t: Any) -> list[list[float]]:
    torch = _torch()
    t = torch.nn.functional.normalize(t.float(), dim=-1)
    return [[float(x) for x in row] for row in t.cpu()]


class _Local:
    """Lazy loading, a lock, and :meth:`unload`."""

    repo: tuple[str, str]

    def __init__(self, device: str | None = None) -> None:
        self._device = device
        self._lock = threading.Lock()
        self._loaded: Any = None

    @property
    def name(self) -> str:
        return f"{self.repo[0]}@{self.repo[1]}"

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = "cuda" if _torch().cuda.is_available() else "cpu"
        return self._device

    @property
    def dtype(self) -> Any:
        torch = _torch()
        return torch.float16 if self.device.startswith("cuda") else torch.float32

    def _load(self) -> Any:
        raise NotImplementedError

    def _get(self) -> Any:
        if self._loaded is None:
            self._loaded = self._load()
        return self._loaded

    def unload(self) -> None:
        """Drop the weights and release cached GPU memory."""
        with self._lock:
            if self._loaded is None:
                return
            self._loaded = None
            gc.collect()
            torch = _torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class SiglipAlignment(_Local):
    """Prompt-image match probability with SigLIP 2, and image embeddings for identity
    (see the module docstring)."""

    repo = SIGLIP2
    max_text_tokens = 64

    def _load(self) -> Any:
        tf = importlib.import_module("transformers")
        model = tf.AutoModel.from_pretrained(
            self.repo[0], revision=self.repo[1], dtype=self.dtype, local_files_only=True
        ).to(self.device)
        processor = tf.AutoProcessor.from_pretrained(
            self.repo[0], revision=self.repo[1], local_files_only=True
        )
        return model.eval(), processor

    def score(self, prompt: str, images: Sequence[bytes]) -> list[float]:
        if not images:
            return []
        torch = _torch()
        with self._lock:
            model, processor = self._get()
            inputs = processor(
                text=[prompt.lower()],
                images=[_open(b) for b in images],
                padding="max_length",
                max_length=self.max_text_tokens,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            with torch.inference_mode():
                logits = model(**inputs).logits_per_image[:, 0]
            return [float(p) for p in torch.sigmoid(logits.float()).cpu()]

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        """Unit image embeddings (of each box's crop, padded to a square): identity."""
        if not images:
            return []
        if boxes is not None and len(boxes) != len(images):
            raise ValueError("one box (or None) per image")
        torch = _torch()
        pil = [
            _crop_square(_open(b), boxes[i] if boxes is not None else None)
            for i, b in enumerate(images)
        ]
        with self._lock:
            model, processor = self._get()
            pixels = processor(images=pil, return_tensors="pt")["pixel_values"]
            with torch.inference_mode():
                out = model.get_image_features(pixel_values=pixels.to(self.device, self.dtype))
            # transformers 5 returns an output object (the embedding is its pooler_output)
            return _normalize(out if torch.is_tensor(out) else out.pooler_output)


class DinoEmbedder(_Local):
    """DINOv2 CLS embeddings of (cropped, square-padded) images, for identity."""

    repo = DINOV2

    def _load(self) -> Any:
        tf = importlib.import_module("transformers")
        model = tf.AutoModel.from_pretrained(
            self.repo[0], revision=self.repo[1], dtype=self.dtype, local_files_only=True
        ).to(self.device)
        processor = tf.AutoImageProcessor.from_pretrained(
            self.repo[0], revision=self.repo[1], local_files_only=True
        )
        return model.eval(), processor

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        if not images:
            return []
        if boxes is not None and len(boxes) != len(images):
            raise ValueError("one box (or None) per image")
        torch = _torch()
        pil = [
            _crop_square(_open(b), boxes[i] if boxes is not None else None)
            for i, b in enumerate(images)
        ]
        with self._lock:
            model, processor = self._get()
            pixels = processor(images=pil, return_tensors="pt")["pixel_values"]
            with torch.inference_mode():
                out = model(pixel_values=pixels.to(self.device, self.dtype))
            return _normalize(out.pooler_output)


def _nms(boxes: list[Box], iou: float = 0.5) -> list[Box]:
    def overlap(a: Box, b: Box) -> float:
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        if w <= 0 or h <= 0:
            return 0.0
        inter = w * h
        area = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter
        return inter / area

    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: -b.score):
        if all(overlap(box, k) < iou for k in kept):
            kept.append(box)
    return kept


class OwlDetector(_Local):
    """Zero-shot boxes for a text query with OWLv2 (see the module docstring)."""

    repo = OWLV2

    def __init__(
        self, device: str | None = None, *, threshold: float = 0.1, min_side: int = 24
    ) -> None:
        super().__init__(device)
        self.threshold = threshold
        """UNCALIBRATED: OWLv2's suggested default for open-vocabulary queries."""
        self.min_side = min_side

    def _load(self) -> Any:
        tf = importlib.import_module("transformers")
        model = tf.Owlv2ForObjectDetection.from_pretrained(
            self.repo[0], revision=self.repo[1], dtype=self.dtype, local_files_only=True
        ).to(self.device)
        processor = tf.Owlv2Processor.from_pretrained(
            self.repo[0], revision=self.repo[1], local_files_only=True
        )
        return model.eval(), processor

    def detect(self, image: bytes, query: str) -> list[Box]:
        torch = _torch()
        pil = _open(image)
        with self._lock:
            model, processor = self._get()
            inputs = processor(text=[[query]], images=pil, return_tensors="pt", truncation=True).to(
                self.device
            )
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            with torch.inference_mode():
                outputs = model(**inputs)
            # OWLv2 pads the image to a square at the bottom / right: boxes are in the
            # padded frame, so post-process against the padded size and clip.
            side = max(pil.width, pil.height)
            (result,) = processor.post_process_grounded_object_detection(
                outputs, threshold=self.threshold, target_sizes=[(side, side)]
            )
        boxes = []
        for (x0, y0, x1, y1), score in zip(
            result["boxes"].float().cpu().tolist(),
            result["scores"].float().cpu().tolist(),
            strict=True,
        ):
            bx0, by0 = max(0, round(x0)), max(0, round(y0))
            bx1, by1 = min(pil.width, round(x1)), min(pil.height, round(y1))
            if bx1 - bx0 >= self.min_side and by1 - by0 >= self.min_side:
                boxes.append(Box(bx0, by0, bx1, by1, float(score)))
        return _nms(boxes)


def _clip_vision_config() -> Any:
    tf = importlib.import_module("transformers")
    return tf.CLIPConfig.from_pretrained(
        CLIP_L[0], revision=CLIP_L[1], local_files_only=True
    ).vision_config


def _clip_processor() -> Any:
    tf = importlib.import_module("transformers")
    return tf.CLIPImageProcessor.from_pretrained(
        CLIP_L[0], revision=CLIP_L[1], local_files_only=True
    )


def _csd_to_hf(sd: dict[str, Any], layers: int) -> dict[str, Any]:
    """CSD's OpenAI-CLIP visual tower keys -> ``CLIPVisionModel`` keys."""
    out = {
        "vision_model.embeddings.class_embedding": sd["backbone.class_embedding"],
        "vision_model.embeddings.patch_embedding.weight": sd["backbone.conv1.weight"],
        "vision_model.embeddings.position_embedding.weight": sd["backbone.positional_embedding"],
        "vision_model.pre_layrnorm.weight": sd["backbone.ln_pre.weight"],
        "vision_model.pre_layrnorm.bias": sd["backbone.ln_pre.bias"],
        "vision_model.post_layernorm.weight": sd["backbone.ln_post.weight"],
        "vision_model.post_layernorm.bias": sd["backbone.ln_post.bias"],
    }
    for i in range(layers):
        src, dst = f"backbone.transformer.resblocks.{i}.", f"vision_model.encoder.layers.{i}."
        for name, part in zip(
            ("q_proj", "k_proj", "v_proj"),
            sd[src + "attn.in_proj_weight"].chunk(3, dim=0),
            strict=True,
        ):
            out[dst + f"self_attn.{name}.weight"] = part
        for name, part in zip(
            ("q_proj", "k_proj", "v_proj"),
            sd[src + "attn.in_proj_bias"].chunk(3, dim=0),
            strict=True,
        ):
            out[dst + f"self_attn.{name}.bias"] = part
        pairs = {
            "attn.out_proj": "self_attn.out_proj",
            "ln_1": "layer_norm1",
            "ln_2": "layer_norm2",
            "mlp.c_fc": "mlp.fc1",
            "mlp.c_proj": "mlp.fc2",
        }
        for a, b in pairs.items():
            out[dst + b + ".weight"] = sd[src + a + ".weight"]
            out[dst + b + ".bias"] = sd[src + a + ".bias"]
    return out


class CsdStyleEmbedder(_Local):
    """CSD style vectors (see the module docstring)."""

    repo = CSD

    def _load(self) -> Any:
        torch = _torch()
        tf = importlib.import_module("transformers")
        hub = importlib.import_module("huggingface_hub")
        st = importlib.import_module("safetensors.torch")
        path = hub.hf_hub_download(
            self.repo[0], "model.safetensors", revision=self.repo[1], local_files_only=True
        )
        sd = st.load_file(path)
        config = _clip_vision_config()
        model = tf.CLIPVisionModel(config)
        # Older transformers name the tower's keys "vision_model.*", newer ones do not.
        prefixed = any(k.startswith("vision_model.") for k in model.state_dict())
        mapped = {
            (k if prefixed else k.removeprefix("vision_model.")): v.float()
            for k, v in _csd_to_hf(sd, config.num_hidden_layers).items()
        }
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        # position_ids is a buffer CLIPVisionModel builds itself; nothing else may be missing.
        missing = [k for k in missing if not k.endswith("position_ids")]
        if missing or unexpected:
            raise RuntimeError(
                f"CSD weights do not fit: missing {missing}, unexpected {unexpected}"
            )
        projection = sd["last_layer_style"].to(self.device, self.dtype)
        model = model.to(self.device, self.dtype).eval()
        del sd
        return model, projection, _clip_processor(), torch

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        if not images:
            return []
        if boxes is not None and len(boxes) != len(images):
            raise ValueError("one box (or None) per image")
        pil = [
            _crop_square(_open(b), boxes[i]) if boxes is not None and boxes[i] else _open(b)
            for i, b in enumerate(images)
        ]
        with self._lock:
            model, projection, processor, torch = self._get()
            pixels = processor(images=pil, return_tensors="pt")["pixel_values"]
            with torch.inference_mode():
                pooled = model(pixel_values=pixels.to(self.device, self.dtype)).pooler_output
                return _normalize(pooled @ projection)


class LaionAesthetic(_Local):
    """LAION aesthetic predictor v2 (see the module docstring)."""

    repo = AESTHETIC

    @property
    def name(self) -> str:
        return f"laion-aesthetic-v2-linearMSE@{AESTHETIC_HEAD_SHA256[:12]}+{CLIP_L[0]}@{CLIP_L[1]}"

    def _load(self) -> Any:
        torch = _torch()
        tf = importlib.import_module("transformers")
        hub = importlib.import_module("huggingface_hub")
        path = Path(
            hub.hf_hub_download(
                self.repo[0], AESTHETIC_FILE, revision=self.repo[1], local_files_only=True
            )
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != AESTHETIC_HEAD_SHA256:
            raise RuntimeError(f"aesthetic head sha256 {digest} != {AESTHETIC_HEAD_SHA256}")
        nn = torch.nn
        head = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        head.load_state_dict({k.removeprefix("layers."): v for k, v in state.items()})
        clip = tf.CLIPVisionModelWithProjection.from_pretrained(
            CLIP_L[0], revision=CLIP_L[1], dtype=self.dtype, local_files_only=True
        ).to(self.device)
        return clip.eval(), head.to(self.device).eval(), _clip_processor(), torch

    def score(self, images: Sequence[bytes]) -> list[float]:
        if not images:
            return []
        with self._lock:
            clip, head, processor, torch = self._get()
            pixels = processor(images=[_open(b) for b in images], return_tensors="pt")
            with torch.inference_mode():
                embeds = clip(pixel_values=pixels["pixel_values"].to(self.device, self.dtype))
                unit = torch.nn.functional.normalize(embeds.image_embeds.float(), dim=-1)
                return [float(s) for s in head(unit)[:, 0].cpu()]
