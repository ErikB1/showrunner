"""Local image generation with FLUX.2 [klein] 4B, quantised to fit an 8 GB GPU.

::

    provider = Flux2KleinProvider(artifacts=store)       # loads nothing yet
    request = provider.request("a red fox in snow, watercolour", seed=7)
    result = await runner.run(request, provider, labels=...)   # studio.media.jobs
    provider.unload()                                    # give the GPU back (e.g. to the LLM)

Model
-----
FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0, ungated): a 4-step distilled
rectified-flow transformer with a Qwen3-4B text encoder, which also takes **reference
images** (multi-reference editing): :attr:`MediaRequest.references` (artifact digests,
read from the ``artifacts`` store) are passed to the pipeline as conditioning images, for
character consistency. Components and quantisation:

==============  ==============================================  =========  ===========
component       weights (pinned revision)                       download   on the GPU
==============  ==============================================  =========  ===========
transformer     ``unsloth/FLUX.2-klein-4B-GGUF``                3.41 GB    GGUF Q6_K,
                ``flux-2-klein-4b-Q6_K.gguf`` (Apache-2.0)                 bf16 compute
text encoder    ``black-forest-labs/FLUX.2-klein-4B``           8.05 GB    bitsandbytes
                ``text_encoder/`` (Qwen3-4B, bf16)                         NF4 on load
VAE, tokenizer  the same repo (``vae/``, ``tokenizer/``,        0.18 GB    bf16
scheduler       ``scheduler/``, configs)
==============  ==============================================  =========  ===========

Total download about 11.6 GB (fetch once with :func:`download_flux2`; generation reads
the Hugging Face cache only). The request's :attr:`~MediaRequest.model_version`
(:data:`MODEL_VERSION`) names both revisions and the quantisation, so a different
build never hits another's cache.

Requests
--------
``width`` / ``height``: multiples of 16, 256..1024 and at most :data:`MAX_PIXELS` pixels
(768x768 or 1024x576; default :data:`DEFAULT_SIZE`);
``steps``: 1..50 (default 4, what the distilled model is made for); ``seed``: None picks
one from the request key (deterministic). The distilled model has no classifier-free
guidance: a request with a ``negative_prompt``, a ``guidance`` or any ``params`` is
refused (:class:`UnsupportedMediaRequest`) instead of silently ignored, since those
fields would split the cache without changing the image. At most
:data:`MAX_REFERENCES` reference images.

Determinism: the initial noise comes from a CPU ``torch.Generator`` seeded with the
seed, so it is identical on any machine. Measured here: the same request gives identical
bytes within a process, also after :meth:`unload` and reload; a new process can differ by
1-2 levels of 255 on a few pixels (mean 0.01-0.02 levels over 4 images; GPU kernel choice).
The job table returns the stored image for a repeated request, so cached results never
change.

Cost: priced with :func:`kit.llm.pricing.media_cost` from the price table (an explicit
$0 entry, ``diffusers / flux.2-klein-4b``) before anything runs.

GPU memory: all components stay on the GPU while loaded (peak about 7.3 GB at 768x768
with a reference image), so an image has at most :data:`MAX_PIXELS` pixels. :meth:`unload`
drops them and empties the CUDA cache (the next call loads again, about 15 s from a warm
disk cache).
Calls are serialised by a lock and run in a worker thread.
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import io
import threading
import time
from typing import Any

from kit.artifacts import ArtifactStore
from kit.llm.pricing import PriceTable, default_price_table, media_cost
from studio.media.types import GeneratedMedia, MediaRequest, UnsupportedMediaRequest

__all__ = [
    "BASE_FILES",
    "BASE_REPO",
    "DEFAULT_SIZE",
    "DEFAULT_STEPS",
    "GGUF_FILE",
    "GGUF_REPO",
    "MAX_PIXELS",
    "MAX_REFERENCES",
    "MODEL",
    "MODEL_VERSION",
    "PROVIDER",
    "Flux2KleinProvider",
    "download_flux2",
]

PROVIDER = "diffusers"
MODEL = "flux.2-klein-4b"
BASE_REPO = ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294")
BASE_FILES = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "vae/*",
    "transformer/config.json",
    "text_encoder/*",
]
"""What is read from the base repo (not its 7.75 GB bf16 transformer files)."""
GGUF_REPO = ("unsloth/FLUX.2-klein-4B-GGUF", "a09d5bb51ac4000ccd9643d10e9db3ed14200508")
GGUF_FILE = "flux-2-klein-4b-Q6_K.gguf"
MODEL_VERSION = f"bfl@{BASE_REPO[1][:12]}+gguf-q6_k@{GGUF_REPO[1][:12]}+te-nf4"

DEFAULT_SIZE = (768, 768)
DEFAULT_STEPS = 4
MIN_SIDE, MAX_SIDE = 256, 1024
MAX_STEPS = 50
MAX_REFERENCES = 4
MAX_SEED = 2**63
"""torch.Generator.manual_seed takes a signed 64-bit seed."""
MAX_PIXELS = 768 * 768
"""A 1024x1024 image runs out of memory on 8 GB (in the VAE decode); 1024x576 (16:9) has
fewer pixels than 768x768 and fits."""


def download_flux2() -> None:
    """Fetch the model files into the Hugging Face cache (anonymous; about 11.6 GB)."""
    hub = importlib.import_module("huggingface_hub")
    hub.snapshot_download(BASE_REPO[0], revision=BASE_REPO[1], allow_patterns=BASE_FILES)
    hub.hf_hub_download(GGUF_REPO[0], GGUF_FILE, revision=GGUF_REPO[1])


class Flux2KleinProvider:
    """A :class:`~studio.media.types.MediaProvider` for FLUX.2 [klein] 4B (module docstring).

    ``artifacts`` is the store reference images are read from (required only for requests
    with references). ``table`` defaults to the built-in price table.
    """

    def __init__(
        self,
        *,
        artifacts: ArtifactStore | None = None,
        device: str = "cuda",
        table: PriceTable | None = None,
    ) -> None:
        self.artifacts = artifacts
        self.device = device
        self.table = table if table is not None else default_price_table()
        self._lock = threading.Lock()
        self._pipe: Any = None

    @property
    def name(self) -> str:
        return PROVIDER

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    def request(
        self,
        prompt: str,
        *,
        seed: int | None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        references: tuple[str, ...] = (),
    ) -> MediaRequest:
        """A request this provider serves (defaults filled in, so equal intents share a
        key)."""
        return MediaRequest(
            kind="image",
            provider=PROVIDER,
            model=MODEL,
            model_version=MODEL_VERSION,
            prompt=prompt,
            seed=seed,
            width=width or DEFAULT_SIZE[0],
            height=height or DEFAULT_SIZE[1],
            steps=steps or DEFAULT_STEPS,
            references=references,
        )

    def _check(self, r: MediaRequest) -> tuple[int, int, int]:
        if r.kind != "image":
            raise UnsupportedMediaRequest(f"{PROVIDER} makes images, not {r.kind}")
        if r.provider != PROVIDER or r.model != MODEL:
            raise UnsupportedMediaRequest(f"request is for {r.provider}/{r.model}")
        if r.model_version != MODEL_VERSION:
            raise UnsupportedMediaRequest(
                f"request wants weights {r.model_version!r}; this build is {MODEL_VERSION!r}"
            )
        if r.negative_prompt or r.guidance is not None or r.params:
            raise UnsupportedMediaRequest(
                "FLUX.2 klein is guidance-distilled: no negative_prompt, guidance or params"
            )
        width, height = r.width or DEFAULT_SIZE[0], r.height or DEFAULT_SIZE[1]
        for side in (width, height):
            if side % 16 or not MIN_SIDE <= side <= MAX_SIDE:
                raise UnsupportedMediaRequest(
                    f"width and height must be multiples of 16 in {MIN_SIDE}..{MAX_SIDE}, "
                    f"got {width}x{height}"
                )
        if width * height > MAX_PIXELS:
            raise UnsupportedMediaRequest(
                f"at most {MAX_PIXELS} pixels (768x768, 1024x576) on 8 GB, got {width}x{height}"
            )
        steps = r.steps or DEFAULT_STEPS
        if steps > MAX_STEPS:
            raise UnsupportedMediaRequest(f"at most {MAX_STEPS} steps, got {steps}")
        if len(r.references) > MAX_REFERENCES:
            raise UnsupportedMediaRequest(f"at most {MAX_REFERENCES} reference images")
        if r.seed is not None and r.seed >= MAX_SEED:
            raise UnsupportedMediaRequest(f"seed must be below 2**63, got {r.seed}")
        if r.references and self.artifacts is None:
            raise UnsupportedMediaRequest("reference images need an artifact store")
        return width, height, steps

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        """Generate one PNG (``idempotency_key`` is unused: a local model is not paid)."""
        width, height, steps = self._check(request)
        cost = media_cost(self.table, provider=PROVIDER, model=MODEL, unit="image", quantity=1)
        references = []
        if request.references:
            assert self.artifacts is not None
            references = [await self.artifacts.get(d) for d in request.references]
        seed = request.seed if request.seed is not None else int(request.key[:8], 16)
        png, metadata = await asyncio.to_thread(
            self._generate, request.prompt, seed, width, height, steps, references
        )
        metadata["references"] = list(request.references)
        return GeneratedMedia(data=png, media_type="image/png", cost=cost, metadata=metadata)

    def _load(self) -> Any:
        torch = importlib.import_module("torch")
        diffusers = importlib.import_module("diffusers")
        transformers = importlib.import_module("transformers")
        hub = importlib.import_module("huggingface_hub")
        try:
            base = hub.snapshot_download(
                BASE_REPO[0],
                revision=BASE_REPO[1],
                allow_patterns=BASE_FILES,
                local_files_only=True,
            )
            gguf = hub.hf_hub_download(
                GGUF_REPO[0], GGUF_FILE, revision=GGUF_REPO[1], local_files_only=True
            )
        except Exception as exc:
            raise RuntimeError(
                "FLUX.2 klein weights are not in the Hugging Face cache: run "
                "studio.media.flux2.download_flux2() once"
            ) from exc
        bf16 = torch.bfloat16
        text_encoder = transformers.Qwen3ForCausalLM.from_pretrained(
            base,
            subfolder="text_encoder",
            dtype=bf16,
            quantization_config=transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bf16
            ),
            device_map={"": self.device},
            local_files_only=True,
        )
        transformer = diffusers.Flux2Transformer2DModel.from_single_file(
            gguf,
            quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=bf16),
            config=base,
            subfolder="transformer",
            dtype=bf16,
            local_files_only=True,
        )
        pipe = diffusers.Flux2KleinPipeline.from_pretrained(
            base,
            transformer=transformer,
            text_encoder=text_encoder,
            dtype=bf16,
            local_files_only=True,
        )
        pipe.transformer.to(self.device)
        pipe.vae.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _generate(
        self,
        prompt: str,
        seed: int,
        width: int,
        height: int,
        steps: int,
        references: list[bytes],
    ) -> tuple[bytes, dict[str, Any]]:
        torch = importlib.import_module("torch")
        image_mod = importlib.import_module("PIL.Image")
        with self._lock:
            load_s = 0.0
            if self._pipe is None:
                started = time.monotonic()
                self._pipe = self._load()
                load_s = time.monotonic() - started
            cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            refs = [image_mod.open(io.BytesIO(b)).convert("RGB") for b in references]
            started = time.monotonic()
            with torch.inference_mode():
                image = self._pipe(
                    prompt=prompt,
                    image=refs or None,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=1.0,
                    generator=torch.Generator("cpu").manual_seed(seed),
                ).images[0]
            seconds = time.monotonic() - started
            peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        buf = io.BytesIO()
        image.save(buf, format="PNG", compress_level=6)
        metadata: dict[str, Any] = {
            "model": MODEL,
            "model_version": MODEL_VERSION,
            "base": f"{BASE_REPO[0]}@{BASE_REPO[1]}",
            "transformer": f"{GGUF_REPO[0]}@{GGUF_REPO[1]}/{GGUF_FILE}",
            "text_encoder_quantization": "bitsandbytes-nf4",
            "seed": seed,
            "steps": steps,
            "width": image.width,
            "height": image.height,
            "generate_s": round(seconds, 3),
            "load_s": round(load_s, 3),
            "peak_vram_mib": round(peak, 1) if peak is not None else None,
            "torch": str(torch.__version__),
            "diffusers": str(importlib.import_module("diffusers").__version__),
        }
        return buf.getvalue(), metadata

    def unload(self) -> None:
        """Drop the pipeline and release the GPU memory it held."""
        with self._lock:
            if self._pipe is None:
                return
            self._pipe = None
            gc.collect()
            torch = importlib.import_module("torch")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
