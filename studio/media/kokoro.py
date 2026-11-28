"""Local narration with Kokoro-82M (ONNX, on the CPU).

::

    voice = KokoroProvider()                       # loads nothing yet
    request = voice.request("A small fox sets out at dawn.")
    result = await runner.run(request, voice, labels=...)   # studio.media.jobs

Model
-----
Kokoro-82M v1.0 (hexgrad, Apache-2.0), the ONNX export hosted ungated at
``fastrtc/kokoro-onnx`` (MIT; pinned revision :data:`REPO`): ``kokoro-v1.0.onnx``
(325 MB, fp32) and ``voices-v1.0.bin`` (28 MB, every voice), about 0.35 GB in all, fetched
once with :func:`download_kokoro`. It runs with ``onnxruntime`` on the **CPU** through the
``kokoro-onnx`` package (phonemes from its bundled espeak-ng), so it never needs the GPU:
about 1.3 s for 6 s of speech here (measured, one 19-word sentence). Output: 24 kHz mono
16-bit WAV.

Requests: ``kind="tts"``, ``prompt``: the text; ``params``: ``voice`` (default
:data:`DEFAULT_VOICE`, an American English female voice) and ``lang``. No seed: the same
request gave the same samples twice here (measured), and the job table keeps the first
result anyway. Cost: an explicit $0 entry in the price table (``onnxruntime /
kokoro-82m``, unit ``character``), priced before anything runs.
"""

from __future__ import annotations

import asyncio
import importlib
import threading
from typing import Any

from kit.llm.pricing import PriceTable, default_price_table, media_cost
from studio.media.types import GeneratedMedia, MediaRequest, UnsupportedMediaRequest
from studio.media.wav import pcm16_wav

__all__ = [
    "DEFAULT_VOICE",
    "MODEL",
    "MODEL_VERSION",
    "PROVIDER",
    "KokoroProvider",
    "download_kokoro",
]

PROVIDER = "onnxruntime"
MODEL = "kokoro-82m"
REPO = ("fastrtc/kokoro-onnx", "8d07950c9b6c87ce6809e9bba7bd494336217c2a")
FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
MODEL_VERSION = f"kokoro-v1.0-onnx@{REPO[1][:12]}"
DEFAULT_VOICE = "af_heart"
DEFAULT_LANG = "en-us"
MAX_CHARS = 2000


def download_kokoro() -> None:
    """Fetch the model files into the Hugging Face cache (anonymous; about 0.35 GB)."""
    hub = importlib.import_module("huggingface_hub")
    hub.snapshot_download(REPO[0], revision=REPO[1], allow_patterns=list(FILES))


class KokoroProvider:
    """A ``tts`` :class:`~studio.media.MediaProvider` (see the module docstring)."""

    def __init__(self, *, voice: str = DEFAULT_VOICE, table: PriceTable | None = None) -> None:
        self.voice = voice
        self.table = table if table is not None else default_price_table()
        self._lock = threading.Lock()
        self._model: Any = None

    @property
    def name(self) -> str:
        return PROVIDER

    def request(self, text: str) -> MediaRequest:
        return MediaRequest(
            kind="tts",
            provider=PROVIDER,
            model=MODEL,
            model_version=MODEL_VERSION,
            prompt=text,
            params={"voice": self.voice, "lang": DEFAULT_LANG},
        )

    def _check(self, r: MediaRequest) -> tuple[str, str]:
        if r.kind != "tts" or r.provider != PROVIDER or r.model != MODEL:
            raise UnsupportedMediaRequest(f"not a Kokoro request: {r.provider}/{r.model}")
        if r.model_version != MODEL_VERSION:
            raise UnsupportedMediaRequest(f"request wants {r.model_version!r}, not {MODEL_VERSION}")
        if not r.prompt.strip() or len(r.prompt) > MAX_CHARS:
            raise UnsupportedMediaRequest(f"the text must have 1..{MAX_CHARS} characters")
        params = dict(r.params)
        voice, lang = params.get("voice"), params.get("lang")
        if (
            not isinstance(voice, str)
            or not isinstance(lang, str)
            or set(params) - {"voice", "lang"}
        ):
            raise UnsupportedMediaRequest("params are voice and lang (strings)")
        return voice, lang

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        voice, lang = self._check(request)
        cost = media_cost(
            self.table, provider=PROVIDER, model=MODEL, unit="character",
            quantity=len(request.prompt),
        )  # fmt: skip
        data, seconds = await asyncio.to_thread(self._speak, request.prompt, voice, lang)
        return GeneratedMedia(
            data=data,
            media_type="audio/wav",
            cost=cost,
            metadata={"voice": voice, "lang": lang, "sample_rate": 24_000,
                      "duration_s": seconds, "repo": f"{REPO[0]}@{REPO[1]}"},
        )  # fmt: skip

    def _load(self) -> Any:
        hub = importlib.import_module("huggingface_hub")
        try:
            root = hub.snapshot_download(
                REPO[0], revision=REPO[1], allow_patterns=list(FILES), local_files_only=True
            )
        except Exception as exc:
            raise RuntimeError(
                "Kokoro weights are not in the Hugging Face cache: run "
                "studio.media.kokoro.download_kokoro() once"
            ) from exc
        kokoro = importlib.import_module("kokoro_onnx")
        return kokoro.Kokoro(f"{root}/{FILES[0]}", f"{root}/{FILES[1]}")

    def _speak(self, text: str, voice: str, lang: str) -> tuple[bytes, float]:
        np = importlib.import_module("numpy")
        with self._lock:
            if self._model is None:
                self._model = self._load()
            samples, rate = self._model.create(text, voice=voice, speed=1.0, lang=lang)
        pcm = np.clip(np.asarray(samples, dtype="float32"), -1.0, 1.0) * 32767.0
        return pcm16_wav(pcm.astype("int16").tolist(), rate=int(rate)), len(samples) / rate

    def unload(self) -> None:
        with self._lock:
            self._model = None
