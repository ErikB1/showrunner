"""Local music with ACE-Step 1.5 (turbo, DiT only) on an 8 GB GPU.

::

    music = AceStepProvider()                              # loads nothing yet
    request = music.request("calm piano underscore, no vocals", duration_s=38, seed=7)
    result = await runner.run(request, music, labels=...)  # studio.media.jobs
    music.unload()                                         # (nothing stays loaded)

Model
-----
ACE-Step 1.5 (ACE Studio and StepFun, MIT licence, generated music usable commercially
per the model card), ungated at ``ACE-Step/Ace-Step1.5`` (pinned revision :data:`REPO`).
The full system has a language-model planner (0.6B to 4B) in front of a diffusion
transformer; its own GPU table runs the DiT **without** the planner on small cards, and
that is what this provider does (the planner would need ``vllm`` / ``nano-vllm`` and a
transformers version this project does not use). Components read from the snapshot:

====================  =================================================  ========
component             files                                              download
====================  =================================================  ========
text encoder          ``Qwen3-Embedding-0.6B/`` (bf16)                   1.2 GB
DiT, turbo (8 steps)  ``acestep-v15-turbo/`` (bf16, its own modelling    4.5 GB
                      code: ``modeling_acestep_v15_turbo.py``)
VAE (Oobleck, 48 kHz) ``vae/``                                            0.3 GB
====================  =================================================  ========

About 6.0 GB in all (:func:`download_acestep`). The DiT's modelling code comes with the
weights (``trust_remote_code`` style, pinned to the revision, read before use); it is
built on the GPU directly and loaded from ``model.safetensors`` (``from_pretrained`` of
transformers 5 initialises on the meta device, which that code's quantiser does not
allow). The conditioning follows the reference implementation's text-to-music path: the
caption and metadata in its ``# Instruction / # Caption / # Metas`` template through the
text encoder, ``[Instrumental]`` as the lyrics (token embeddings only), the model's
silence latent as the source and the timbre reference, 8 Euler steps with shift 3.

GPU memory: the three components are loaded **in turn** for each request (text encoder,
then the DiT, then the VAE), each freed before the next loads, so the peak is the DiT's
(about 4.5 GB); all three at once (6 GB) ran out of memory decoding 38 s of music on an
8 GB card in a live run. Nothing stays loaded between requests (:meth:`unload` has nothing
to do). Measured here (RTX 4060 Laptop, 8 GB, warm disk cache): about 1 s to load each
part, 0.7 s of diffusion and 0.7 s of VAE decoding for 30 s of music; the same request
gave identical bytes in two processes. The pieces often end before the requested length (a
song's ending, then silence: 4-10 s early in 2 of 3 seeds tried at 30 s), so the audio
stage asks for more than it needs and the assembly trims and fades it.

Requests: ``kind="music"``, ``prompt``: the caption, ``seed``, ``params``:
``duration_s`` (10..240). Output: 48 kHz stereo 16-bit WAV, peak-normalised to at most
full scale. Cost: an explicit $0 entry (``transformers / ace-step-1.5-turbo``, unit
``second``).
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import threading
import time
from typing import Any

from kit.llm.pricing import PriceTable, default_price_table, media_cost
from studio.media.types import GeneratedMedia, MediaRequest, UnsupportedMediaRequest
from studio.media.wav import pcm16_wav

__all__ = [
    "MAX_DURATION_S",
    "MIN_DURATION_S",
    "MODEL",
    "MODEL_VERSION",
    "PROVIDER",
    "AceStepProvider",
    "download_acestep",
]

PROVIDER = "transformers"
MODEL = "ace-step-1.5-turbo"
REPO = ("ACE-Step/Ace-Step1.5", "19671f406d603126926c1b7e2adc169acbcade22")
PATTERNS = ["Qwen3-Embedding-0.6B/*", "acestep-v15-turbo/*", "vae/*"]
MODEL_VERSION = f"acestep@{REPO[1][:12]}+dit-only+turbo-8step-shift3"
MIN_DURATION_S, MAX_DURATION_S = 10, 240
LATENT_HZ = 25
"""Latent frames per second (48 kHz audio, 1920 samples per frame)."""
SAMPLE_RATE = 48_000
_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"


def download_acestep() -> None:
    """Fetch the model files into the Hugging Face cache (anonymous; about 6.0 GB)."""
    hub = importlib.import_module("huggingface_hub")
    hub.snapshot_download(REPO[0], revision=REPO[1], allow_patterns=PATTERNS)


def text_prompt(caption: str, duration_s: int) -> str:
    """The text encoder's input (the reference implementation's template)."""
    metas = f"- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: {duration_s} seconds\n"
    return (
        f"# Instruction\n{_INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n{metas}<|endoftext|>\n"
    )


LYRICS = "# Languages\nen\n\n# Lyric\n[Instrumental]<|endoftext|>"


class AceStepProvider:
    """A ``music`` :class:`~studio.media.MediaProvider` (see the module docstring)."""

    def __init__(self, *, device: str = "cuda", table: PriceTable | None = None) -> None:
        self.device = device
        self.table = table if table is not None else default_price_table()
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return PROVIDER

    def request(self, caption: str, *, duration_s: int, seed: int) -> MediaRequest:
        return MediaRequest(
            kind="music",
            provider=PROVIDER,
            model=MODEL,
            model_version=MODEL_VERSION,
            prompt=caption,
            seed=seed,
            params={"duration_s": duration_s},
        )

    def _check(self, r: MediaRequest) -> int:
        if r.kind != "music" or r.provider != PROVIDER or r.model != MODEL:
            raise UnsupportedMediaRequest(f"not an ACE-Step request: {r.provider}/{r.model}")
        if r.model_version != MODEL_VERSION:
            raise UnsupportedMediaRequest(f"request wants {r.model_version!r}, not {MODEL_VERSION}")
        duration = dict(r.params).get("duration_s")
        if set(r.params) != {"duration_s"} or not isinstance(duration, int):
            raise UnsupportedMediaRequest("params must be {duration_s: int}")
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            raise UnsupportedMediaRequest(
                f"duration_s must be in {MIN_DURATION_S}..{MAX_DURATION_S}"
            )
        if r.seed is None or not r.prompt.strip():
            raise UnsupportedMediaRequest("a music request needs a caption and a seed")
        return duration

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        duration = self._check(request)
        cost = media_cost(
            self.table, provider=PROVIDER, model=MODEL, unit="second", quantity=duration
        )
        assert request.seed is not None
        data, metadata = await asyncio.to_thread(
            self._generate, request.prompt, duration, request.seed
        )
        return GeneratedMedia(data=data, media_type="audio/wav", cost=cost, metadata=metadata)

    # ------------------------------------------------------------------ the model

    def _root(self) -> str:
        hub = importlib.import_module("huggingface_hub")
        try:
            return str(
                hub.snapshot_download(
                    REPO[0], revision=REPO[1], allow_patterns=PATTERNS, local_files_only=True
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "ACE-Step weights are not in the Hugging Face cache: run "
                "studio.media.acestep.download_acestep() once"
            ) from exc

    def _generate(self, caption: str, duration: int, seed: int) -> tuple[bytes, dict[str, Any]]:
        """One piece, the three components in turn: each is loaded, used and freed before
        the next loads (all three at once do not fit beside a 38 s decode on 8 GB)."""
        torch = importlib.import_module("torch")
        with self._lock:
            root = self._root()
            cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            with torch.inference_mode():
                text, lyric = self._encode(torch, root, caption, duration)
                _free(torch)
                latents = self._diffuse(torch, root, text, lyric, duration, seed)
                del text, lyric
                _free(torch)
                wav = self._decode(torch, root, latents).float().cpu()
                del latents
                _free(torch)
            seconds = time.monotonic() - started
            peak_mem = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        peak = float(wav.abs().max())
        if peak > 1.0:
            wav = wav / peak
        stereo = (wav[0].clamp(-1, 1).T.numpy() * 32767.0).astype("int16")
        data = pcm16_wav(stereo.reshape(-1).tolist(), rate=SAMPLE_RATE, channels=2)
        return data, {
            "seed": seed,
            "duration_s": duration,
            "repo": f"{REPO[0]}@{REPO[1]}",
            "generate_s": round(seconds, 3),
            "peak_vram_mib": round(peak_mem, 1) if peak_mem is not None else None,
            "torch": str(torch.__version__),
        }

    def _encode(self, torch: Any, root: str, caption: str, duration: int) -> tuple[Any, Any]:
        """(caption states and mask, lyric embeddings and mask) from the text encoder."""
        transformers = importlib.import_module("transformers")
        dev, bf16 = self.device, torch.bfloat16
        tok = transformers.AutoTokenizer.from_pretrained(f"{root}/Qwen3-Embedding-0.6B")
        encoder = transformers.AutoModel.from_pretrained(
            f"{root}/Qwen3-Embedding-0.6B", dtype=bf16
        ).to(dev)
        encoder.eval()
        text = tok(
            text_prompt(caption, duration), padding="longest", truncation=True, max_length=256,
            return_tensors="pt",
        )  # fmt: skip
        lyric = tok(
            LYRICS, padding="longest", truncation=True, max_length=2048, return_tensors="pt"
        )
        text_states = encoder(text.input_ids.to(dev)).last_hidden_state.to(bf16)
        lyric_states = encoder.embed_tokens(lyric.input_ids.to(dev)).to(bf16)
        del encoder
        return (
            (text_states, text.attention_mask.to(dev).bool()),
            (lyric_states, lyric.attention_mask.to(dev).bool()),
        )

    def _diffuse(
        self, torch: Any, root: str, text: Any, lyric: Any, duration: int, seed: int
    ) -> Any:
        """The DiT's latents (8 Euler steps), built on the device and loaded from the file
        (see the module docstring for why not ``from_pretrained``)."""
        transformers = importlib.import_module("transformers")
        dynamic = importlib.import_module("transformers.dynamic_module_utils")
        safetensors = importlib.import_module("safetensors.torch")
        dev, bf16 = self.device, torch.bfloat16
        dit_dir = f"{root}/acestep-v15-turbo"
        config = transformers.AutoConfig.from_pretrained(dit_dir, trust_remote_code=True)
        config._attn_implementation = "sdpa"
        cls = dynamic.get_class_from_dynamic_module(
            "modeling_acestep_v15_turbo.AceStepConditionGenerationModel", dit_dir
        )
        default = torch.get_default_dtype()
        torch.set_default_dtype(bf16)
        try:
            with torch.device(dev):
                dit = cls(config)
        finally:
            torch.set_default_dtype(default)
        state = safetensors.load_file(f"{dit_dir}/model.safetensors", device="cpu")
        missing, unexpected = dit.load_state_dict(state, strict=False)
        del state
        if missing or unexpected:
            raise RuntimeError(f"ACE-Step weights do not match: {missing[:3]} {unexpected[:3]}")
        dit = dit.to(bf16).eval()
        silence = torch.load(f"{dit_dir}/silence_latent.pt", map_location=dev).to(bf16)
        if silence.shape[1] == 64:  # stored (1, 64, T): make it (1, T, 64)
            silence = silence.transpose(1, 2)
        frames = duration * LATENT_HZ
        repeats = -(-frames // silence.shape[1])
        source = silence[0].repeat(repeats, 1)[:frames].unsqueeze(0)
        out = dit.generate_audio(
            text_hidden_states=text[0],
            text_attention_mask=text[1],
            lyric_hidden_states=lyric[0],
            lyric_attention_mask=lyric[1],
            refer_audio_acoustic_hidden_states_packed=silence[:, :750, :],
            refer_audio_order_mask=torch.tensor([0], device=dev, dtype=torch.long),
            src_latents=source,
            chunk_masks=torch.ones(1, frames, 64, device=dev, dtype=bf16),
            is_covers=torch.zeros(1, device=dev, dtype=torch.bool),
            silence_latent=silence,
            attention_mask=torch.ones(1, frames, device=dev, dtype=bf16),
            seed=seed,
            fix_nfe=8,
            shift=3.0,
            infer_method="ode",
        )
        latents = out["target_latents"]
        del dit, out
        return latents

    def _decode(self, torch: Any, root: str, latents: Any) -> Any:
        """48 kHz stereo audio from the latents (the Oobleck VAE)."""
        diffusers = importlib.import_module("diffusers")
        vae = diffusers.AutoencoderOobleck.from_pretrained(f"{root}/vae", dtype=torch.bfloat16)
        vae = vae.to(self.device).eval()
        wav = vae.decode(latents.transpose(1, 2).contiguous()).sample
        del vae
        return wav

    def unload(self) -> None:
        """Nothing stays loaded between requests (each request loads and frees its
        components in turn), so there is nothing to free."""
        return None


def _free(torch: Any) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
