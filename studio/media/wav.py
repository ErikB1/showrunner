"""WAV bytes without an audio library: write 16-bit PCM, read a file's length.

Speech and music providers return ``audio/wav`` (16-bit PCM); the audio stage reads each
narration line's duration from its header (:func:`wav_info`) to time the shots.
"""

from __future__ import annotations

import io
import sys
import wave
from array import array
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["WavInfo", "pcm16_wav", "wav_info"]


@dataclass(frozen=True)
class WavInfo:
    rate: int
    channels: int
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.rate


def pcm16_wav(samples: Iterable[int], *, rate: int, channels: int = 1) -> bytes:
    """A WAV file of 16-bit signed samples (interleaved when ``channels`` > 1; each value
    is clipped to the 16-bit range)."""
    data = array("h", (max(-32768, min(32767, int(s))) for s in samples))
    if len(data) % channels:
        raise ValueError("the sample count is not a multiple of the channel count")
    if sys.byteorder == "big":
        data.byteswap()  # WAV is little-endian
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return buf.getvalue()


def wav_info(data: bytes) -> WavInfo:
    """Rate, channels and frame count of a PCM WAV file (``ValueError`` if it is not one)."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            return WavInfo(rate=w.getframerate(), channels=w.getnchannels(), frames=w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a PCM WAV file: {exc}") from exc
