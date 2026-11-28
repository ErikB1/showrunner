"""Media generation behind one interface, run as idempotent jobs.

* :mod:`studio.media.types`: :class:`MediaRequest` (canonical, hashed: the job key),
  :class:`GeneratedMedia` (bytes, media type, dollars, metadata) and the
  :class:`MediaProvider` protocol shared by image, video, TTS and music providers.
* :mod:`studio.media.jobs`: :class:`JobRunner` and the job table (:class:`JobStore`:
  Postgres via :func:`open_job_store`, or :class:`MemoryJobStore`): cache hits at $0,
  one provider call per key across tasks and processes, reclaim after a crash, retry
  after a failure, charges in the run ledger, budget check before spending.
* :mod:`studio.media.fake`: deterministic fakes for tests: :class:`FakeImageProvider`
  (PNGs) and speech, music and video fakes.
* Local providers: :mod:`studio.media.flux2` (images, FLUX.2 klein), :mod:`studio.media.kokoro`
  (narration, Kokoro-82M on the CPU), :mod:`studio.media.acestep` (music, ACE-Step 1.5),
  :mod:`studio.media.ffmpeg` (Ken-Burns clips) and :mod:`studio.media.assembly` (the
  finished short); :mod:`studio.media.wav` writes and reads WAV files.

Outputs are stored in a :class:`kit.artifacts.ArtifactStore` with a manifest per
artifact (provenance: model, version, seed, prompt, cost; annotations: scores).
"""

from studio.media.fake import FakeImageProvider, encode_png, fake_price_table
from studio.media.jobs import (
    JobRecord,
    JobResult,
    JobRunner,
    JobStateError,
    JobStatus,
    JobStore,
    MediaBudgetExceeded,
    MemoryJobStore,
    PostgresJobStore,
    open_job_store,
)
from studio.media.types import (
    REQUEST_FORMAT_VERSION,
    GeneratedMedia,
    MediaKind,
    MediaProvider,
    MediaRequest,
    UnsupportedMediaRequest,
)

__all__ = [
    "REQUEST_FORMAT_VERSION",
    "FakeImageProvider",
    "GeneratedMedia",
    "JobRecord",
    "JobResult",
    "JobRunner",
    "JobStateError",
    "JobStatus",
    "JobStore",
    "MediaBudgetExceeded",
    "MediaKind",
    "MediaProvider",
    "MediaRequest",
    "MemoryJobStore",
    "PostgresJobStore",
    "UnsupportedMediaRequest",
    "encode_png",
    "fake_price_table",
    "open_job_store",
]
