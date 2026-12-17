"""Audio source abstraction for Just Notes.

Any source producing 16 kHz mono float32 AudioChunks (microphone, system/call audio,
or a future per-participant Teams bot stream) plugs into LiveTranscriber through this interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class AudioChunk:
    """One chunk of 16 kHz mono float32 audio, optionally pre-labeled with a speaker name."""

    samples: np.ndarray
    start: float = 0.0  # seconds from the start of the meeting
    speaker: Optional[str] = None


@runtime_checkable
class AudioSource(Protocol):
    """Interface implemented by microphone, system audio, and external bot audio sources."""

    paused: bool
    level_db: float

    def start(self) -> None: ...

    def stop(self) -> np.ndarray: ...

    def audio(self) -> np.ndarray: ...

    def seconds(self) -> float: ...

    def chunks(self) -> List[AudioChunk]: ...
