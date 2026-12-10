"""Interictal spike detectors behind one interface (docs/decisions/0009-spike-detector.md).

``detect(x, sfreq, ch_names, line_freq) -> DataFrame[channel, time_s]``, with ``x`` shaped
(channels, samples). Re-referencing and bad-channel removal are the caller's job, so that every
method in the comparison sees the same signal (ADR 0008).
"""

from .aied import AiedDetector
from .janca import detect as detect_janca
from .rate import spike_rate

__all__ = ["AiedDetector", "detect_janca", "spike_rate"]
