"""Lazy readers for public sEMG datasets.

Every source turns its files into ``Recording``s and can cut a random window
from one as a ``Sample``: raw sEMG per hand plus task targets at the sample rate.
"""

from glove.pretrain.datasets.base import Recording, Sample, Source, split_for_user
from glove.pretrain.datasets.emg2pose import Emg2Pose
from glove.pretrain.datasets.emg2qwerty import Emg2Qwerty
from glove.pretrain.datasets.neuromotor import NeuromotorGestures
from glove.pretrain.datasets.ninapro import NinaproDB2

SOURCES: dict[str, type[Source]] = {
    "emg2pose": Emg2Pose,
    "emg2qwerty": Emg2Qwerty,
    "neuromotor_gestures": NeuromotorGestures,
    "ninapro_db2": NinaproDB2,
}

__all__ = [
    "SOURCES",
    "Emg2Pose",
    "Emg2Qwerty",
    "NeuromotorGestures",
    "NinaproDB2",
    "Recording",
    "Sample",
    "Source",
    "split_for_user",
]
