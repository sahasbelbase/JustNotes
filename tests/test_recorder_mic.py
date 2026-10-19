"""The microphone recorder keeps what was heard, minus paused stretches."""

import numpy as np

from just_notes.recorder import MicRecorder


def test_paused_audio_is_left_out_and_the_level_follows_the_sound():
    mic = MicRecorder()
    loud = np.full((1600, 1), 0.1, np.float32)
    mic._callback(loud, 1600, None, None)
    mic.paused = True
    mic._callback(loud * 5, 1600, None, None)
    mic.paused = False
    mic._callback(loud, 1600, None, None)
    assert len(mic.audio()) == 3200 and mic.seconds() == 0.2
    assert -21 < mic.level_db < -19  # 0.1 is -20 dBFS
