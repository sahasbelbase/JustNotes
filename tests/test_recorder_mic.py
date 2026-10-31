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


def test_recorder_mixes_mic_and_call_audio():
    mic = MicRecorder(source="room_and_call")

    class MockCall:
        def __init__(self):
            self.paused = False
            self.level_db = -25.0

        def audio(self):
            return np.full(1600, 0.2, dtype=np.float32)

        def seconds(self):
            return 0.1

        def stop(self):
            return self.audio()

    mic._call = MockCall()
    mic_block = np.full((1600, 1), 0.1, dtype=np.float32)
    mic._callback(mic_block, 1600, None, None)

    combined = mic.audio()
    assert len(combined) == 1600
    assert np.allclose(combined, 0.3, atol=1e-5)
    assert mic.seconds() == 0.1

    # Pause propagates to call recorder
    mic.paused = True
    assert mic._call.paused is True

