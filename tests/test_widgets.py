"""Small display rules on the notes screens."""

from just_notes.app.widgets import deadline, speaker_name, with_names


def test_deadlines_read_naturally():
    assert deadline("Friday") == "By Friday"
    assert deadline("immediately") == "Immediately" and deadline("next meeting") == "Next meeting"
    assert deadline("") == "No date given" and deadline(None) == "No date given"


def test_speaker_labels_become_names_once_given():
    names = {"S1": "You", "S3": "Sita"}
    assert speaker_name("S2", names) == "Speaker 2" and speaker_name("S3", names) == "Sita"
    assert with_names("S3 will not sign off before Friday. S2 agreed.", names) == "Sita will not sign off before Friday. Speaker 2 agreed."


def test_segmented_tracks_current_selection():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])

    from just_notes.app.widgets import Segmented
    options = [("room", "Room only"), ("room_and_call", "Room and call")]
    seg = Segmented(options, "room")
    assert seg.current == "room"

    seg.set_current("room_and_call")
    assert seg.current == "room_and_call"

    emitted = []
    seg.changed.connect(lambda k: emitted.append(k))
    seg.buttons["room"].click()
    assert seg.current == "room"
    assert emitted == ["room"]
