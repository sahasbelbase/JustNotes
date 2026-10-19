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
