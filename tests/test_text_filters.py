"""Text filters every AI result goes through (copied from Just Talk's tests)."""

from just_notes.text.filters import is_web_address, light_local_cleanup, without_ai_dashes, without_fillers


def test_ai_dashes_become_plain_punctuation():
    assert without_ai_dashes("The plan—if it works—saves time.") == "The plan, if it works, saves time."
    assert without_ai_dashes("It is fast — and cheap.") == "It is fast, and cheap."
    assert without_ai_dashes("— first\n— second") == "- first\n- second"
    assert without_ai_dashes("Pages 10–20 and 10 – 20.") == "Pages 10–20 and 10 – 20."
    assert without_ai_dashes("A plain - hyphen stays.") == "A plain - hyphen stays."


def test_hesitation_sounds_are_removed():
    assert without_fillers("Umm so I was thinking ahhh we ship friday") == "So I was thinking we ship friday"
    assert without_fillers("I was, um, thinking hmm about it.") == "I was, thinking about it."
    assert without_fillers("Oh, that's great") == "Oh, that's great"
    assert without_fillers("5 mm screws") == "5 mm screws"
    assert without_fillers("go to the ER now") == "go to the ER now"
    assert without_fillers("buy AAA batteries, I'm OOO, use MM/DD") == "buy AAA batteries, I'm OOO, use MM/DD"
    assert without_fillers("Aaah I forgot") == "I forgot"
    assert without_fillers("it was er fine") == "it was fine"
    assert without_fillers("उम्म म भोलि अहह आउँछु") == "म भोलि आउँछु"
    assert without_fillers("उम् बाबा अस्पताल जानुभएको छ") == "बाबा अस्पताल जानुभएको छ"  # how Kriti wrote it
    assert without_fillers("- eggs umm\n- milk") == "- eggs\n- milk"


def test_text_filters_leave_real_words_and_code_alone():
    assert without_fillers("    x = 1\n    y  = 2") == "    x = 1\n    y  = 2"  # code indentation
    assert without_fillers("  - sub\n- eggs umm\n- milk") == "  - sub\n- eggs\n- milk"
    assert without_fillers("she said uh-huh") == "she said uh-huh"
    assert without_fillers("UM students meet") == "UM students meet"
    assert without_ai_dashes("Open Mon–Fri, A–Z") == "Open Mon–Fri, A–Z"
    assert without_ai_dashes("Note: — check this") == "Note: check this"
    for word in ("Node.js", "U.S.", "i.e.", "3.5", "v2.3", "Mr.Smith"):
        assert not is_web_address(word), word


def test_local_cleanup_ends_english_with_a_period_and_nepali_with_a_danda():
    assert light_local_cleanup("um send the file to the team") == "Send the file to the team."
    assert light_local_cleanup("म भोलि आउँछु") == "म भोलि आउँछु।"
    assert light_local_cleanup("youtube.com") == "youtube.com"
