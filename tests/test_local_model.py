"""On-device AI: prompt shape and answer checks (copied from Just Talk's tests)."""

from just_notes.ai.local_model import LocalModel, build_prompt, check_output


def test_prompt_disables_thinking_and_keeps_a_stable_prefix():
    a = build_prompt("translate", "म भोलि आउँछु", "ABOUT THE SPEAKER: software")
    b = build_prompt("translate", "अर्को कुरा", "ABOUT THE SPEAKER: software")
    assert a.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prefix = a.split("<|im_start|>user")[0]
    assert b.startswith(prefix)  # same system turn, so llama.cpp reuses its cache


def test_good_answers_pass():
    assert check_output("translate", "म भोलि अफिस जान्छु अनि रिपोर्ट पठाउँछु।", "I will go to the office tomorrow and send the report.") is None
    assert check_output("cleanup", "um so send the file to the team", "So, send the file to the team.") is None


def test_bad_answers_are_rejected():
    src = "सबै सबै सबै सबैलाई सबैलाई सबै"
    assert check_output("translate", src, "All all all all all all all all all all all all all all") is not None
    assert check_output("translate", "नमस्ते तपाईंलाई कस्तो छ", "नमस्ते how are you") == "left Devanagari untranslated"
    assert check_output("cleanup", "send it now please", "Output only the cleaned text: Send it now, please.") == "repeated its instructions"
    assert check_output("cleanup", "send the report to the team before friday", "Done.") is not None
    assert check_output("cleanup", "anything", "") == "empty"


def test_words_the_speaker_said_are_not_mistaken_for_prompt_leaks():
    assert check_output("cleanup", "can you translate this file for me", "Can you translate this file for me?") is None


def test_local_model_is_unavailable_without_the_download(tmp_path):
    assert not LocalModel(tmp_path).is_available()
    text, ok, msg = LocalModel(tmp_path).run("cleanup", "hello there")
    assert not ok and text == "hello there"


def test_instructions_the_speaker_read_out_are_not_a_leak():
    from just_notes.ai.local_model import check_output

    src = "ट्रान्सलेट दिस नेपाली डिक्टेसन किप एभ्रि डिटेल्स आउटपुट ओन्ली द ट्रान्सलेसन तिमीले कोड पुस गर्यौ"
    out = "Translate this Nepali dictation, keep every details, output only the translation. Did you push the code?"
    assert check_output("translate", src, out) is None
    # but instructions the speaker never said still count as a leak
    assert check_output("translate", "म भोलि अफिस जान्छु अनि रिपोर्ट पठाउँछु", "Output only: I will go to the office tomorrow.") is not None


def test_asks_for_list_in_both_languages():
    from just_notes.ai.local_model import asks_for_list

    assert asks_for_list("make a list of the bugs")
    assert asks_for_list("first fix login and second fix logout")
    assert asks_for_list("मलाई एउटा लिस्ट चाहियो")
    assert asks_for_list("पहिलो काम र दोस्रो काम")
    assert not asks_for_list("send the file to the team")
    assert not asks_for_list("first fix login")
    assert not asks_for_list("म भोलि आउँछु")


def test_unasked_lists_are_rejected_for_translate_and_cleanup_only():
    bulleted = "- fix login\n- fix logout"
    for task in ("translate", "cleanup"):
        assert check_output(task, "fix login and fix logout", bulleted) == "made a list nobody asked for"
        assert check_output(task, "make a list: fix login, fix logout", bulleted) is None
    assert check_output("cleanup", "fix login and fix logout", "1. fix login\n2. fix logout") == "made a list nobody asked for"
    assert check_output("edit", "fix login and fix logout", bulleted) is None


def test_a_leading_yes_or_no_is_never_dropped():
    from just_notes.ai.local_model import keep_leading_answer

    assert keep_leading_answer("cleanup", "Yes I think I do", "I think I do.") == "Yes, I think I do."
    assert keep_leading_answer("cleanup", "no we should wait", "We should wait.") == "No, we should wait."
    assert keep_leading_answer("cleanup", "Yes I think I do", "Yes, I think I do.") == "Yes, I think I do."
    assert keep_leading_answer("cleanup", "the yes vote", "The yes vote.") == "The yes vote."
    assert keep_leading_answer("translate", "हो", "Yes.") == "Yes."


def test_the_published_model_is_preferred_and_older_ones_keep_working(tmp_path):
    from just_notes.ai import local_model as lm

    folder = tmp_path / "local-ai"
    folder.mkdir()
    assert lm.model_path(tmp_path).name == lm.MODEL_FILE and not lm.is_current(tmp_path)  # nothing downloaded yet
    (folder / "Qwen3-1.7B-Q8_0.gguf").write_bytes(b"x")
    assert lm.model_path(tmp_path).name == "Qwen3-1.7B-Q8_0.gguf" and not lm.is_tuned(tmp_path)
    (folder / "justtalk-qwen3-1.7b-v2-Q4_K_M.gguf").write_bytes(b"x")
    assert lm.model_path(tmp_path).name == "justtalk-qwen3-1.7b-v2-Q4_K_M.gguf" and not lm.is_current(tmp_path)
    (folder / lm.MODEL_FILE).write_bytes(b"x")
    assert lm.is_current(tmp_path) and lm.is_tuned(tmp_path)
    assert lm.MODEL_URL == f"https://huggingface.co/{lm.MODEL_REPO}/resolve/main/{lm.MODEL_FILE}"


def test_macs_get_the_model_once_on_their_own_and_turning_it_off_sticks(tmp_path, monkeypatch):
    from just_notes.ai import local_model as lm

    monkeypatch.setattr(lm, "runtime_available", lambda: True)
    plan = lambda on=False, done=False, offline=False: lm.auto_download_plan(tmp_path, on, done, offline)  # noqa: E731
    assert plan() == "download"                     # just updated from 2.3.1, or just set up
    assert plan(offline=True) == ""                 # Pure Offline Mode: no network
    assert plan(done=True) == ""                    # turned off after the first time: stays off
    assert plan(on=True, done=True) == "download"   # a newer model while it's on
    (tmp_path / "local-ai").mkdir()
    (tmp_path / "local-ai" / lm.MODEL_FILE).write_bytes(b"x")
    assert plan() == "switch_on"                    # already here (copied in, or downloaded by hand)
    assert plan(on=True, done=True) == ""
    monkeypatch.setattr(lm, "runtime_available", lambda: False)
    assert plan() == ""                             # Windows: no on-device runtime yet
