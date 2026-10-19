"""Progress files that the lab dashboard reads."""

import json

from lab import jobs


def test_a_training_job_records_curves_numbers_and_samples(tmp_path, monkeypatch):
    monkeypatch.setenv("JUSTNOTES_LAB", str(tmp_path))
    job = jobs.Job("tts-finetune", "Fine-tuning", total=1000, unit="steps")
    for step, loss in [(10, 3.2), (20, 2.9)]:
        job.point("loss/train", step, loss)
    job.point("loss/held-out", 20, 3.0)
    job.update(done=20, stats={"CER": 0.12})
    job.sample(20, "test-ne-03", tmp_path / "s.wav", "नमस्ते")
    saved = json.loads((tmp_path / "jobs" / "tts-finetune.json").read_text(encoding="utf-8"))
    assert saved["series"] == {"loss/train": [[10, 3.2], [20, 2.9]], "loss/held-out": [[20, 3.0]]}
    assert saved["stats"] == {"CER": 0.12} and saved["samples"][0]["text"] == "नमस्ते"
    job.finish()
    assert [j["state"] for j in jobs.all_jobs()] == ["done"]
