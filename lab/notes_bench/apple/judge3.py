# Judge only the chunked runs of Apple-FM, Gemma4-E4B and Qwen3.5-9B with the normal judge (resumable):
#     cd JustNotes && PYTHONPATH=. .venv/bin/python lab/notes_bench/apple/judge3.py
import lab.notes_bench.score as score

real = score.out_dir


class Only:
    def glob(self, pattern):
        for m in ("Apple-FM", "Gemma4-E4B", "Qwen3.5-9B"):
            yield from (real() / m).glob(pattern.split("/", 1)[1])


score.out_dir = lambda: Only()
score.run_judge("Qwen3.5-9B", "chunked")
