"""MP2 · mp2_experiment3.py — how much of the cap effect is noise?

    python mp2_experiment3.py

Experiment 2 produced totals of 9 / 12 / 10 / 11 across caps 1 / 2 / 3 /
none. But q2 scored 1/6 at cap=3 and 2/6 at cap=none while retrieving the
identical three chunks — same context, same model, temperature 0.0,
different answer. If one question can move a point with no change to its
input, a two-point gap across five questions may be noise.

This runs each configuration REPEATS times and reports the range, so the
comparison rests on measured variance rather than a single sample. It
also checks determinism directly: identical retrieved context, repeated
calls, are the answers byte-identical?

mp2_rag.py is not modified. Writes mp2_experiment3.txt.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path

def _project_root() -> Path:
    """Walk up from this file until the directory holding mp2_rag.py is found.

    Lets this script live in tools/ or experiments/ while still resolving
    corpus/, data/ and mp2_rag.py at the project root.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "mp2_rag.py").exists():
            return candidate
    return here


ROOT = _project_root()
OUTPUT_FILE = ROOT / "mp2_experiment3.txt"

REPEATS = 3
CAPS = [None, 2]      # the submitted pipeline vs the best candidate
OVERFETCH = 6
K = 3


def _reexec_in_venv() -> None:
    import os

    venv_python = (
        ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        / ("python.exe" if os.name == "nt" else "python")
    )
    if not venv_python.exists():
        return
    if Path(sys.executable).resolve() == venv_python.resolve():
        return
    if os.environ.get("MP2_REEXEC"):
        return
    os.environ["MP2_REEXEC"] = "1"
    os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve())])


_reexec_in_venv()


class Tee(io.TextIOBase):
    def __init__(self, buffer: io.StringIO) -> None:
        self.buffer = buffer
        self.console = sys.__stdout__

    def write(self, text: str) -> int:
        self.console.write(text)
        self.console.flush()
        self.buffer.write(text)
        return len(text)

    def flush(self) -> None:
        self.console.flush()


captured = io.StringIO()

with contextlib.redirect_stdout(Tee(captured)), contextlib.redirect_stderr(Tee(captured)):
    sys.path.insert(0, str(ROOT))
    import mp2_rag

    def retrieve_capped(query: str, cap: int | None) -> list[dict]:
        if cap is None:
            return mp2_rag.retrieve(query, k=K)
        pool = mp2_rag.retrieve(query, k=K * OVERFETCH)
        chosen: list[dict] = []
        seen: dict[tuple[str, str], int] = {}
        for chunk in pool:
            key = (chunk["source"], chunk["section"])
            if seen.get(key, 0) >= cap:
                continue
            seen[key] = seen.get(key, 0) + 1
            chosen.append(chunk)
            if len(chosen) == K:
                break
        return chosen

    def build_context(chunks: list[dict]) -> str:
        return "\n\n".join(
            f"[Source: {c['title']} — {c['section']}]\n{c['text']}" for c in chunks
        )

    def ask(context: str, question: str) -> str:
        response = mp2_rag.openai.chat.completions.create(
            model=mp2_rag.CHAT_MODEL,
            temperature=0.0,
            messages=[
                {"role": "system", "content": mp2_rag.SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n\n{context}"},
            ],
        )
        return response.choices[0].message.content.strip()

    questions: list[dict] = []
    for name in ("predefined_questions.jsonl", "learner_questions.jsonl"):
        path = ROOT / "data" / name
        if path.exists():
            questions += [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    print("MP2 · experiment 3 · variance under repetition")
    print("=" * 78)
    print(f"{REPEATS} repeats per configuration · k={K} · temperature 0.0")
    print("cap=none is the pipeline exactly as submitted\n")

    def label(cap: int | None) -> str:
        return "none" if cap is None else str(cap)

    results: dict[str, dict[str, list[int]]] = {}
    determinism: list[tuple[str, str, int, int]] = []

    for question in questions:
        expected = question.get("expected_facts", [])
        results[question["id"]] = {}

        print("=" * 78)
        print(f"{question['id']}  (/{len(expected)} facts)")
        print("=" * 78)

        for cap in CAPS:
            chunks = retrieve_capped(question["question"], cap)
            context = build_context(chunks)
            context_hash = hashlib.md5(context.encode()).hexdigest()[:8]

            counts: list[int] = []
            texts: list[str] = []

            for _ in range(REPEATS):
                text = ask(context, question["question"])
                texts.append(text)
                counts.append(sum(1 for f in expected if f.lower() in text.lower()))

            results[question["id"]][label(cap)] = counts

            distinct = len(set(texts))
            determinism.append((question["id"], label(cap), distinct, REPEATS))

            spread = f"{min(counts)}–{max(counts)}" if min(counts) != max(counts) else str(counts[0])
            print(f"\n  cap={label(cap):4}  facts {spread}  (runs: {counts})")
            print(f"    context {context_hash} · sections: "
                  f"{' | '.join(c['section'][:26] for c in chunks)}")
            print(f"    distinct answers across {REPEATS} identical calls: {distinct}")

        print()

    # ─── Determinism verdict ────────────────────────────────────────────

    print("=" * 78)
    print("DETERMINISM AT temperature=0.0")
    print("=" * 78)
    varying = [d for d in determinism if d[2] > 1]
    print(f"\n  {len(varying)} of {len(determinism)} configurations produced more than one")
    print(f"  distinct answer from an identical, unchanged context.\n")
    for qid, cap, distinct, total in determinism:
        flag = "VARIES" if distinct > 1 else "stable"
        print(f"    {flag:7} {qid:42} cap={cap:4} {distinct}/{total} distinct")

    # ─── Is cap=2 better than baseline beyond the noise? ────────────────

    print("\n" + "=" * 78)
    print("cap=2 VERSUS SUBMITTED BASELINE")
    print("=" * 78)
    print("\n  " + "question".ljust(46) + "baseline".rjust(14) + "cap=2".rjust(14))
    print("  " + "-" * 72)

    base_means: list[float] = []
    cap2_means: list[float] = []

    for question in questions:
        base = results[question["id"]]["none"]
        cap2 = results[question["id"]]["2"]
        base_means.append(statistics.mean(base))
        cap2_means.append(statistics.mean(cap2))

        def cell(values: list[int]) -> str:
            if min(values) == max(values):
                return f"{values[0]}"
            return f"{statistics.mean(values):.1f} ({min(values)}–{max(values)})"

        print("  " + question["id"].ljust(46) + cell(base).rjust(14) + cell(cap2).rjust(14))

    print("  " + "-" * 72)
    print("  " + "MEAN TOTAL".ljust(46)
          + f"{sum(base_means):.1f}".rjust(14)
          + f"{sum(cap2_means):.1f}".rjust(14))

    difference = sum(cap2_means) - sum(base_means)
    largest_swing = max(
        (max(v) - min(v))
        for q in results.values()
        for v in q.values()
    )

    print(f"\n  Difference: {difference:+.1f} facts")
    print(f"  Largest within-configuration swing from repetition alone: {largest_swing}")
    if abs(difference) <= largest_swing:
        print("\n  The gap is no larger than the run-to-run noise. This evidence")
        print("  does not establish that cap=2 beats the submitted pipeline.")
    else:
        print("\n  The gap exceeds the observed noise, so it is likely real —")
        print(f"  though {REPEATS} repeats on 5 questions is still a small sample.")

    try:
        mp2_rag.qdrant.close()
    except Exception:
        pass

OUTPUT_FILE.write_text(captured.getvalue(), encoding="utf-8")
print(f"\n→ Written to {OUTPUT_FILE.name}. Send that file.")
