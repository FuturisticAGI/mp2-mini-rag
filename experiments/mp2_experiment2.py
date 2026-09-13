"""MP2 · mp2_experiment2.py — sweep the per-section cap.

    python mp2_experiment2.py

Experiment 1 capped each section at one chunk. That helped the questions
whose answers span sections (q2, q5) and broke the ones whose answers sit
inside a single section (q3 lost the arrest and named the wrong man; q4
lost two of three conditions). The aggregate moved 10 → 9, which hid both
effects.

This sweeps the cap across 1, 2, 3 and unlimited (unlimited == the
baseline pipeline as submitted), and reports per question rather than in
aggregate, because the aggregate is exactly what obscured the result last
time.

mp2_rag.py is not modified. Writes mp2_experiment2.txt.
"""
from __future__ import annotations

import contextlib
import io
import json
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
OUTPUT_FILE = ROOT / "mp2_experiment2.txt"

CAPS = [1, 2, 3, None]   # None == no cap == the submitted pipeline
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

    def answer_with(chunks: list[dict], question: str) -> str:
        context = "\n\n".join(
            f"[Source: {c['title']} — {c['section']}]\n{c['text']}" for c in chunks
        )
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

    print("MP2 · experiment 2 · per-section cap sweep")
    print("=" * 78)
    print(f"k={K}, over-fetch {K * OVERFETCH} before capping")
    print("cap=none is the pipeline exactly as submitted\n")

    def label(cap: int | None) -> str:
        return "none" if cap is None else str(cap)

    scores: dict[str, dict[str, int]] = {}
    answers: dict[str, dict[str, str]] = {}

    for question in questions:
        expected = question.get("expected_facts", [])
        scores[question["id"]] = {}
        answers[question["id"]] = {}

        print("=" * 78)
        print(question["id"])
        print("=" * 78)

        for cap in CAPS:
            chunks = retrieve_capped(question["question"], cap)
            text = answer_with(chunks, question["question"])
            found = [f for f in expected if f.lower() in text.lower()]

            scores[question["id"]][label(cap)] = len(found)
            answers[question["id"]][label(cap)] = text

            sections = " | ".join(c["section"][:28] for c in chunks)
            print(f"\n  cap={label(cap):4}  facts {len(found)}/{len(expected)}")
            print(f"    sections: {sections}")
            print(f"    found:    {', '.join(found) if found else '(none)'}")

        print()

    # ─── Per-question table, not an aggregate ───────────────────────────

    print("=" * 78)
    print("TABLE · facts recovered per question, per cap")
    print("=" * 78)
    header = "  " + "question".ljust(48) + "".join(f"cap={label(c)}".rjust(10) for c in CAPS)
    print(header)
    print("  " + "-" * (len(header) - 2))

    for question in questions:
        expected_n = len(question.get("expected_facts", []))
        row = "  " + f"{question['id']} (/{expected_n})".ljust(48)[:48]
        for cap in CAPS:
            row += str(scores[question["id"]][label(cap)]).rjust(10)
        print(row)

    print("  " + "-" * (len(header) - 2))
    totals = "  " + "TOTAL".ljust(48)
    for cap in CAPS:
        totals += str(sum(scores[q["id"]][label(cap)] for q in questions)).rjust(10)
    print(totals)

    print("\n  Read the per-question rows, not the total. In experiment 1 the")
    print("  total moved by one point while two questions improved and two")
    print("  regressed — including one that became factually wrong.")

    # ─── Full answers at the most promising cap ─────────────────────────

    print("\n" + "=" * 78)
    print("FULL ANSWERS AT cap=2 (for reading, not counting)")
    print("=" * 78)
    for question in questions:
        print(f"\n{question['id']}")
        print("-" * 78)
        for line in answers[question["id"]]["2"].splitlines():
            print(f"  {line}")

    try:
        mp2_rag.qdrant.close()
    except Exception:
        pass

OUTPUT_FILE.write_text(captured.getvalue(), encoding="utf-8")
print(f"\n→ Written to {OUTPUT_FILE.name}. Send that file.")
