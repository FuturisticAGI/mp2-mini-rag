"""MP2 · mp2_experiment.py — does section-diverse retrieval beat plain top-k?

    python mp2_experiment.py

The inspection run showed plain top-k returning several near-identical
chunks from one section of one story, so the answer gets built from a
single region of the narrative and misses facts held elsewhere. Raising k
did not fix it: the right sections appeared at k=5 and k=8 and the model
still ignored them, because the redundant top-ranked chunks dominated.

This tests one change: over-fetch, then allow at most N chunks per
section, so the k passed to the LLM spans different parts of the story.
Nothing in mp2_rag.py is modified — this imports it and re-ranks the
results, so the graded pipeline stays exactly as submitted.

Writes mp2_experiment.txt.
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
OUTPUT_FILE = ROOT / "mp2_experiment.txt"

MAX_PER_SECTION = 1   # chunks any one section may contribute
OVERFETCH = 6         # multiplier on k before filtering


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

    def retrieve_diverse(query: str, k: int = 3) -> list[dict]:
        """Top-k, but no section may contribute more than MAX_PER_SECTION."""
        pool = mp2_rag.retrieve(query, k=k * OVERFETCH)

        chosen: list[dict] = []
        seen: dict[tuple[str, str], int] = {}

        for chunk in pool:  # pool is already in descending score order
            key = (chunk["source"], chunk["section"])
            if seen.get(key, 0) >= MAX_PER_SECTION:
                continue
            seen[key] = seen.get(key, 0) + 1
            chosen.append(chunk)
            if len(chosen) == k:
                break

        return chosen

    def answer_with(chunks: list[dict], question: str) -> str:
        """Same prompt and model as mp2_rag.answer, different chunk selection."""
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

    def facts_in(text: str, facts: list[str]) -> list[str]:
        lowered = text.lower()
        return [f for f in facts if f.lower() in lowered]

    questions: list[dict] = []
    for name in ("predefined_questions.jsonl", "learner_questions.jsonl"):
        path = ROOT / "data" / name
        if path.exists():
            questions += [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    print("MP2 · retrieval experiment")
    print("=" * 78)
    print(f"Baseline:  plain top-k (k=3)")
    print(f"Variant:   over-fetch {3 * OVERFETCH}, then max {MAX_PER_SECTION} chunk per section, keep 3")
    print(f"Questions: {len(questions)}\n")

    baseline_total = 0
    variant_total = 0
    facts_total = 0
    baseline_sources = 0
    variant_sources = 0

    for question in questions:
        expected = question.get("expected_facts", [])
        facts_total += len(expected)

        base_chunks = mp2_rag.retrieve(question["question"], k=3)
        div_chunks = retrieve_diverse(question["question"], k=3)

        base_answer = answer_with(base_chunks, question["question"])
        div_answer = answer_with(div_chunks, question["question"])

        base_facts = facts_in(base_answer, expected)
        div_facts = facts_in(div_answer, expected)

        baseline_total += len(base_facts)
        variant_total += len(div_facts)

        if question["expected_source"] in {c["source"] for c in base_chunks}:
            baseline_sources += 1
        if question["expected_source"] in {c["source"] for c in div_chunks}:
            variant_sources += 1

        delta = len(div_facts) - len(base_facts)
        arrow = "improved" if delta > 0 else ("worse" if delta < 0 else "no change")

        print("=" * 78)
        print(f"{question['id']}   facts {len(base_facts)}/{len(expected)} → "
              f"{len(div_facts)}/{len(expected)}   ({arrow})")
        print("=" * 78)

        print("\n  BASELINE sections:")
        for c in base_chunks:
            print(f"    [{c['score']:.4f}] {c['source'][:2]} · {c['section']}")
        print(f"  found: {', '.join(base_facts) if base_facts else '(none)'}")

        print("\n  DIVERSE sections:")
        for c in div_chunks:
            print(f"    [{c['score']:.4f}] {c['source'][:2]} · {c['section']}")
        print(f"  found: {', '.join(div_facts) if div_facts else '(none)'}")

        if delta != 0:
            print(f"\n  DIVERSE answer:\n    {div_answer[:600]}")
        print()

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"  Source-match   baseline {baseline_sources}/{len(questions)}   "
          f"diverse {variant_sources}/{len(questions)}")
    print(f"  Facts recalled baseline {baseline_total}/{facts_total}   "
          f"diverse {variant_total}/{facts_total}")
    print()
    if variant_total > baseline_total:
        print("  Section diversity recovered more expected facts at the same k.")
    elif variant_total < baseline_total:
        print("  Section diversity recovered fewer facts — the redundant")
        print("  neighbouring chunks were carrying useful context after all.")
    else:
        print("  No measurable difference on this corpus.")
    print("\n  Note: facts_matched is a substring diagnostic, not a grade. Read")
    print("  the answers above before concluding anything from the counts.")

    try:
        mp2_rag.qdrant.close()
    except Exception:
        pass

OUTPUT_FILE.write_text(captured.getvalue(), encoding="utf-8")
print(f"\n→ Written to {OUTPUT_FILE.name}. Send that file.")
