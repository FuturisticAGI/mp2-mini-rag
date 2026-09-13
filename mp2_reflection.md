# MP2 Reflection

**Corpus:** the supplied Sherlock Holmes set (5 stories, ~30 KB).
**Stack:** `text-embedding-3-small` → Qdrant → `gpt-4o-mini`, k=3, temperature 0.0.
**Result:** 80 chunks, source-match **5/5** on the two predefined and three learner questions.

---

## What worked

Chunking on paragraph and section boundaries rather than fixed character windows, with the section name carried as chunk metadata.

Every file in this corpus has the same shape: a title line, then blank-line-separated blocks, where section headers are short standalone lines with no terminal punctuation ("The Vigil", "Escape", "The Carbuncle"). I detect those headers, attach the current section label to each chunk, and pack whole sentences up to 500 characters without ever crossing a section boundary. Overlap carries trailing *sentences* rather than a raw 80-character tail, so no chunk starts mid-word.

This produced 80 chunks across the five stories, all 31 section headers correctly identified, none orphaned as their own chunk, and no chunk under 84 or over 499 characters. The payoff is that `[Source: <title> — <section>]` is always accurate rather than approximate, which is what made citations like *"The Adventure of the Blue Carbuncle — The Theft at the Cosmopolitan"* possible.

One related decision: chunks are embedded with their story title and section prepended, while the raw text is what gets stored and displayed. Section names repeat across stories — "Holmes Investigates" is a header in both `01_red_headed_league.txt` and `02_speckled_band.txt` — so the bare paragraph text alone is weaker at distinguishing them. All 5 questions matched the correct source story.

## What didn't work

**Top-k retrieval returned three near-duplicate chunks from a single section, so the answer was assembled from one region of the story and missed facts held elsewhere.**

The clearest case is q5, which deliberately asks a two-part question about *A Scandal in Bohemia*: what made Irene Adler reveal the photograph's hiding place, and what had she already done that defeated Holmes. The first half lives in "The Smoke and Fire Plan" and "The Execution"; the second lives in "Irene Adler Wins".

At k=3, all three retrieved chunks came from "Irene Adler Wins" (scores 0.7162 / 0.6850 / 0.6780). The answer covered the second half well and simply asserted that she revealed the hiding place *"because she recognized Sherlock Holmes in his disguises"* — which is a non-sequitur. The staged brawl and the smoke rocket never entered the context.

I assumed this was a depth problem and swept k. It isn't:

| k | sections retrieved | expected facts found |
|---|---|---|
| 3 | Irene Adler Wins ×3 | 0/5 |
| 5 | Irene Adler Wins ×4, The Execution | 0/5 |
| 8 | Irene Adler Wins ×5, The Execution, The Smoke and Fire Plan, Holmes Disguises Himself | 0/5 |

The correct chunks *did* surface at k=5 and k=8 — and the answer still didn't use them. Five redundant copies of the dominant passage outweighed the one chunk that held the missing half. More context did not produce a better answer.

The same pattern degraded q2 silently: all three chunks came from "The Death of Julia Stoner", so the answer described Julia's death without the swamp adder, ventilator or bell-rope, all of which sit in "The Explanation". It passed source-match, which is exactly why it was easy to miss.

## What I'd change

With another five hours I would build the evaluation harness *before* touching retrieval, because single-run fact counts nearly led me to two wrong conclusions in a row.

I tested the obvious fix — over-fetch, then cap how many chunks any one section may contribute. Three experiments, each correcting the last:

**Experiment 1** (cap=1) moved the aggregate from 10/26 facts to 9/26, which reads as a failure. The per-question view says otherwise: q2 improved 1→3 and q5 0→1, while q3 and q4 regressed. The aggregate hid two wins and two losses pointing in opposite directions.

**The q3 regression was worse than its fact count.** Capping "The Theft at the Cosmopolitan" to one chunk removed the sentence recording Horner's arrest, and the model filled the gap: *"James Ryder was arrested for the theft."* That is false — Ryder was the thief who went free, Horner was the man wrongly arrested. A 3→1 fact drop understates a correct answer becoming a confidently wrong one.

**Experiment 2** swept the cap across 1, 2, 3 and none. cap=2 scored highest (12 facts vs 11 for the submitted baseline) and, importantly, restored q3's correct answer — enough headroom to keep adjacent chunks from one section together while still admitting a second section.

**Experiment 3** tested whether that gap was real by repeating each configuration three times. cap=2 averaged 12.0 against the baseline's 10.7, a difference of +1.3 against a largest observed run-to-run swing of 1. Technically outside the noise — but the entire gain comes from q2 alone; the other four questions are unchanged, and for q3 the two configurations retrieve an identical context. A real effect on one question in five is not a general improvement, and I would not ship it on this evidence.

So the change I would actually make is methodological: replace substring fact-matching with a proper eval before tuning anything. The current diagnostic undercounts good answers — at cap=2 q5 produced *"she had already defeated him by outsmarting his fire trick, which she was aware of from having read about it"*, which is substantively correct and scores 0/5 because it never says "smoke rocket". Tuning a retrieval parameter against a metric that noisy is how I would have ended up shipping q3's false answer.

On retrieval itself, a hard per-section cap is the wrong instrument — it helps distributed answers and damages concentrated ones. MMR on inter-chunk similarity would penalise redundancy without imposing an arbitrary structural quota.

## One surprise

**Two, and the first is the one that would have shipped unnoticed.**

q1 asks who Jabez Wilson's assistant was and what his real identity was. It passes source-match and finds both `Vincent Spaulding` and `John Clay`. But the retrieved sections were "Holmes Investigates", "Opening" and "The Strange Work" — and the John Clay identification lives in "The Identity of the Assistant", which was never retrieved at any k or any cap setting. The model supplied the right answer from its own training knowledge of Doyle, then said so:

> This information is not explicitly stated in the provided excerpts, but it is implied through the context of the story.

A green ✓ and a correct answer concealing a completely ungrounded one. On a public-domain corpus the model already knows, source-match is a much weaker signal than it appears — it confirms the right *story* was retrieved, not that the answer came from the retrieved text. On a private corpus this failure would have surfaced as a plain hallucination instead.

**Second: `temperature=0.0` is not deterministic.** In experiment 2, q2 scored 1/6 at cap=3 and 2/6 at cap=none while retrieving byte-identical context. Experiment 3 confirmed it directly — same context hash, three repeated calls:

| question | distinct answers from identical context |
|---|---|
| q1, q3, q4 | 1 of 3 — stable |
| q2 (both configs) | 3 of 3 — all different |
| q5 | 3 of 3 and 2 of 3 |

4 of 10 configurations produced more than one answer from an unchanged input. The pattern is suggestive: the questions that varied are precisely the two whose retrieved context does *not* fully contain the answer. Where the context was sufficient, output was stable; where the model had to improvise, it improvised differently each time. That's a hypothesis this sample supports rather than proves, but it implies answer variance may be a usable signal for detecting weak grounding — which is a more interesting idea than the tuning question I set out to answer.

---

## Stretch

Not attempted. Rather than hybrid retrieval and cross-encoder reranking, the available time went into the three retrieval experiments above, which turned out to be the more useful investigation for this corpus: they identified a failure mode (single-section redundancy), tested the obvious fix, and established that the apparent improvement is mostly noise. Hybrid retrieval's advantage is rare exact-match terms, and this corpus has almost none.

## Appendix A — the five Q&A pairs

Full transcripts, including retrieved sections and similarity scores, are in `mp2_qa_transcript.txt`. Summarised:

| # | Question | Source matched | Facts | Note |
|---|---|---|---|---|
| q1 | Wilson's assistant and his real identity | ✓ 01 | 2/5 | Correct but ungrounded — see One surprise |
| q2 | What killed Julia Stoner, how discovered | ✓ 02 | 2/6 | Mechanism missing; all chunks from one section |
| q3 | Who was arrested for the blue carbuncle theft | ✓ 03 | 3/5 | Correct and fully grounded |
| q4 | Stark's fee and conditions | ✓ 04 | 4/5 | Best result; all three conditions returned |
| q5 | How Adler revealed the photograph, and beat Holmes | ✓ 05 | 0/5 | Half the question unanswered |

`hydraulic press` (q4) and `Hotel Cosmopolitan` (q3) were poorly chosen expected facts on my part — neither is needed to answer its question, so both misses are artefacts of my question design rather than pipeline defects.

## Appendix B — files

| File | Contents |
|---|---|
| `mp2_rag.py` | The pipeline as submitted. Unmodified by any experiment. |
| `data/learner_questions.jsonl` | The three learner questions (q3–q5). |
| `mp2_validation.txt` | `ingest` + `validate` output, 5/5 source-match. |
| `experiments/mp2_qa_transcript.txt` | Full answers, retrieved sections, scores, k-sweep. |
| `experiments/mp2_experiment.txt` | Experiment 1 — cap=1 vs baseline. |
| `experiments/mp2_experiment2.txt` | Experiment 2 — cap sweep 1/2/3/none. |
| `experiments/mp2_experiment3.txt` | Experiment 3 — repeat runs and determinism. |

All experiments import `mp2_rag.py` and re-rank its output. None of them modify it.
