# experiments

Three retrieval experiments and their captured output. These import
`mp2_rag.py` and re-rank its results — none of them modify the graded
pipeline. `mp2_reflection.md` discusses the findings.

| Script | Output | Question asked |
|---|---|---|
| `mp2_experiment.py` | `mp2_experiment.txt` | Does capping one chunk per section beat plain top-k? |
| `mp2_experiment2.py` | `mp2_experiment2.txt` | Which cap value is best: 1, 2, 3 or none? |
| `mp2_experiment3.py` | `mp2_experiment3.txt` | Is the difference real, or run-to-run noise? |

`mp2_qa_transcript.txt` holds the full five Q&A pairs with retrieved
sections and similarity scores.

These share helper code by design — each is a self-contained throwaway
probe, kept as a record of what was tested rather than as library code.
