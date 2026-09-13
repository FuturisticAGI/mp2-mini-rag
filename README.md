# MP2 · Mini-RAG over a Sherlock Holmes corpus

I built this end-to-end retrieval-augmented generation pipeline for Week 9 of the
Agentic AI & RAG Engineering programme.

```
corpus/*.txt  →  chunk  →  embed  →  Qdrant
                                        ↓
                    question  →  retrieve  →  answer + citations
```

**Result:** 80 chunks across 5 stories, source-match **5/5** on the two
predefined and three learner questions.

---

## Quick start

```
python tools/mp2_install.py   # installs openai, qdrant-client, python-dotenv
python tools/fix_env.py       # writes .env (credentials + Qdrant target)
python tools/mp2_run.py       # ingest + validate, writes mp2_validation.txt
```

`mp2_run.py` runs the full pipeline and captures its output. To ask ad-hoc
questions interactively:

```
python mp2_rag.py ask
```

### Credentials

`fix_env.py` writes a `.env` file containing:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Embeddings and chat completion. Picked up from the shell if already exported. |
| `QDRANT_URL` | Either a Qdrant Cloud cluster URL, or `local`. |
| `QDRANT_API_KEY` | Cluster key. Not needed when `QDRANT_URL=local`. |

I run Qdrant **embedded** by setting `QDRANT_URL=local`. This runs it — in-process, persisting to
`./qdrant_local`, with no server, no Docker and no network. At 80 vectors this
behaves identically to a hosted cluster, and it keeps the project runnable
inside a sandbox with restricted outbound access. `fix_env.py` falls back to it
automatically if a configured cluster can't be reached.

`.env` and `qdrant_local/` are both gitignored.

---

## How it works

**Load** (`load_corpus`) — reads every `.txt` in `corpus/`, taking the first
non-empty line as the story title.

**Chunk** (`chunk_document`) — I split on paragraph boundaries and detect
section headers heuristically: a short standalone line with no terminal
punctuation. Each chunk carries `source`, `title`, `section` and `text`, and I never let a
chunk cross a section boundary, so citations are exact. I pack sentences to a
500-character target with 80 characters of *sentence-level* overlap, so no
chunk begins mid-word.

**Embed** (`embed_texts`) — batches through `text-embedding-3-small`. I sort results
by the API's returned `index` rather than trusting response order, since a
misordering would silently attach the wrong payload to a vector. I embed each
chunk with its title and section prepended; the raw text is what gets stored
and shown. Section names repeat across stories, so the extra
context helps retrieval tell them apart.

**Store** (`setup_collection`, `ingest_chunks`) — recreates the collection with
1536-dimension cosine vectors and upserts in batches.

**Retrieve** (`retrieve`) — embeds the query and returns the top k chunks with
their similarity scores.

**Answer** (`answer`) — formats retrieved chunks as
`[Source: <title> — <section>]` blocks, calls `gpt-4o-mini` at temperature 0
with a system prompt restricting it to the supplied excerpts, and returns the
answer with citations and latency.

### Client compatibility

`qdrant-client` removed `search()` in favour of `query_points()`, and
deprecated `recreate_collection()`. I try the current method at both call sites and
fall back to the legacy one, so this runs on old and new clients alike. I built
and tested it against `qdrant-client` 1.19 and `openai` 1.107 on Python 3.10.

---

## Interpreting the results

`python mp2_run.py` prints, per question, a ✓ or ✗ for source-match, the cited
sources, and a `facts matched` count.

**Source-match is the pass criterion.** It confirms the expected story appeared
among the cited sources.

**`facts matched` is a diagnostic, not a grade.** It is a substring check
against `expected_facts` in the JSONL files, so a correct answer phrased
differently scores low. One of the five answers here is substantively right and
matches zero expected facts.

**A ✓ does not prove the answer was grounded in the retrieved text.** This
corpus is public-domain Conan Doyle, which the model already knows. I found one
case where the pipeline cited the right story while the section containing the
answer was never retrieved — the model supplied the fact from its own training
knowledge and said so. I cover this in detail in `mp2_reflection.md`.

---

## Repository layout

```
mp2_rag.py              ← the graded pipeline
mp2_reflection.md       ← four-section reflection
mp2_validation.txt      ← ingest + validate output, 5/5
README.md
requirements.txt
corpus/                 ← 5 story summaries
data/                   ← predefined + learner questions
tools/                  ← setup and run helpers
experiments/            ← three retrieval experiments + captured output
```

`mp2_rag.py` is the submission. Everything under `tools/` and `experiments/`
is scaffolding I wrote around it — installers, runners, and throwaway probes
— kept in the repository so the results in the reflection can be reproduced.
They import `mp2_rag.py` and re-rank its output; none of them modify it.

### Submitted

| File | Contents |
|---|---|
| `mp2_rag.py` | The pipeline. |
| `data/learner_questions.jsonl` | Three learner-authored questions. |
| `mp2_reflection.md` | Four-section reflection. |
| `mp2_validation.txt` | `ingest` + `validate` output, 5/5. |
| `README.md` | This file. |

### Supporting

| File | Contents |
|---|---|
| `tools/mp2_install.py` | Dependency installer with fallbacks for PEP 668 environments. |
| `tools/fix_env.py` | Writes `.env`; tests the Qdrant target and falls back to embedded. |
| `tools/mp2_run.py` | Runs ingest + validate, capturing output to a file. |
| `tools/mp2_inspect.py` | Full answers, retrieved sections, scores, plus a k-sweep. |
| `experiments/mp2_experiment*.py` | Three retrieval experiments (see reflection). |
| `experiments/*.txt` | Captured output from each run. |

Each script under `tools/` and `experiments/` resolves the project root by
walking up to the directory containing `mp2_rag.py`, so they run correctly
from their subfolders.

### Corpus

Five condensed summaries of stories from *The Adventures of Sherlock Holmes*
(1892, public domain), supplied with the assignment. Filenames are load-bearing
— `expected_source` in both JSONL files matches on them exactly, so renaming a
corpus file breaks validation.

---

## Cost

A full `ingest` plus `validate` is one embedding batch and five chat
completions — well under $0.01. All experiments together added roughly 60 more
calls, still a few cents.
