# tools

Setup and run helpers. Not part of the graded pipeline — `mp2_rag.py`
at the repository root is the submission.

| File | Purpose |
|---|---|
| `mp2_install.py` | Installs dependencies, with fallbacks for PEP 668 environments. |
| `fix_env.py` | Writes `.env`; tests the Qdrant target, falls back to embedded. |
| `mp2_run.py` | Runs ingest + validate, capturing output to `mp2_validation.txt`. |
| `mp2_inspect.py` | Full answers, retrieved sections, scores, and a k-sweep. |

Each resolves the project root by walking up to the directory containing
`mp2_rag.py`, so they run correctly from here.
