# Multimodal Submission Integrity & Plagiarism Detector

A Python command-line tool that checks student/competition submissions in **PDF**, **DOCX**, and **MP4** (video) formats. It finds copying between students (even across video and text, or when words are paraphrased), checks against external articles, estimates if text was written by AI, and creates easy-to-read `.json` and `.md` reports with exact page numbers and video timestamps.

---

## Key Engineering Highlights

- **Tested Every Step Separately (`tests/`):** Instead of only testing at the end, each part of the pipeline has its own automated unit tests (`test_task1_extractors.py`, `test_task2_indexer.py`, `test_task3_signals.py`). All 8 tests verify text cleaning, chunk overlap, paraphrased matching, self-match exclusion, shared-prompt filtering, external matching, and safe handling of 0-byte/broken files.
- **3-Signal AI-Detection Ensemble:** A single AI detector can be fooled if someone asks an LLM to "write casually like a human." To handle this better, we combine three different checks—a RoBERTa AI classifier (50%), `distilgpt2` word predictability/perplexity (35%), and sentence-length variation/burstiness (15%, which also acts as an automatic offline fallback).
- **Real-World Threshold Calibration:** Testing on paraphrased sentences showed that `all-MiniLM-L6-v2` gives ~`0.67` cosine similarity when words are swapped with synonyms, while unrelated topics score below `0.25`. We tuned the match cutoff to `0.65` and the shared-prompt filter to `0.75` based on these actual measurements.
- **Zero-Setup Video Audio Extraction:** Instead of forcing reviewers to install `ffmpeg` manually on their computer, we decode `.mp4` audio directly in Python using `av` (PyAV) and pass it straight to `faster-whisper`, so the project works out of the box on any machine.

---

## Quick Setup & Run

Run these commands to clone, set up, and run the tool on the 13 sample files:

```bash
git clone https://github.com/hemanthsurnidi/Multimodal_Submission_Integrity_Detector.git
cd Multimodal_Submission_Integrity_Detector
python -m venv .venv
.venv\Scripts\activate        # On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

To run the unit tests:
```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

- `src/extractors.py` — Reads `.pdf`, `.docx`, and `.mp4` files, cleans up page headers/extra spaces, and splits text into ~200-word overlapping chunks. Skips empty or broken files safely without crashing.
- `src/indexer.py` — Turns text chunks into number lists (embeddings) using `all-MiniLM-L6-v2` and stores them in FAISS to find similar passages across different files (ignoring self-matches and shared exam prompts).
- `src/signals.py` — Estimates AI-generated probability (combining RoBERTa, `distilgpt2` perplexity, and sentence-length variation) and checks external copying against `reference_corpus/` + Wikipedia.
- `src/reporter.py` — Generates one `.json` report and one `.md` report per file, plus a `summary_matrix.md` / `summary_matrix.json` for the whole batch.
- `run_integrity_check.py` — Main CLI script that runs all 4 steps from one command.

---

## How It Works (Methodology)

1. **Read & Split (`extractors.py`):**
   - PDFs are read page by page (`pypdf`) so every chunk keeps its exact page number.
   - Word docs are read paragraph by paragraph (`python-docx`) with estimated page numbers.
   - MP4 videos have their audio extracted with `av` and converted to text with `faster-whisper` (`tiny`), keeping exact `HH:MM:SS - HH:MM:SS` timestamps.
   - Text is split into 200-word chunks with a 40-word overlap so sentences at chunk edges are not cut in half.
2. **Compare Meaning (`indexer.py`):**
   - Uses `all-MiniLM-L6-v2` so two passages with the same meaning (even with different words) get similar vectors.
   - Uses FAISS (`IndexFlatIP`) to compare every chunk against all other files (never matching a file to itself).
   - If a chunk appears almost identically across 3+ files (at least 30% of the batch), it is treated as a shared exam prompt and ignored.
3. **AI & External Checks (`signals.py`):**
   - Combines 3 signals for AI detection: a RoBERTa AI detector (50%), `distilgpt2` word predictability (35%), and sentence-length variation (15%, which also works offline as a fallback).
   - Checks external copying against local articles in `reference_corpus/` and live Wikipedia search (falling back to local files if offline).
4. **Reports (`reporter.py`):**
   - Outputs `<filename>_report.json` (matching the assessment schema) and `<filename>_report.md` with quoted passages, page numbers, and video timestamps.

---

## Evaluation Summary

We tested the pipeline on 13 synthetic files in `sample_submissions/` (5 PDFs, 5 DOCX, 3 MP4s — ground truth in `sample_submissions/dataset_manifest.json`):

- **Plagiarism & Cross-Modal Detection:** Caught **6 out of 6** copied/paraphrased/video-matched files (**100% precision, 100% recall**).
- **Shared Exam Prompt Handling:** **0 false positives** across the original answers that shared the same prompt header.
- **Broken/Empty Files:** Safely skipped the 0-byte PDF (`sub_05_corrupted_empty.pdf`) and silent video (`pitch_03_silent.mp4`) with clear warnings.
- **AI Detection Note:** The short AI-generated essay (`sub_03_ai_generated.pdf`) scored 24.5% AI probability (highest among non-copied docs, but below our 45% flag cutoff). See [EVALUATION.md](EVALUATION.md) for the full confusion matrix and failure analysis.

---

## Scaling to 10,000 Documents in Production

To handle 10,000 concurrent submissions (~50,000–150,000 chunks) in production:

1. **Queues & CPU vs. GPU Workers:**
   - Put uploaded files into a job queue (like **Redis + Celery** or **AWS SQS**) instead of processing one by one.
   - Run cheap **CPU workers** to read PDFs and Word docs.
   - Run **GPU workers** (e.g., NVIDIA T4/L4) for Whisper video transcription and AI/embedding models, batching multiple chunks together to make them 10–20× faster.
2. **Vector Database (`HNSW` vs. `Flat`):**
   - Our prototype uses `faiss.IndexFlatIP` (exact comparison), which is great for 15–1,000 files but gets slow at 150,000+ chunks.
   - In production, switch to **HNSW** (`faiss.IndexHNSWFlat` or a vector database like **Qdrant** / **pgvector**), which finds nearest matches in milliseconds with ~98%+ accuracy, and store each competition in its own partition so new uploads don't re-index old ones.
3. **Biggest Bottlenecks (Cost & Speed):**
   - **Video transcription (Whisper)** takes ~70–80% of the compute time and cost. We can speed this up by skipping silent parts (`vad_filter=True`), limiting video length, and caching transcripts by file hash so duplicate uploads aren't transcribed twice.
   - **External web checks** should query a local cached article index instead of live web requests to avoid rate limits.

---

## Assumptions
- **DOCX Page Numbers:** Word files don't store fixed page breaks, so pages are estimated at ~300 words per page.
- **Similarity Cutoff (`0.65`):** Chosen after testing showed heavily paraphrased sentences score around `0.67` while unrelated sentences score below `0.25`.
- **Shared Prompt Filter:** Activated when a batch has at least 4 files and a chunk repeats across ≥30% (min 3) of them at ≥0.75 similarity.

## AI Coding Assistant Disclosure
An AI coding assistant (Antigravity / Gemini) was used to help write boilerplate code, generate synthetic test files, and debug issues. All design choices, thresholds, and test results were reviewed and verified end-to-end.
