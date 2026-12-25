# Multimodal Submission Integrity & Plagiarism Detection Engine

An end-to-end Python CLI pipeline that ingests **PDF**, **DOCX**, and **MP4** submissions, normalizes and chunks their text with page/timestamp metadata, detects internal peer-to-peer copying (including cross-modal video-to-text and paraphrased matches), estimates external plagiarism and AI-generated content likelihood, and generates human-verifiable `.json` and `.md` audit reports.

---

## Single-Command Setup & Run

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline over the sample dataset
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

Run unit tests:
```bash
python -m unittest discover -s tests -v
```

---

## Architecture & Methodology

1. **Multimodal Ingestion (`src/extractors.py`):**
   - `.pdf`: Page-by-page extraction via `pypdf`, preserving exact page numbers.
   - `.docx`: Paragraph & table extraction via `python-docx` with estimated page offsets.
   - `.mp4`: Audio decoding via `av` (PyAV) + CPU transcription via `faster-whisper` (`tiny`), preserving `HH:MM:SS - HH:MM:SS` timestamps.
   - Text is cleaned and split into overlapping ~200-word chunks (40-word overlap). Empty, silent, or corrupted files log a warning and are skipped without crashing.
2. **Vector Indexing & Peer Similarity (`src/indexer.py`):**
   - Embeds chunks into normalized 384-dim vectors using `sentence-transformers/all-MiniLM-L6-v2` and indexes them in `faiss.IndexFlatIP` (exact cosine similarity).
   - **Boilerplate Discounting:** Chunks appearing at `>= 0.82` similarity across `>= 3` (or `>= 30%`) of submissions are flagged as shared exam prompts and excluded.
   - **Self-Match Exclusion:** Matches from the same `doc_id` are excluded; cross-format video/text matches are routed to `multimodal_matches`.
3. **Multi-Signal Integrity (`src/signals.py`):**
   - **AI Detection Ensemble:** Weighted combination of `Hello-SimpleAI/chatgpt-detector-roberta` (50%), `distilgpt2` perplexity (35%), and sentence-length burstiness / type-token ratio stylometry (15%, also serving as an offline fallback).
   - **External Plagiarism:** Compares submissions against `reference_corpus/` plus live Wikipedia API snippets (with silent offline fallback).
4. **Explainable Reporting (`src/reporter.py`):**
   - Outputs `<doc>_report.json`, `<doc>_report.md`, and batch `summary_matrix.md` / `summary_matrix.json`.

---

## Task 5: 10,000-Document Scaling Architecture Brief

To scale this prototype from 15 submissions to **10,000 concurrent submissions** (~50,000–150,000 chunks, assuming ~20% include short MP4 pitches):

1. **Asynchronous Ingestion & Compute Separation:**
   - Decouple upload from processing using a message queue (**Celery + Redis** or **Kafka/SQS**).
   - Route `.pdf`/`.docx` parsing to **CPU workers** (cheap, horizontally scalable).
   - Route `.mp4` Whisper transcription and transformer inference (`all-MiniLM-L6-v2`, RoBERTa, `distilgpt2`) to **batched GPU workers** (e.g., NVIDIA T4/L4 with `ctranslate2` `float16` and dynamic batching) to cut transcription/embedding latency by 10–20×.
2. **Vector Database & Indexing Strategy (`HNSW` vs. `Flat`):**
   - At 150,000 chunks, brute-force `IndexFlatIP` becomes a latency bottleneck for all-pairs comparison.
   - Switch to **HNSW (`faiss.IndexHNSWFlat` or Qdrant/Milvus)** with `M=32, efConstruction=200`. HNSW provides $O(\log N)$ approximate nearest-neighbor lookup with >98% recall, keeping per-query search under a few milliseconds.
   - Persist embeddings and chunk metadata in a managed vector DB (Qdrant/pgvector) partitioned by `competition_id` so incremental submissions don't re-index the entire corpus.
3. **Cost, Throughput & Latency Bottlenecks:**
   - **Primary Bottleneck:** MP4 audio decoding + ASR transcription (~70–80% of compute cost). Mitigate with Voice Activity Detection (`vad_filter=True`), capping video duration, and caching transcripts by file SHA-256 hash.
   - **External API Rate Limits:** Replace live Wikipedia lookups with a pre-indexed local/Redis-cached snapshot of reference corpora and rate-limited async workers.

---

## Assumptions
- **DOCX Page Numbers:** `.docx` files do not store fixed page breaks; pages are estimated at ~300 words per page.
- **Cosine Threshold (`0.65`):** Calibrated empirically so heavily paraphrased passages are flagged while unrelated content remains at 0%.
- **Boilerplate Detection:** Activated when a batch has ≥4 documents and a chunk appears in ≥30% (min 3) of documents at ≥0.82 similarity.

## AI Coding Assistant Disclosure
An AI coding assistant (Antigravity / Gemini) was used to accelerate boilerplate scaffolding, test generation, and debugging. All architectural decisions, thresholds, and module designs were reviewed, tested, and verified end-to-end.
