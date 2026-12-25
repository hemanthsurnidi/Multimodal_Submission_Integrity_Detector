# Evaluation Report

## 1. Benchmark Setup
The pipeline was evaluated on the 13-file synthetic ground-truth corpus in `sample_submissions/` (documented in `sample_submissions/dataset_manifest.json`), covering:
- 5 PDFs (original, exact copy, AI-generated, external copy, 0-byte corrupted)
- 5 DOCX files (source, paraphrased, 3 original answers with a shared 180+ word prompt)
- 3 MP4 videos (cross-modal spoken match, original speech, silent video)

## 2. Quantitative Metrics (Plagiarism & Integrity Flagging)

Evaluating plagiarism detection (`HIGH` / `MEDIUM` flag vs. ground-truth `ground_truth_plagiarized` across the 11 readable files; 2 degraded files were safely skipped):

| Metric | Value | Details |
| :--- | :--- | :--- |
| **True Positives (TP)** | **6 / 6** | `sub_01`, `sub_02`, `sub_04`, `sub_06`, `sub_07`, `pitch_01_cross_modal.mp4` |
| **False Positives (FP)** | **0 / 5** | `sub_08`, `sub_09`, `sub_10` (boilerplate discounted), `pitch_02`, `sub_03` |
| **False Negatives (FN)** | **0** *(Plagiarism)* / **1** *(AI-only)* | `sub_03_ai_generated.pdf` scored 38.1% AI probability (below 45% threshold) |
| **Plagiarism Precision** | **100.0%** | `6 / (6 + 0)` |
| **Plagiarism Recall** | **100.0%** | `6 / (6 + 0)` |
| **Degraded File Handling** | **2 / 2** | `sub_05_corrupted_empty.pdf` & `pitch_03_silent.mp4` skipped without crash |

### Confusion Matrix (Plagiarism Detection)
| | Predicted Plagiarized | Predicted Clean |
| :--- | :---: | :---: |
| **Actual Plagiarized (6)** | **6** | 0 |
| **Actual Clean (5)** | 0 | **5** |

## 3. Failure & Edge-Case Analysis (Real Observations)

### Case 1: Under-Detection on Short LLM-Generated Essays (`sub_03_ai_generated.pdf`)
- **What happened:** `sub_03_ai_generated.pdf` (~180 words of formal LLM-style prose) scored **38.1% AI Probability** (`roberta: 3.6%`, `perplexity: 41.9%`, `stylometry: 44.9%`), which landed below the `45%` MEDIUM threshold. Meanwhile, `sub_04_external_wiki.pdf` (formal encyclopedic prose) scored **50.3%**.
- **Why:** Open-source detectors like `Hello-SimpleAI/chatgpt-detector-roberta` are calibrated on longer multi-paragraph ChatGPT outputs and tend to be conservative on short passages, while formal encyclopedic writing naturally has lower perplexity.
- **How to resolve:** Calibrate AI thresholds per document length (require ≥300 words before flagging), or calibrate ensemble weights on a labeled validation set of modern LLM vs. student essays.

### Case 2: ASR Transcription Drift in Cross-Modal Audio (`pitch_01_cross_modal.mp4`)
- **What happened:** Whisper `tiny` transcribed *"Cold-chain battery sensors monitor cargo temperature every thirty seconds and alert warehouse supervisors"* as *"Gold chain battery sensors monitor cargo temperature every 30 seconds in alert warehouse. Supervisors..."*.
- **Why:** Lightweight `whisper-tiny` trades word-level accuracy on domain terms (*"cold-chain"*) for CPU speed.
- **Impact & Resolution:** Because we used semantic embeddings (`all-MiniLM-L6-v2`) instead of exact keyword matching, the chunk still matched `sub_01_original_supply.pdf` at **0.86 cosine similarity**. In production, upgrading to `whisper-base` or `small` (or adding domain vocabulary prompting) further reduces ASR errors.

## 4. Trade-Off Analysis (Models & Index vs. Compute)
- **Embedding Model (`all-MiniLM-L6-v2` vs. larger models):** Chosen for 384-dim vectors and fast CPU inference (~80MB). Larger models (e.g., `bge-large-en-v1.5`, 1024-dim) improve nuance on heavy paraphrasing but increase RAM and indexing time by ~3–4×.
- **Vector Index (`faiss.IndexFlatIP` vs. `HNSW`):** `IndexFlatIP` gives 100% exact cosine similarity with zero build overhead for small batches (10–1,000 docs). For 10,000+ submissions, switching to `IndexHNSWFlat` trades <1–2% recall for sub-millisecond approximate nearest-neighbor search.
- **Cosine Threshold (`0.65`):** Empirical testing showed heavily paraphrased pairs with almost no shared keywords score ~`0.67` on `all-MiniLM-L6-v2`, whereas unrelated texts score `< 0.25`. Setting `0.65` catches paraphrasing without triggering false positives.
