# Evaluation Report

## 1. How We Tested
We tested the pipeline on 13 synthetic files in `sample_submissions/` (listed in `sample_submissions/dataset_manifest.json`):
- **5 PDFs:** 1 original with a shared prompt + video-matched Page 2, 1 exact copy, 1 AI-written essay, 1 external copy, and 1 empty (0-byte) PDF.
- **5 DOCX files:** 1 source doc, 1 paraphrased copy, and 3 original answers sharing the same exam prompt.
- **3 MP4 videos:** 1 spoken pitch reading a PDF paragraph, 1 original spoken pitch, and 1 silent video.

## 2. Results & Confusion Matrix (Plagiarism Detection)

Across the 11 readable files (2 broken/silent files were safely skipped with warnings):

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **True Positives (Caught Copying)** | **6 / 6** | `sub_01`, `sub_02`, `sub_04`, `sub_06`, `sub_07`, `pitch_01_cross_modal.mp4` |
| **False Positives (Wrongly Flagged)** | **0 / 5** | `sub_08`, `sub_09`, `sub_10` (shared prompt ignored), `pitch_02`, `sub_03` |
| **Precision** | **100.0%** | Every file flagged for copying was actually copied |
| **Recall** | **100.0%** | Every copied file (including video and paraphrased) was caught |
| **Broken/Silent Files Handled** | **2 / 2** | `sub_05_corrupted_empty.pdf` & `pitch_03_silent.mp4` skipped without crashing |

| | Predicted Plagiarized | Predicted Clean |
| :--- | :---: | :---: |
| **Actually Plagiarized (6)** | **6** | 0 |
| **Actually Clean (5)** | 0 | **5** |

## 3. Two Real Mistakes / Limitations We Observed

### Failure Case 1: Short AI Essay Scored Too Low (`sub_03_ai_generated.pdf`)
- **What happened:** `sub_03_ai_generated.pdf` (~180 words of formal AI-style writing) scored **24.5% AI probability**, which stayed below our `45%` MEDIUM warning cutoff.
- **Why:** Open-source AI detectors like `Hello-SimpleAI/chatgpt-detector-roberta` are trained mostly on longer multi-paragraph essays and often give low scores on short 1-paragraph texts.
- **How to fix it:** Only run strict AI flagging on longer submissions (300+ words), or tune the cutoff using a small labeled set of real student vs. AI essays.

### Failure Case 2: Small Speech-to-Text Errors in Video (`pitch_01_cross_modal.mp4`)
- **What happened:** Whisper `tiny` misheard *"Cold-chain battery sensors"* as *"Gold chain battery sensors"* in the audio transcript.
- **Why:** The smallest Whisper model (`tiny`) is very fast on CPU, so it occasionally misses technical or domain-specific words.
- **Why it still worked & how to improve:** Because we match by **meaning** (`all-MiniLM-L6-v2` embeddings) instead of exact word matching, it still matched `sub_01_original_supply.pdf` Page 2 at **0.86 similarity**. Using `whisper-base` or `whisper-small` on a GPU would fix most word-level typos.

## 4. Model & Index Trade-Offs
- **Embedding Model (`all-MiniLM-L6-v2`):** Only ~80MB and fast on a normal laptop CPU. Bigger models (like `bge-large`) are slightly better on tricky paraphrasing, but take 3–4× more memory and time.
- **Vector Index (`IndexFlatIP` vs. `HNSW`):** `IndexFlatIP` checks every pair exactly, which is fast enough for 15–1,000 files. For 10,000+ files in production, switching to `HNSW` keeps search fast without comparing every pair one by one.
- **Similarity Cutoff (`0.65`):** Testing showed heavily paraphrased sentences score around `0.67`, while unrelated topics score below `0.25`, so `0.65` catches paraphrasing without flagging original work.
