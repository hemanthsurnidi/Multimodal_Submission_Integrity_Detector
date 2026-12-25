import logging
import os
import re
from pathlib import Path

import av
import numpy as np
from docx import Document
from faster_whisper import WhisperModel
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# Cache the Whisper model so we only load it once per run.
_whisper_cache = {}


def _get_whisper_model(model_size="tiny"):
    if model_size not in _whisper_cache:
        logger.info("Loading Whisper '%s' model on CPU...", model_size)
        _whisper_cache[model_size] = WhisperModel(
            model_size, device="cpu", compute_type="int8"
        )
    return _whisper_cache[model_size]


def clean_text(text):
    """Normalize whitespace and strip simple page-number lines."""
    if not text:
        return ""

    # Remove standalone lines like "Page 1", "Page 2 of 10", or "- 3 -"
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if re.fullmatch(r"(page\s*\d+(\s*of\s*\d+)?|-\s*\d+\s*-)", stripped, re.I):
            continue
        if stripped:
            cleaned_lines.append(stripped)

    joined = " ".join(cleaned_lines)
    return re.sub(r"\s+", " ", joined).strip()


def chunk_words(text, chunk_size=200, overlap=40):
    """Split text into overlapping word chunks (~200-300 tokens each)."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def _format_ts(seconds):
    """Convert seconds (float) to HH:MM:SS string."""
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def extract_pdf(file_path):
    """Extract cleaned, chunked text with page numbers from a PDF."""
    if os.path.getsize(file_path) == 0:
        return [], "Empty PDF file (0 bytes)"

    chunks = []
    doc_id = Path(file_path).name
    try:
        reader = PdfReader(file_path)
        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_text(raw)
            for piece in chunk_words(cleaned):
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "modality": "pdf",
                        "text": piece,
                        "page": page_num,
                        "timestamp": None,
                    }
                )
    except Exception as exc:
        return [], f"Failed to read PDF ({exc})"

    if not chunks:
        return [], "No readable text found in PDF"
    return chunks, None


def extract_docx(file_path):
    """Extract cleaned, chunked text from a DOCX with estimated page numbers."""
    if os.path.getsize(file_path) == 0:
        return [], "Empty DOCX file (0 bytes)"

    doc_id = Path(file_path).name
    try:
        doc = Document(file_path)
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        full_text = clean_text(" ".join(parts))
    except Exception as exc:
        return [], f"Failed to read DOCX ({exc})"

    if not full_text:
        return [], "No readable text found in DOCX"

    # DOCX has no fixed page numbers, so estimate ~300 words per page.
    words = full_text.split()
    chunks = []
    words_per_page = 300
    for idx, piece in enumerate(chunk_words(full_text)):
        approx_page = (idx * 160) // words_per_page + 1
        chunks.append(
            {
                "doc_id": doc_id,
                "modality": "docx",
                "text": piece,
                "page": approx_page,
                "timestamp": None,
            }
        )
    return chunks, None


def extract_mp4(file_path, model_size="tiny"):
    """Transcribe spoken audio from an MP4 file with start-end timestamps."""
    if os.path.getsize(file_path) == 0:
        return [], "Empty MP4 file (0 bytes)"

    doc_id = Path(file_path).name
    try:
        audio_chunks = []
        with av.open(str(file_path)) as container:
            if not container.streams.audio:
                return [], "MP4 has no audio track"
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    audio_chunks.append(resampled.to_ndarray().reshape(-1))
        if not audio_chunks:
            return [], "Silent MP4 (no audio frames)"
        audio_array = np.concatenate(audio_chunks).astype(np.float32)
    except Exception as exc:
        return [], f"Failed to decode MP4 audio ({exc})"

    try:
        model = _get_whisper_model(model_size)
        segments, _ = model.transcribe(audio_array, vad_filter=True)

        # Group short Whisper segments up to ~200 words so semantic matching works well.
        chunks = []
        buf_words = []
        buf_start = None
        buf_end = None

        for seg in segments:
            text = clean_text(seg.text)
            if not text:
                continue
            if buf_start is None:
                buf_start = seg.start
            buf_words.extend(text.split())
            buf_end = seg.end

            if len(buf_words) >= 200:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "modality": "mp4",
                        "text": " ".join(buf_words),
                        "page": None,
                        "timestamp": f"{_format_ts(buf_start)} - {_format_ts(buf_end)}",
                    }
                )
                buf_words = []
                buf_start = None

        if buf_words:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "modality": "mp4",
                    "text": " ".join(buf_words),
                    "page": None,
                    "timestamp": f"{_format_ts(buf_start)} - {_format_ts(buf_end)}",
                }
            )
    except Exception as exc:
        return [], f"Failed to transcribe MP4 ({exc})"

    if not chunks:
        return [], "Silent MP4 (no speech detected)"
    return chunks, None


def ingest_folder(input_dir, whisper_model="tiny"):
    """Read all supported files in a folder without crashing on bad inputs."""
    supported = {".pdf", ".docx", ".mp4"}
    folder = Path(input_dir)
    all_chunks = []
    warnings = []
    processed_files = []

    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue

        ext = path.suffix.lower()
        if ext == ".pdf":
            chunks, warn = extract_pdf(path)
        elif ext == ".docx":
            chunks, warn = extract_docx(path)
        else:
            chunks, warn = extract_mp4(path, model_size=whisper_model)

        if warn:
            logger.warning("%s: %s", path.name, warn)
            warnings.append({"file": path.name, "warning": warn})
        if chunks:
            all_chunks.extend(chunks)
        processed_files.append(path.name)

    return {
        "chunks": all_chunks,
        "warnings": warnings,
        "files_processed": processed_files,
    }
