import os
import tempfile
import unittest
from pathlib import Path

from docx import Document

from src.extractors import chunk_words, clean_text, extract_docx, extract_mp4, extract_pdf


def _write_minimal_pdf(path, text):
    """Write a minimal valid 1-page PDF containing the given ASCII text."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    Path(path).write_bytes(bytes(out))


class TestTask1Extractors(unittest.TestCase):
    def test_clean_text_and_chunking_overlap(self):
        raw = "Page 1 of 3\n\n  Hello   world!  \nPage 2\n"
        self.assertEqual(clean_text(raw), "Hello world!")

        words = " ".join(f"w{i}" for i in range(250))
        chunks = chunk_words(words, chunk_size=200, overlap=40)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0].split()), 200)
        # Second chunk should start at w160 (40-word overlap)
        self.assertTrue(chunks[1].startswith("w160 "))

    def test_extract_pdf_and_empty_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "sample.pdf")
            _write_minimal_pdf(pdf_path, "Vertical integration reduces supply chain risk.")
            chunks, warn = extract_pdf(pdf_path)
            self.assertIsNone(warn)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["page"], 1)
            self.assertIn("Vertical integration", chunks[0]["text"])

            empty_pdf = os.path.join(tmp, "empty.pdf")
            Path(empty_pdf).write_bytes(b"")
            chunks_empty, warn_empty = extract_pdf(empty_pdf)
            self.assertEqual(chunks_empty, [])
            self.assertIsNotNone(warn_empty)

    def test_extract_docx(self):
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = os.path.join(tmp, "sample.docx")
            doc = Document()
            doc.add_paragraph("Cloud scaling uses queues and load balancers.")
            doc.save(docx_path)

            chunks, warn = extract_docx(docx_path)
            self.assertIsNone(warn)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["modality"], "docx")
            self.assertEqual(chunks[0]["page"], 1)

    def test_extract_mp4_graceful_on_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_mp4 = os.path.join(tmp, "broken.mp4")
            Path(bad_mp4).write_bytes(b"")
            chunks, warn = extract_mp4(bad_mp4)
            self.assertEqual(chunks, [])
            self.assertIsNotNone(warn)


if __name__ == "__main__":
    unittest.main(verbosity=2)
