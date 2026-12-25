import unittest

from src.indexer import build_index, compute_peer_similarity


class TestTask2Indexer(unittest.TestCase):
    def test_paraphrased_match_and_self_match_exclusion(self):
        chunks = [
            {
                "doc_id": "student_a.docx",
                "modality": "docx",
                "text": "The company's main competitive edge comes from owning its suppliers and distribution channels.",
                "page": 1,
                "timestamp": None,
            },
            {
                "doc_id": "student_b.docx",
                "modality": "docx",
                "text": "Their primary market advantage relies on controlling upstream vendors and delivery networks.",
                "page": 1,
                "timestamp": None,
            },
            {
                "doc_id": "student_c.pdf",
                "modality": "pdf",
                "text": "Solar microgrids store daytime energy in lithium batteries for nighttime hospital use.",
                "page": 1,
                "timestamp": None,
            },
        ]
        index, embeddings = build_index(chunks)
        res = compute_peer_similarity(chunks, index, embeddings, threshold=0.65)

        # Student A and B paraphrased each other; Student C is completely original.
        self.assertEqual(res["student_a.docx"]["peer_similarity_percentage"], 100.0)
        self.assertEqual(res["student_a.docx"]["peer_matches"][0]["matched_file"], "student_b.docx")
        self.assertEqual(res["student_c.pdf"]["peer_similarity_percentage"], 0.0)

    def test_boilerplate_prompt_is_discounted(self):
        shared_prompt = (
            "Case Study Prompt: Analyze the operational bottlenecks of a mid-sized logistics company "
            "expanding into three new regional markets and propose a concrete five-year roadmap."
        )
        unique_answers = [
            "We recommend automating warehouse sorting with barcode scanners to cut dispatch delays.",
            "Expanding rail freight partnerships will lower fuel costs across coastal corridors.",
            "Hiring regional fleet managers improves last-mile delivery reliability in rural zones.",
            "Switching to electric delivery vans reduces maintenance expenses over a five-year horizon.",
        ]
        chunks = []
        for i, ans in enumerate(unique_answers):
            doc_id = f"sub_{i}.pdf"
            chunks.append({"doc_id": doc_id, "modality": "pdf", "text": shared_prompt, "page": 1, "timestamp": None})
            chunks.append({"doc_id": doc_id, "modality": "pdf", "text": ans, "page": 2, "timestamp": None})

        index, embeddings = build_index(chunks)
        res = compute_peer_similarity(chunks, index, embeddings, threshold=0.78)

        for i in range(4):
            doc_id = f"sub_{i}.pdf"
            self.assertEqual(res[doc_id]["boilerplate_chunks_skipped"], 1)
            self.assertEqual(res[doc_id]["peer_similarity_percentage"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
