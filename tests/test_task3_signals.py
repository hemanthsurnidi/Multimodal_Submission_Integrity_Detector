import unittest

from src.signals import (
    calculate_integrity_risk,
    check_external_similarity,
    estimate_ai_probability,
)


class TestTask3Signals(unittest.TestCase):
    def test_ai_probability_and_risk_levels(self):
        chunks = [
            {
                "text": (
                    "Furthermore, it is important to note that operational efficiency plays a pivotal role. "
                    "Moreover, strategic alignment ensures sustainable growth across diverse market segments. "
                    "Additionally, continuous innovation drives long-term competitive advantage."
                )
            }
        ]
        prob, breakdown = estimate_ai_probability(chunks, use_models=False)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 100.0)
        self.assertIn("stylometry", breakdown)

        self.assertEqual(calculate_integrity_risk(80.0, 10.0, 20.0), "HIGH")
        self.assertEqual(calculate_integrity_risk(25.0, 5.0, 20.0), "MEDIUM")
        self.assertEqual(calculate_integrity_risk(5.0, 5.0, 20.0), "LOW")

    def test_external_similarity_against_reference_corpus(self):
        chunks_by_doc = {
            "copied_ext.pdf": [
                {
                    "doc_id": "copied_ext.pdf",
                    "modality": "pdf",
                    "text": (
                        "Vertical integration in supply chain management happens when a firm owns "
                        "multiple stages of its production and distribution process."
                    ),
                    "page": 1,
                    "timestamp": None,
                }
            ],
            "original.pdf": [
                {
                    "doc_id": "original.pdf",
                    "modality": "pdf",
                    "text": "Freshwater aquaculture relies on water filtration and balanced fish feed.",
                    "page": 1,
                    "timestamp": None,
                }
            ],
        }
        res = check_external_similarity(
            chunks_by_doc, ref_dir="reference_corpus", threshold=0.75, use_wikipedia=False
        )
        self.assertEqual(res["copied_ext.pdf"]["external_similarity_percentage"], 100.0)
        self.assertEqual(res["copied_ext.pdf"]["external_matches"][0]["source"], "supply_chain_integration.txt")
        self.assertEqual(res["original.pdf"]["external_similarity_percentage"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
