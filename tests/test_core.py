"""Unit tests for core summarization, metrics, faithfulness, and feedback modules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.faithfulness import audit_faithfulness
from src.feedback import FeedbackEntry, LocalCSVJSONLBackend, compute_rating_summary
from src.i18n import t
from src.metrics import compute_concision_metrics, evaluate_summary
from src.summarizers import chunk_text_with_overlap, detect_language, format_structured_summary, run_summarization
from src.utils import build_json_report, build_markdown_report, build_pdf_report, load_sample_texts, merge_documents


SAMPLE_TEXT = (
    "L'Union européenne a adopté l'AI Act en 2024 pour encadrer l'intelligence artificielle. "
    "Les systèmes à risque inacceptable sont interdits depuis février 2025. "
    "Les systèmes à haut risque utilisés dans la santé ou les transports doivent respecter des règles strictes. "
    "Les amendes peuvent atteindre 35 millions d'euros ou 7 % du chiffre d'affaires mondial. "
    "L'objectif est de protéger les droits fondamentaux des 450 millions de citoyens européens."
)


class TestSummarizers(unittest.TestCase):
    def test_tfidf_and_textrank_extractive(self) -> None:
        for sid in ("tfidf", "textrank"):
            res = run_summarization(SAMPLE_TEXT, sid, extractive_sentences=2)
            self.assertTrue(res.ok, msg=res.error)
            self.assertGreater(len(res.summary.split()), 5)
            self.assertGreaterEqual(res.latency_s, 0.0)

    def test_chunk_text_with_overlap(self) -> None:
        long_text = " ".join([f"Sentence number {i} contains useful technical facts." for i in range(60)])
        chunks = chunk_text_with_overlap(long_text, chunk_words=80, overlap_words=20)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertTrue(chunk.strip())

    def test_llm_api_demo_mode_without_key(self) -> None:
        res = run_summarization(SAMPLE_TEXT, "llm_api")
        # Either succeeds if env key exists, or cleanly returns demo-mode message without crashing
        if not res.ok:
            self.assertIn("Mode Démo", res.error or "")


class TestMetricsAndFaithfulness(unittest.TestCase):
    def test_concision_and_evaluate(self) -> None:
        summary = "L'Union européenne a adopté l'AI Act en 2024 avec des amendes jusqu'à 35 millions d'euros."
        conc = compute_concision_metrics(SAMPLE_TEXT, summary)
        self.assertGreater(conc["compression_rate_pct"], 0.0)
        self.assertLess(conc["word_ratio"], 1.0)

        ev = evaluate_summary(SAMPLE_TEXT, summary, reference_text=summary, include_bertscore=False)
        self.assertEqual(ev["bertscore_status"], "skipped")
        self.assertIn("compression_rate_pct", ev)

    def test_faithfulness_flags_hallucination(self) -> None:
        hallucinated = "En 2032, la NASA a infligé 999 millions d'euros d'amende à MarsCorp."
        audit = audit_faithfulness(SAMPLE_TEXT, hallucinated)
        self.assertTrue(audit["hallucination_alert"])
        self.assertTrue(len(audit["ungrounded_numbers"]) > 0 or len(audit["ungrounded_entities"]) > 0)
        self.assertIn("Ancrage lexical", audit["highlighted_html"])

    def test_faithfulness_grounded_summary(self) -> None:
        grounded = "L'Union européenne a adopté l'AI Act en 2024 pour protéger 450 millions de citoyens."
        audit = audit_faithfulness(SAMPLE_TEXT, grounded)
        self.assertGreater(audit["faithfulness_score"], 50.0)


class TestFeedbackAndUtils(unittest.TestCase):
    def test_local_feedback_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = LocalCSVJSONLBackend(data_dir=tmpdir)
            entry = FeedbackEntry(
                strategy_id="tfidf",
                strategy_name="TF-IDF Extractif (scikit-learn)",
                overall_stars=5,
                faithfulness_rating=5,
                concision_rating=4,
                fluency_rating=4,
                hallucination_detected=False,
                comment="Très fidèle au texte source.",
                source_words=80,
                summary_words=25,
            )
            ok, _ = backend.save(entry)
            self.assertTrue(ok)
            loaded = backend.load_all()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["strategy_id"], "tfidf")
            self.assertTrue((Path(tmpdir) / "feedback.csv").exists())

            stats = compute_rating_summary(loaded)
            self.assertEqual(stats["total_reviews"], 1)
            self.assertEqual(stats["average_stars"], 5.0)
            self.assertEqual(stats["distribution"][5], 1)

    def test_samples_and_reports(self) -> None:
        samples = load_sample_texts("data/sample_texts.json")
        self.assertGreaterEqual(len(samples), 4)
        merged = merge_documents([("a.txt", "Hello world."), ("b.txt", "Second doc.")])
        self.assertIn("Document : a.txt", merged)

        records = [
            {
                "strategy_id": "tfidf",
                "strategy_name": "TF-IDF",
                "summary": "Résumé test.",
                "latency_s": 0.01,
                "summary_words": 2,
                "compression_rate_pct": 80.0,
                "faithfulness_score": 90.0,
                "hallucination_alert": False,
            }
        ]
        j_str = build_json_report(SAMPLE_TEXT, "", records)
        parsed = json.loads(j_str)
        self.assertEqual(parsed["results"][0]["strategy_id"], "tfidf")
        md_str = build_markdown_report(SAMPLE_TEXT, "", records)
        self.assertIn("Rapport d'Évaluation", md_str)
        pdf_bytes = build_pdf_report(SAMPLE_TEXT, "", records, ui_lang="fr")
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        ar_records = [
            {
                "strategy_id": "tfidf",
                "strategy_name": "TF-IDF",
                "summary": "شهدت تقنيات الذكاء الاصطناعي تطوراً كبيراً.",
                "latency_s": 0.01,
                "summary_words": 6,
                "compression_rate_pct": 80.0,
                "faithfulness_score": 90.0,
                "hallucination_alert": False,
            }
        ]
        ar_pdf = build_pdf_report("نص مصدر", "", ar_records, ui_lang="ar")
        self.assertTrue(ar_pdf.startswith(b"%PDF"))

    def test_language_detection_and_i18n(self) -> None:
        self.assertEqual(detect_language(SAMPLE_TEXT), "fr")
        self.assertEqual(detect_language("The European Union adopted new rules for artificial intelligence."), "en")
        self.assertEqual(detect_language("شهدت تقنيات الذكاء الاصطناعي تطوراً كبيراً في تلخيص النصوص."), "ar")
        self.assertNotEqual(t("fr", "run_btn"), t("en", "run_btn"))
        self.assertNotEqual(t("ar", "run_btn"), t("fr", "run_btn"))
        structured = format_structured_summary(SAMPLE_TEXT, lang="en")
        self.assertIn("**Overview**", structured)
        self.assertIn("**Key Points**", structured)


if __name__ == "__main__":
    unittest.main()
