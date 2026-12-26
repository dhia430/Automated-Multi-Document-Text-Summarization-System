"""Automatic evaluation metrics: ROUGE, BLEU, BERTScore, and concision ratios."""

from __future__ import annotations

import concurrent.futures
from typing import Any, Dict, Optional

from src.summarizers import split_sentences


def compute_concision_metrics(source_text: str, summary_text: str) -> Dict[str, Any]:
    """Compute compression rate and word/sentence ratios between source and summary."""
    src_words = len(source_text.split())
    sum_words = len(summary_text.split())
    src_sents = len(split_sentences(source_text))
    sum_sents = len(split_sentences(summary_text))

    word_ratio = round(sum_words / src_words, 4) if src_words > 0 else 0.0
    sentence_ratio = round(sum_sents / src_sents, 4) if src_sents > 0 else 0.0
    compression_rate = round((1.0 - word_ratio) * 100.0, 2) if src_words > 0 else 0.0

    return {
        "source_words": src_words,
        "summary_words": sum_words,
        "source_sentences": src_sents,
        "summary_sentences": sum_sents,
        "word_ratio": word_ratio,
        "sentence_ratio": sentence_ratio,
        "compression_rate_pct": compression_rate,
    }


def compute_rouge(reference_text: str, candidate_text: str) -> Dict[str, Optional[float]]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores (0-100 scale)."""
    if not reference_text.strip() or not candidate_text.strip():
        return {"rouge1": None, "rouge2": None, "rougeL": None, "rouge_status": "empty_input"}

    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference_text, candidate_text)
        return {
            "rouge1": round(scores["rouge1"].fmeasure * 100.0, 2),
            "rouge2": round(scores["rouge2"].fmeasure * 100.0, 2),
            "rougeL": round(scores["rougeL"].fmeasure * 100.0, 2),
            "rouge_status": "ok",
        }
    except ImportError:
        return {
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
            "rouge_status": "missing_package:rouge-score",
        }
    except Exception as exc:
        return {
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
            "rouge_status": f"error:{type(exc).__name__}",
        }


def compute_bleu(reference_text: str, candidate_text: str) -> Dict[str, Any]:
    """Compute corpus/sentence BLEU score (0-100) using sacrebleu or nltk fallback."""
    if not reference_text.strip() or not candidate_text.strip():
        return {"bleu": None, "bleu_status": "empty_input"}

    try:
        import sacrebleu

        result = sacrebleu.sentence_bleu(candidate_text, [reference_text])
        return {"bleu": round(float(result.score), 2), "bleu_status": "ok (sacrebleu)"}
    except ImportError:
        pass
    except Exception as exc:
        return {"bleu": None, "bleu_status": f"error:{type(exc).__name__}"}

    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        ref_tokens = reference_text.lower().split()
        cand_tokens = candidate_text.lower().split()
        smooth = SmoothingFunction().method1
        score = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smooth)
        return {"bleu": round(float(score) * 100.0, 2), "bleu_status": "ok (nltk)"}
    except ImportError:
        return {"bleu": None, "bleu_status": "missing_package:sacrebleu"}
    except Exception as exc:
        return {"bleu": None, "bleu_status": f"error:{type(exc).__name__}"}


def _run_bertscore_sync(reference_text: str, candidate_text: str, lang: str) -> Dict[str, Any]:
    from bert_score import score as bert_score_fn

    precision, recall, f1 = bert_score_fn(
        [candidate_text],
        [reference_text],
        lang=lang,
        verbose=False,
        rescale_with_baseline=False,
    )
    return {
        "bertscore_p": round(float(precision[0].item()) * 100.0, 2),
        "bertscore_r": round(float(recall[0].item()) * 100.0, 2),
        "bertscore_f1": round(float(f1[0].item()) * 100.0, 2),
        "bertscore_status": "ok",
    }


def compute_bertscore(
    reference_text: str,
    candidate_text: str,
    lang: str = "fr",
    timeout_s: float = 45.0,
) -> Dict[str, Any]:
    """Compute BERTScore with graceful handling for offline/timeout/missing environments."""
    if not reference_text.strip() or not candidate_text.strip():
        return {
            "bertscore_p": None,
            "bertscore_r": None,
            "bertscore_f1": None,
            "bertscore_status": "empty_input",
        }

    try:
        import bert_score  # noqa: F401
    except ImportError:
        return {
            "bertscore_p": None,
            "bertscore_r": None,
            "bertscore_f1": None,
            "bertscore_status": "missing_package:bert-score",
        }

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_run_bertscore_sync, reference_text, candidate_text, lang)
    try:
        return future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError:
        return {
            "bertscore_p": None,
            "bertscore_r": None,
            "bertscore_f1": None,
            "bertscore_status": f"timeout_after_{int(timeout_s)}s",
        }
    except Exception as exc:
        return {
            "bertscore_p": None,
            "bertscore_r": None,
            "bertscore_f1": None,
            "bertscore_status": f"unavailable ({type(exc).__name__})",
        }
    finally:
        executor.shutdown(wait=False)


def evaluate_summary(
    source_text: str,
    summary_text: str,
    reference_text: Optional[str] = None,
    include_bertscore: bool = False,
    lang: str = "fr",
) -> Dict[str, Any]:
    """Run all requested automatic evaluation metrics for a single summary."""
    metrics: Dict[str, Any] = compute_concision_metrics(source_text, summary_text)

    if reference_text and reference_text.strip():
        metrics.update(compute_rouge(reference_text, summary_text))
        metrics.update(compute_bleu(reference_text, summary_text))
        if include_bertscore:
            metrics.update(compute_bertscore(reference_text, summary_text, lang=lang))
        else:
            metrics.update(
                {
                    "bertscore_p": None,
                    "bertscore_r": None,
                    "bertscore_f1": None,
                    "bertscore_status": "skipped",
                }
            )
    else:
        metrics.update(
            {
                "rouge1": None,
                "rouge2": None,
                "rougeL": None,
                "rouge_status": "no_reference",
                "bleu": None,
                "bleu_status": "no_reference",
                "bertscore_p": None,
                "bertscore_r": None,
                "bertscore_f1": None,
                "bertscore_status": "no_reference",
            }
        )
    return metrics
