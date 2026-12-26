"""Summarization engines: Extractive (MMR TF-IDF, TextRank), Hugging Face, LLM API, Map-Reduce & Cross-Lingual."""

from __future__ import annotations

import gc
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import streamlit as st
except ImportError:  # pragma: no cover - allows running outside Streamlit
    st = None


def _cache_resource(max_entries: Optional[int] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Use st.cache_resource with optional max_entries to avoid saturating Streamlit Cloud RAM."""
    def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if st is not None and hasattr(st, "cache_resource"):
            return st.cache_resource(show_spinner=False, max_entries=max_entries)(func)
        return func
    return _decorator


ProgressCallback = Optional[Callable[[float, str], None]]


@dataclass
class SummaryResult:
    """Structured output returned by every summarization strategy."""

    strategy_id: str
    strategy_name: str
    summary: str
    latency_s: float
    num_chunks: int = 1
    used_map_reduce: bool = False
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.summary.strip())


STOPWORDS_FR = {
    "alors", "au", "aucuns", "aussi", "autre", "avant", "avec", "avoir", "bon", "car",
    "ce", "cela", "ces", "ceux", "chaque", "ci", "comme", "comment", "dans", "de",
    "des", "du", "dedans", "dehors", "depuis", "deux", "devrait", "doit", "donc",
    "elle", "elles", "en", "encore", "est", "et", "eu", "fait", "fois", "font",
    "ici", "il", "ils", "je", "juste", "la", "le", "les", "leur", "là", "ma",
    "mais", "mes", "moins", "mon", "même", "ni", "notre", "nous", "ou", "où",
    "par", "parce", "pas", "peut", "peu", "pour", "pourquoi", "quand", "que",
    "quel", "quelle", "quelles", "quels", "qui", "sa", "sans", "ses", "seulement",
    "si", "son", "sont", "sous", "sur", "ta", "tandis", "tes", "ton", "tous",
    "tout", "trop", "très", "tu", "un", "une", "votre", "vous", "étaient", "été", "être",
}

STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can",
    "could", "did", "do", "does", "doing", "done", "for", "from", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "no", "nor",
    "not", "of", "on", "once", "only", "or", "other", "our", "ours", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "yours",
}

STOPWORDS_AR = {
    "في", "من", "على", "إلى", "عن", "هذا", "هذه", "التي", "الذي", "الذين", "أن", "إن",
    "كان", "كانت", "لا", "لم", "لن", "ما", "مع", "هو", "هي", "هم", "كل", "كما", "أو",
    "ثم", "بين", "عند", "قد", "تم", "بعد", "قبل", "أي", "لكن", "حتى", "ذلك", "تلك",
    "أكثر", "بشكل", "خلال", "نحو", "حول", "هناك", "هنا", "منذ", "حيث", "إذا", "بل",
    "و", "ف", "ب", "ل", "ك", "ال", "به", "بها", "له", "لها", "منه", "منها", "فيه", "فيها",
}

STOPWORDS_FR_EN = STOPWORDS_FR | STOPWORDS_EN | STOPWORDS_AR


AVAILABLE_STRATEGIES: Dict[str, Dict[str, Any]] = {
    "tfidf": {
        "name": "TF-IDF + MMR Extractif (scikit-learn)",
        "kind": "extractive",
        "description": "Classe les phrases par TF-IDF avec diversification MMR pour éviter les redondances.",
        "default_chunk_words": 0,
    },
    "textrank": {
        "name": "TextRank + MMR Extractif (NetworkX)",
        "kind": "extractive",
        "description": "Graphe de similarité cosinus + PageRank + diversification MMR.",
        "default_chunk_words": 0,
    },
    "distilbart": {
        "name": "DistilBART (sshleifer/distilbart-cnn-12-6)",
        "kind": "hf",
        "model_id": "sshleifer/distilbart-cnn-12-6",
        "description": "Modèle génératif léger et rapide, idéal pour Streamlit Cloud (CPU).",
        "default_chunk_words": 380,
    },
    "bart": {
        "name": "BART Large CNN (facebook/bart-large-cnn)",
        "kind": "hf",
        "model_id": "facebook/bart-large-cnn",
        "description": "Modèle génératif haute qualité (plus lourd en RAM sur Cloud gratuit).",
        "default_chunk_words": 380,
    },
    "flan_t5": {
        "name": "FLAN-T5 Base (google/flan-t5-base)",
        "kind": "hf",
        "model_id": "google/flan-t5-base",
        "description": "Modèle seq2seq instruit, polyvalent pour textes techniques.",
        "default_chunk_words": 280,
    },
    "llm_api": {
        "name": "LLM API (Gemini / OpenAI via st.secrets)",
        "kind": "llm_api",
        "description": "Résumé abstractive & multilingue haute qualité via API externe si configurée.",
        "default_chunk_words": 1800,
    },
}


def detect_language(text: str) -> str:
    """Lightweight AR / FR / EN language detection using script & stopword hit counts."""
    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    latin_chars = len(re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ]", text))
    if arabic_chars > latin_chars and arabic_chars >= 5:
        return "ar"

    tokens = re.findall(r"[a-zà-öø-ÿ]+", text.lower())
    if not tokens:
        return "en"
    fr_hits = sum(1 for tok in tokens if tok in STOPWORDS_FR)
    en_hits = sum(1 for tok in tokens if tok in STOPWORDS_EN)
    diacritic_hits = len(re.findall(r"[éèêëàâùûîïôçœ]", text.lower()))
    return "fr" if (fr_hits + diacritic_hits * 0.5) >= en_hits else "en"


def split_sentences(text: str) -> List[str]:
    """Split text into clean sentences (FR/EN/AR) without requiring external NLTK downloads."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?؟۔])\s+(?=[A-ZÀ-ÖØ-Þ0-9\"'«(\u0600-\u06FF])", cleaned)
    return [s.strip() for s in parts if s.strip()]


def chunk_text_with_overlap(
    text: str,
    chunk_words: int = 350,
    overlap_words: int = 50,
) -> List[str]:
    """Split long text into sentence-aligned chunks with word overlap."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    total_words = len(text.split())
    if chunk_words <= 0 or total_words <= chunk_words:
        return [" ".join(sentences)]

    overlap_words = max(0, min(overlap_words, chunk_words // 2))
    chunks: List[str] = []
    start_idx = 0

    while start_idx < len(sentences):
        current_sents: List[str] = []
        current_len = 0
        idx = start_idx

        while idx < len(sentences):
            sent_words = len(sentences[idx].split())
            if current_sents and current_len + sent_words > chunk_words:
                break
            current_sents.append(sentences[idx])
            current_len += sent_words
            idx += 1

        chunks.append(" ".join(current_sents))
        if idx >= len(sentences):
            break

        overlap_len = 0
        next_start = idx
        while next_start > start_idx + 1 and overlap_len < overlap_words:
            next_start -= 1
            overlap_len += len(sentences[next_start].split())

        start_idx = max(start_idx + 1, next_start)

    return chunks


def _select_sentence_count(total_sentences: int, target_sentences: Optional[int], ratio: float) -> int:
    if total_sentences <= 1:
        return total_sentences
    if target_sentences is not None and target_sentences > 0:
        return min(total_sentences, target_sentences)
    return max(1, min(total_sentences, int(round(total_sentences * ratio))))


def _mmr_select(
    base_scores: np.ndarray,
    sim_matrix: np.ndarray,
    k: int,
    lambda_param: float = 0.75,
) -> List[int]:
    """Select top-k diverse sentences using Maximal Marginal Relevance (MMR)."""
    n = len(base_scores)
    if n == 0 or k <= 0:
        return []
    max_score = float(np.max(base_scores))
    norm_scores = base_scores / max_score if max_score > 0 else base_scores

    selected: List[int] = []
    candidates = list(range(n))

    while len(selected) < min(k, n) and candidates:
        if not selected:
            best = max(candidates, key=lambda i: float(norm_scores[i]))
        else:
            best = max(
                candidates,
                key=lambda i: lambda_param * float(norm_scores[i])
                - (1.0 - lambda_param) * max(float(sim_matrix[i, j]) for j in selected),
            )
        selected.append(best)
        candidates.remove(best)

    return sorted(selected)


def summarize_tfidf(
    text: str,
    target_sentences: Optional[int] = None,
    ratio: float = 0.3,
) -> str:
    """Extractive summarization combining TF-IDF importance with MMR diversity."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    k = _select_sentence_count(len(sentences), target_sentences, ratio)
    if len(sentences) <= k:
        return " ".join(sentences)

    vectorizer = TfidfVectorizer(stop_words=list(STOPWORDS_FR_EN), ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(sentences)

    scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()
    norms = np.maximum(1.0, np.sqrt([len(s.split()) for s in sentences]))
    scores = scores / norms

    sim_matrix = cosine_similarity(tfidf_matrix)
    top_indices = _mmr_select(scores, sim_matrix, k=k)
    return " ".join(sentences[i] for i in top_indices)


def summarize_textrank(
    text: str,
    target_sentences: Optional[int] = None,
    ratio: float = 0.3,
) -> str:
    """Extractive summarization using cosine-similarity graph, PageRank, and MMR."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    k = _select_sentence_count(len(sentences), target_sentences, ratio)
    if len(sentences) <= k:
        return " ".join(sentences)

    vectorizer = TfidfVectorizer(stop_words=list(STOPWORDS_FR_EN))
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(sentences)

    sim_matrix = cosine_similarity(tfidf_matrix)
    graph_matrix = sim_matrix.copy()
    np.fill_diagonal(graph_matrix, 0.0)

    graph = nx.from_numpy_array(graph_matrix)
    try:
        pr_scores = nx.pagerank(graph, max_iter=200, tol=1e-6)
        base_scores = np.array([pr_scores[i] for i in range(len(sentences))], dtype=float)
    except nx.PowerIterationFailedConvergence:
        base_scores = np.asarray(graph_matrix.sum(axis=1)).ravel()

    top_indices = _mmr_select(base_scores, sim_matrix, k=k)
    return " ".join(sentences[i] for i in top_indices)


@_cache_resource(max_entries=1)
def _load_hf_pipeline(model_id: str) -> Tuple[Any, str]:
    """Lazily load 1 Hugging Face model at a time with low_cpu_mem_usage to protect Cloud RAM."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    gc.collect()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    has_cuda = torch.cuda.is_available()

    if has_cuda:
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
            )
            return (model, tokenizer), "cuda (device_map=auto)"
        except Exception:
            pass

    torch.set_num_threads(min(2, os.cpu_count() or 2))
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, low_cpu_mem_usage=True)
    device_info = "cuda" if has_cuda else "cpu"
    model = model.to(device_info)
    model.eval()
    return (model, tokenizer), device_info


@_cache_resource(max_entries=1)
def _load_translation_model(src_lang: str, tgt_lang: str) -> Tuple[Any, Any]:
    """Lazily load lightweight MarianMT translation model (only 1 kept in RAM)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    gc.collect()
    model_name = f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, low_cpu_mem_usage=True)
    model.eval()
    return model, tokenizer


def _translate_summary(summary_text: str, src_lang: str, tgt_lang: str) -> str:
    """Translate the short final summary using lightweight HTTP translators (zero PyTorch RAM)."""
    sentences = split_sentences(summary_text) or [summary_text]

    # 1. Primary: deep-translator (chunked safely under 1500 chars)
    try:
        from deep_translator import GoogleTranslator

        translator = GoogleTranslator(source=src_lang, target=tgt_lang)
        translated_parts: List[str] = []
        batch = ""
        for sent in sentences:
            if len(batch) + len(sent) + 1 > 1400 and batch:
                res = translator.translate(batch.strip())
                if res:
                    translated_parts.append(res.strip())
                batch = sent
            else:
                batch = f"{batch} {sent}".strip()
        if batch:
            res = translator.translate(batch.strip())
            if res:
                translated_parts.append(res.strip())
        if translated_parts:
            return " ".join(translated_parts)
    except Exception:
        pass

    # 2. Fallback: direct Google Translate public JSON endpoint via requests (zero extra packages)
    try:
        import requests

        translated_parts = []
        for sent in sentences:
            resp = requests.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": src_lang, "tl": tgt_lang, "dt": "t", "q": sent},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            chunk_tr = "".join(seg[0] for seg in data[0] if seg and seg[0])
            if chunk_tr.strip():
                translated_parts.append(chunk_tr.strip())
        if translated_parts:
            return " ".join(translated_parts)
    except Exception:
        pass

    # 3. Fallback: MyMemory free translation API
    import requests

    translated_parts = []
    for sent in sentences:
        resp = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": sent[:490], "langpair": f"{src_lang}|{tgt_lang}"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        txt = data.get("responseData", {}).get("translatedText", "").strip()
        if txt:
            translated_parts.append(txt)
    if translated_parts:
        return " ".join(translated_parts)
    raise RuntimeError("All translation providers failed")


def _generate_hf_text(
    model_bundle: Tuple[Any, Any],
    model_id: str,
    text: str,
    max_new_tokens: int,
    min_length: int,
) -> str:
    """Run sequence-to-sequence generation on a single chunk."""
    import torch

    model, tokenizer = model_bundle
    prompt = f"summarize: {text}" if "t5" in model_id.lower() else text
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024 if "bart" in model_id.lower() else 512,
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    effective_min = min(min_length, max(12, max_new_tokens // 3))
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_length=effective_min,
            num_beams=3,
            length_penalty=1.5,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def get_llm_secret_status() -> Dict[str, Any]:
    """Check whether OpenAI or Gemini API keys are configured without triggering missing-secrets UI noise."""
    from pathlib import Path

    openai_key = os.environ.get("OPENAI_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")

    try:
        has_local_secrets = (
            Path(".streamlit/secrets.toml").exists()
            or (Path.home() / ".streamlit" / "secrets.toml").exists()
            or os.environ.get("STREAMLIT_SHARING_MODE") is not None
            or os.environ.get("HOME", "") == "/home/appuser"
        )
    except OSError:
        has_local_secrets = False
    if st is not None and has_local_secrets:
        try:
            openai_key = openai_key or st.secrets.get("OPENAI_API_KEY")
            gemini_key = gemini_key or st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass

    if gemini_key:
        return {"available": True, "provider": "gemini", "key": gemini_key}
    if openai_key:
        return {"available": True, "provider": "openai", "key": openai_key}
    return {"available": False, "provider": None, "key": None}


def format_structured_summary(summary_text: str, lang: str = "fr") -> str:
    """Format a summary into a Gemini-style Executive Overview + Key Points bullet list."""
    sentences = split_sentences(summary_text)
    if len(sentences) <= 2:
        return summary_text.strip()

    overview = sentences[0]
    bullets = "\n".join(f"- {s}" for s in sentences[1:])
    if lang == "en":
        return f"**Overview**\n{overview}\n\n**Key Points**\n{bullets}"
    if lang == "ar":
        return f"**نظرة عامة**\n{overview}\n\n**النقاط الرئيسية**\n{bullets}"
    return f"**Synthèse générale**\n{overview}\n\n**Points clés**\n{bullets}"


def _call_llm_api(
    prompt_text: str,
    provider: str,
    api_key: str,
    max_words: int = 220,
    target_language: str = "auto",
) -> str:
    """Call Gemini or OpenAI REST API with optional target output language."""
    import requests

    if target_language == "fr":
        lang_rule = "Write the summary strictly in French, even if the source text is in another language."
    elif target_language == "en":
        lang_rule = "Write the summary strictly in English, even if the source text is in another language."
    elif target_language == "ar":
        lang_rule = "Write the summary strictly in Arabic (العربية), even if the source text is in another language."
    else:
        lang_rule = "Preserve the original language of the source text."

    system_instruction = (
        "You are a precise NLP summarization assistant. "
        f"Summarize the provided text faithfully in at most {max_words} words, structured with a short overview "
        "followed by clear bullet points for the main ideas. "
        f"{lang_rule} Preserve all key facts and numbers without inventing any information."
    )

    if provider == "gemini":
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": f"{system_instruction}\n\nText:\n{prompt_text}"}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512},
        }
        resp = requests.post(url, json=payload, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4o-mini",
            "temperature": 0.2,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt_text},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    raise ValueError(f"Unsupported LLM provider: {provider}")


def run_summarization(
    text: str,
    strategy_id: str,
    *,
    extractive_sentences: Optional[int] = None,
    extractive_ratio: float = 0.3,
    max_new_tokens: int = 160,
    min_length: int = 40,
    enable_map_reduce: bool = True,
    chunk_words: Optional[int] = None,
    overlap_words: int = 50,
    target_language: str = "auto",
    on_progress: ProgressCallback = None,
) -> SummaryResult:
    """Execute a summarization strategy with timing, Map-Reduce chunking, and cross-lingual output."""
    if strategy_id not in AVAILABLE_STRATEGIES:
        return SummaryResult(
            strategy_id=strategy_id,
            strategy_name=strategy_id,
            summary="",
            latency_s=0.0,
            error=f"Stratégie inconnue : {strategy_id}",
        )

    meta = AVAILABLE_STRATEGIES[strategy_id]
    strategy_name = meta["name"]
    cleaned = text.strip()
    if not cleaned:
        return SummaryResult(
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            summary="",
            latency_s=0.0,
            error="Le texte d'entrée est vide.",
        )

    t0 = time.perf_counter()
    warnings: List[str] = []
    source_lang = detect_language(cleaned)

    def _report(frac: float, msg: str) -> None:
        if on_progress is not None:
            on_progress(min(1.0, max(0.0, frac)), msg)

    def _maybe_translate(summary_text: str) -> str:
        if target_language not in {"fr", "en", "ar"} or target_language == source_lang:
            return summary_text
        try:
            _report(0.95, f"Traduction ({source_lang.upper()} → {target_language.upper()})...")
            return _translate_summary(summary_text, source_lang, target_language)
        except Exception as exc:
            warnings.append(
                f"Traduction {source_lang.upper()}→{target_language.upper()} indisponible "
                f"({type(exc).__name__}). Résumé conservé en {source_lang.upper()}."
            )
            return summary_text

    try:
        kind = meta["kind"]

        if kind == "extractive":
            _report(0.2, f"{strategy_name} : vectorisation et classement MMR...")
            if strategy_id == "tfidf":
                summary = summarize_tfidf(cleaned, target_sentences=extractive_sentences, ratio=extractive_ratio)
            else:
                summary = summarize_textrank(cleaned, target_sentences=extractive_sentences, ratio=extractive_ratio)
            summary_raw = summary
            summary = _maybe_translate(summary)
            _report(1.0, f"{strategy_name} terminé.")
            return SummaryResult(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                summary=summary,
                latency_s=round(time.perf_counter() - t0, 3),
                num_chunks=1,
                used_map_reduce=False,
                warnings=warnings,
                metadata={
                    "kind": "extractive",
                    "source_lang": source_lang,
                    "target_lang": target_language,
                    "pre_translation_summary": summary_raw if summary != summary_raw else None,
                },
            )

        effective_chunk_words = chunk_words or meta["default_chunk_words"]
        word_count = len(cleaned.split())
        should_chunk = enable_map_reduce and effective_chunk_words > 0 and word_count > effective_chunk_words
        chunks = (
            chunk_text_with_overlap(cleaned, chunk_words=effective_chunk_words, overlap_words=overlap_words)
            if should_chunk
            else [cleaned]
        )

        if kind == "hf":
            model_id = meta["model_id"]
            _report(0.1, f"Chargement paresseux du modèle {model_id}...")
            model_bundle, device_info = _load_hf_pipeline(model_id)

            if len(chunks) == 1:
                _report(0.5, f"Inférence ({device_info}) sur 1 segment...")
                summary = _generate_hf_text(model_bundle, model_id, chunks[0], max_new_tokens, min_length)
                used_mr = False
            else:
                used_mr = True
                intermediate_summaries: List[str] = []
                for idx, chunk in enumerate(chunks, start=1):
                    frac = 0.15 + 0.65 * (idx / len(chunks))
                    _report(frac, f"Map ({idx}/{len(chunks)}) avec {model_id}...")
                    part = _generate_hf_text(
                        model_bundle,
                        model_id,
                        chunk,
                        max_new_tokens=max(80, max_new_tokens // 2 + 30),
                        min_length=max(20, min_length // 2),
                    )
                    intermediate_summaries.append(part)

                _report(0.88, f"Reduce : consolidation de {len(chunks)} résumés intermédiaires...")
                combined = " ".join(intermediate_summaries)
                summary = _generate_hf_text(model_bundle, model_id, combined, max_new_tokens, min_length)

            summary_raw = summary
            summary = _maybe_translate(summary)
            _report(1.0, f"{strategy_name} terminé.")
            return SummaryResult(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                summary=summary,
                latency_s=round(time.perf_counter() - t0, 3),
                num_chunks=len(chunks),
                used_map_reduce=used_mr,
                warnings=warnings,
                metadata={
                    "kind": "hf",
                    "model_id": model_id,
                    "device": device_info,
                    "source_lang": source_lang,
                    "target_lang": target_language,
                    "pre_translation_summary": summary_raw if summary != summary_raw else None,
                },
            )

        if kind == "llm_api":
            status = get_llm_secret_status()
            if not status["available"]:
                return SummaryResult(
                    strategy_id=strategy_id,
                    strategy_name=strategy_name,
                    summary="",
                    latency_s=round(time.perf_counter() - t0, 3),
                    error=(
                        "Mode Démo actif : aucune clé OPENAI_API_KEY ou GEMINI_API_KEY détectée dans st.secrets. "
                        "Utilisez les modèles extractifs ou Hugging Face locaux sans clé."
                    ),
                    metadata={"kind": "llm_api", "demo_mode": True},
                )

            provider = status["provider"]
            api_key = status["key"]
            if len(chunks) == 1:
                _report(0.5, f"Appel API {provider.upper()}...")
                summary = _call_llm_api(
                    chunks[0], provider, api_key, max_words=max_new_tokens, target_language=target_language
                )
                used_mr = False
            else:
                used_mr = True
                partials: List[str] = []
                for idx, chunk in enumerate(chunks, start=1):
                    _report(0.15 + 0.65 * (idx / len(chunks)), f"Map API {provider.upper()} ({idx}/{len(chunks)})...")
                    partials.append(
                        _call_llm_api(
                            chunk,
                            provider,
                            api_key,
                            max_words=max(90, max_new_tokens // 2),
                            target_language=target_language,
                        )
                    )
                _report(0.9, "Reduce API : synthèse finale...")
                summary = _call_llm_api(
                    "\n\n".join(partials),
                    provider,
                    api_key,
                    max_words=max_new_tokens,
                    target_language=target_language,
                )

            _report(1.0, f"{strategy_name} terminé.")
            return SummaryResult(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                summary=summary,
                latency_s=round(time.perf_counter() - t0, 3),
                num_chunks=len(chunks),
                used_map_reduce=used_mr,
                warnings=warnings,
                metadata={"kind": "llm_api", "provider": provider, "target_lang": target_language},
            )

        return SummaryResult(
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            summary="",
            latency_s=round(time.perf_counter() - t0, 3),
            error=f"Type de stratégie non supporté : {kind}",
        )

    except Exception as exc:
        return SummaryResult(
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            summary="",
            latency_s=round(time.perf_counter() - t0, 3),
            error=f"Erreur lors de l'exécution ({strategy_name}) : {type(exc).__name__}: {exc}",
        )
