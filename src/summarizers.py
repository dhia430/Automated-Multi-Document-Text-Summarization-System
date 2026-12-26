"""Summarization engines: Extractive (TF-IDF, TextRank), Hugging Face, LLM API, and Map-Reduce."""

from __future__ import annotations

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


def _cache_resource(func: Callable[..., Any]) -> Callable[..., Any]:
    """Use st.cache_resource when running inside Streamlit, otherwise pass through."""
    if st is not None and hasattr(st, "cache_resource"):
        return st.cache_resource(show_spinner=False)(func)
    return func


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


# Minimal bilingual (FR + EN) stopwords for extractive scoring
STOPWORDS_FR_EN = {
    # French
    "alors", "au", "aucuns", "aussi", "autre", "avant", "avec", "avoir", "bon", "car",
    "ce", "cela", "ces", "ceux", "chaque", "ci", "comme", "comment", "dans", "de",
    "des", "du", "dedans", "dehors", "depuis", "deux", "devrait", "doit", "donc",
    "dos", "droite", "début", "elle", "elles", "en", "encore", "essai", "est", "et",
    "eu", "fait", "faites", "fois", "font", "force", "haut", "hors", "ici", "il",
    "ils", "je", "juste", "la", "le", "les", "leur", "là", "ma", "maintenant",
    "mais", "mes", "mine", "moins", "mon", "mot", "même", "ni", "nommés", "notre",
    "nous", "nouveaux", "ou", "où", "par", "parce", "parole", "pas", "personnes",
    "peut", "peu", "pièce", "plupart", "pour", "pourquoi", "quand", "que", "quel",
    "quelle", "quelles", "quels", "qui", "sa", "sans", "ses", "seulement", "si",
    "sien", "son", "sont", "sous", "soyez", "sujet", "sur", "ta", "tandis", "tellement",
    "tels", "tes", "ton", "tous", "tout", "trop", "très", "tu", "un", "une", "valeur",
    "voie", "voient", "vont", "votre", "vous", "vu", "ça", "étaient", "état", "étions",
    "été", "être",
    # English
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can",
    "could", "did", "do", "does", "doing", "done", "for", "from", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "no",
    "nor", "not", "of", "on", "once", "only", "or", "other", "our", "ours", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours",
}


AVAILABLE_STRATEGIES: Dict[str, Dict[str, Any]] = {
    "tfidf": {
        "name": "TF-IDF Extractif (scikit-learn)",
        "kind": "extractive",
        "description": "Sélectionne les phrases les plus informatives selon leur score TF-IDF moyen.",
        "default_chunk_words": 0,
    },
    "textrank": {
        "name": "TextRank Extractif (NetworkX)",
        "kind": "extractive",
        "description": "Construit un graphe de similarité cosinus entre phrases et applique PageRank.",
        "default_chunk_words": 0,
    },
    "distilbart": {
        "name": "DistilBART (sshleifer/distilbart-cnn-12-6)",
        "kind": "hf",
        "model_id": "sshleifer/distilbart-cnn-12-6",
        "description": "Modèle génératif léger et rapide, adapté au déploiement CPU/Cloud.",
        "default_chunk_words": 380,
    },
    "bart": {
        "name": "BART Large CNN (facebook/bart-large-cnn)",
        "kind": "hf",
        "model_id": "facebook/bart-large-cnn",
        "description": "Modèle génératif de référence pour le résumé d'articles et actualités.",
        "default_chunk_words": 380,
    },
    "flan_t5": {
        "name": "FLAN-T5 Base (google/flan-t5-base)",
        "kind": "hf",
        "model_id": "google/flan-t5-base",
        "description": "Modèle seq2seq instruit, polyvalent pour textes techniques et multilingues.",
        "default_chunk_words": 280,
    },
    "llm_api": {
        "name": "LLM API (Gemini / OpenAI via st.secrets)",
        "kind": "llm_api",
        "description": "Résumé abstractive haute qualité via API externe si une clé est configurée.",
        "default_chunk_words": 1800,
    },
}


def split_sentences(text: str) -> List[str]:
    """Split text into clean sentences without requiring external NLTK downloads."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    # Split on sentence-ending punctuation followed by whitespace and uppercase/quote/digit
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9\"'«(])", cleaned)
    sentences = [s.strip() for s in parts if s.strip()]
    return sentences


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

        # Step backwards from idx to build overlap for the next chunk
        overlap_len = 0
        next_start = idx
        while next_start > start_idx + 1 and overlap_len < overlap_words:
            next_start -= 1
            overlap_len += len(sentences[next_start].split())

        # Guarantee forward progress even on a single huge sentence
        start_idx = max(start_idx + 1, next_start)

    return chunks


def _select_sentence_count(total_sentences: int, target_sentences: Optional[int], ratio: float) -> int:
    if total_sentences <= 1:
        return total_sentences
    if target_sentences is not None and target_sentences > 0:
        return min(total_sentences, target_sentences)
    return max(1, min(total_sentences, int(round(total_sentences * ratio))))


def summarize_tfidf(
    text: str,
    target_sentences: Optional[int] = None,
    ratio: float = 0.3,
) -> str:
    """Extractive summarization by ranking sentences with TF-IDF scores."""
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
        # Fallback if vocabulary is empty after stopword filtering
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(sentences)

    # Mean TF-IDF weight per sentence (normalized by non-zero terms + slight length smoothing)
    scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()
    norms = np.maximum(1.0, np.sqrt([len(s.split()) for s in sentences]))
    scores = scores / norms

    top_indices = sorted(np.argsort(scores)[-k:].tolist())
    return " ".join(sentences[i] for i in top_indices)


def summarize_textrank(
    text: str,
    target_sentences: Optional[int] = None,
    ratio: float = 0.3,
) -> str:
    """Extractive summarization using cosine-similarity graph and NetworkX PageRank."""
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
    np.fill_diagonal(sim_matrix, 0.0)

    graph = nx.from_numpy_array(sim_matrix)
    try:
        scores = nx.pagerank(graph, max_iter=200, tol=1e-6)
    except nx.PowerIterationFailedConvergence:
        scores = {i: float(sim_matrix[i].sum()) for i in range(len(sentences))}

    ranked_indices = sorted(scores, key=lambda idx: scores[idx], reverse=True)[:k]
    top_indices = sorted(ranked_indices)
    return " ".join(sentences[i] for i in top_indices)


@_cache_resource
def _load_hf_pipeline(model_id: str) -> Tuple[Any, str]:
    """Lazily load a Hugging Face summarization/seq2seq model with device_map or CPU fallback."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    has_cuda = torch.cuda.is_available()
    device_info = "cpu"

    if has_cuda:
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            device_info = "cuda (device_map=auto)"
            return (model, tokenizer), device_info
        except Exception:
            # Fallback cleanly to standard CUDA or CPU
            pass

    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    if has_cuda:
        model = model.to("cuda")
        device_info = "cuda"
    else:
        model = model.to("cpu")
        device_info = "cpu"
    model.eval()
    return (model, tokenizer), device_info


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
            num_beams=4,
            length_penalty=1.5,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def get_llm_secret_status() -> Dict[str, Any]:
    """Check whether OpenAI or Gemini API keys are configured in st.secrets or env."""
    openai_key = None
    gemini_key = None

    if st is not None:
        try:
            openai_key = st.secrets.get("OPENAI_API_KEY")
            gemini_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass

    openai_key = openai_key or os.environ.get("OPENAI_API_KEY")
    gemini_key = gemini_key or os.environ.get("GEMINI_API_KEY")

    if gemini_key:
        return {"available": True, "provider": "gemini", "key": gemini_key}
    if openai_key:
        return {"available": True, "provider": "openai", "key": openai_key}
    return {"available": False, "provider": None, "key": None}


def _call_llm_api(prompt_text: str, provider: str, api_key: str, max_words: int = 160) -> str:
    """Call Gemini or OpenAI REST API using requests (no extra heavy SDK required)."""
    import requests

    system_instruction = (
        "You are a precise NLP summarization assistant. "
        f"Summarize the provided text faithfully in at most {max_words} words, "
        "preserving the original language (French or English) and all key facts/numbers "
        "without inventing any information."
    )

    if provider == "gemini":
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={api_key}"
        )
        payload = {
            "contents": [
                {"parts": [{"text": f"{system_instruction}\n\nTexte:\n{prompt_text}"}]}
            ],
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
    on_progress: ProgressCallback = None,
) -> SummaryResult:
    """Execute a summarization strategy with timing, Map-Reduce chunking, and error handling."""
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

    def _report(frac: float, msg: str) -> None:
        if on_progress is not None:
            on_progress(min(1.0, max(0.0, frac)), msg)

    try:
        kind = meta["kind"]

        if kind == "extractive":
            _report(0.2, f"{strategy_name} : vectorisation et classement des phrases...")
            if strategy_id == "tfidf":
                summary = summarize_tfidf(cleaned, target_sentences=extractive_sentences, ratio=extractive_ratio)
            else:
                summary = summarize_textrank(cleaned, target_sentences=extractive_sentences, ratio=extractive_ratio)
            _report(1.0, f"{strategy_name} terminé.")
            return SummaryResult(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                summary=summary,
                latency_s=round(time.perf_counter() - t0, 3),
                num_chunks=1,
                used_map_reduce=False,
                warnings=warnings,
                metadata={"kind": "extractive"},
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

                _report(0.9, f"Reduce : consolidation de {len(chunks)} résumés intermédiaires...")
                combined = " ".join(intermediate_summaries)
                summary = _generate_hf_text(model_bundle, model_id, combined, max_new_tokens, min_length)

            _report(1.0, f"{strategy_name} terminé.")
            return SummaryResult(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                summary=summary,
                latency_s=round(time.perf_counter() - t0, 3),
                num_chunks=len(chunks),
                used_map_reduce=used_mr,
                warnings=warnings,
                metadata={"kind": "hf", "model_id": model_id, "device": device_info},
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
                summary = _call_llm_api(chunks[0], provider, api_key, max_words=max_new_tokens)
                used_mr = False
            else:
                used_mr = True
                partials: List[str] = []
                for idx, chunk in enumerate(chunks, start=1):
                    _report(0.15 + 0.65 * (idx / len(chunks)), f"Map API {provider.upper()} ({idx}/{len(chunks)})...")
                    partials.append(_call_llm_api(chunk, provider, api_key, max_words=max(90, max_new_tokens // 2)))
                _report(0.9, "Reduce API : synthèse finale...")
                summary = _call_llm_api("\n\n".join(partials), provider, api_key, max_words=max_new_tokens)

            _report(1.0, f"{strategy_name} terminé.")
            return SummaryResult(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                summary=summary,
                latency_s=round(time.perf_counter() - t0, 3),
                num_chunks=len(chunks),
                used_map_reduce=used_mr,
                warnings=warnings,
                metadata={"kind": "llm_api", "provider": provider},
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
