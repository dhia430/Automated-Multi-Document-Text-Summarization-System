"""Structured user feedback persistence with abstract local + remote backends."""

from __future__ import annotations

import csv
import json
import os
import smtplib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None


@dataclass
class FeedbackEntry:
    """Structured human evaluation record."""

    strategy_id: str
    strategy_name: str
    overall_stars: int
    faithfulness_rating: int
    concision_rating: int
    fluency_rating: int
    hallucination_detected: bool
    comment: str = ""
    source_words: int = 0
    summary_words: int = 0
    document_label: str = "custom"
    timestamp_utc: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp_utc:
            self.timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FeedbackBackend(ABC):
    """Abstract interface for feedback persistence."""

    name: str = "base"

    @abstractmethod
    def save(self, entry: FeedbackEntry) -> Tuple[bool, str]:
        """Persist a feedback entry and return (success, status_message)."""

    def load_all(self) -> List[Dict[str, Any]]:
        """Return stored feedback entries if supported by the backend."""
        return []


class LocalCSVJSONLBackend(FeedbackBackend):
    """Local dev persistence writing both JSONL and CSV files."""

    name = "local_csv_jsonl"

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.jsonl_path = self.data_dir / "feedback.jsonl"
        self.csv_path = self.data_dir / "feedback.csv"

    def save(self, entry: FeedbackEntry) -> Tuple[bool, str]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        record = entry.to_dict()

        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(record.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

        return True, f"Enregistré localement ({self.jsonl_path.as_posix()} & {self.csv_path.as_posix()})"

    def load_all(self) -> List[Dict[str, Any]]:
        if not self.jsonl_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows


class WebhookFeedbackBackend(FeedbackBackend):
    """Remote HTTP Webhook connector (e.g., Formspree, Web3Forms, n8n, Make)."""

    name = "webhook"

    def __init__(self, webhook_url: str, timeout_s: float = 10.0) -> None:
        self.webhook_url = webhook_url
        self.timeout_s = timeout_s

    def save(self, entry: FeedbackEntry) -> Tuple[bool, str]:
        import requests

        resp = requests.post(self.webhook_url, json=entry.to_dict(), timeout=self.timeout_s)
        resp.raise_for_status()
        return True, "Transmis au connecteur Webhook distant"


class EmailFeedbackBackend(FeedbackBackend):
    """Send each feedback & star rating directly to the owner's email via SMTP (st.secrets)."""

    name = "email_smtp"

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_password: str,
        recipient_email: str,
    ) -> None:
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.recipient_email = recipient_email

    def save(self, entry: FeedbackEntry) -> Tuple[bool, str]:
        stars_visual = "★" * entry.overall_stars + "☆" * (5 - entry.overall_stars)
        msg = EmailMessage()
        msg["Subject"] = f"[Summarizer Feedback] {stars_visual} ({entry.overall_stars}/5) - {entry.strategy_name}"
        msg["From"] = self.smtp_user
        msg["To"] = self.recipient_email
        msg.set_content(
            "\n".join(
                [
                    f"Date (UTC): {entry.timestamp_utc}",
                    f"Overall Rating: {stars_visual} ({entry.overall_stars}/5)",
                    f"Strategy: {entry.strategy_name} ({entry.strategy_id})",
                    f"Faithfulness: {entry.faithfulness_rating}/5",
                    f"Concision: {entry.concision_rating}/5",
                    f"Fluency: {entry.fluency_rating}/5",
                    f"Hallucination reported: {'Yes' if entry.hallucination_detected else 'No'}",
                    f"Document: {entry.document_label} ({entry.source_words} -> {entry.summary_words} words)",
                    "",
                    "User Comment:",
                    entry.comment or "(No comment)",
                ]
            )
        )

        if self.smtp_port == 465:
            with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=15) as server:
                server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)

        return True, f"Email envoyé à {self.recipient_email}"


class HuggingFaceDatasetBackend(FeedbackBackend):
    """Optional Hugging Face Datasets Hub connector for Streamlit Cloud persistence."""

    name = "hf_dataset"

    def __init__(self, token: str, repo_id: str, local_jsonl: Path) -> None:
        self.token = token
        self.repo_id = repo_id
        self.local_jsonl = local_jsonl

    def save(self, entry: FeedbackEntry) -> Tuple[bool, str]:
        from huggingface_hub import HfApi

        if not self.local_jsonl.exists():
            return False, "Fichier JSONL local introuvable pour sync HF Hub"

        api = HfApi(token=self.token)
        api.upload_file(
            path_or_fileobj=str(self.local_jsonl),
            path_in_repo="feedback.jsonl",
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message=f"Add feedback {entry.timestamp_utc}",
        )
        return True, f"Synchronisé sur Hugging Face Dataset ({self.repo_id})"


class CompositeFeedbackBackend(FeedbackBackend):
    """Saves locally first, then forwards to any configured remote connectors."""

    name = "composite"

    def __init__(self, local_backend: LocalCSVJSONLBackend, remote_backends: List[FeedbackBackend]) -> None:
        self.local_backend = local_backend
        self.remote_backends = remote_backends

    def save(self, entry: FeedbackEntry) -> Tuple[bool, str]:
        ok_local, local_msg = self.local_backend.save(entry)
        messages = [local_msg]
        all_ok = ok_local

        for backend in self.remote_backends:
            try:
                ok_remote, remote_msg = backend.save(entry)
                messages.append(remote_msg)
                all_ok = all_ok and ok_remote
            except Exception as exc:
                messages.append(f"Échec connecteur {backend.name}: {type(exc).__name__}: {exc}")

        return all_ok, " | ".join(messages)

    def load_all(self) -> List[Dict[str, Any]]:
        return self.local_backend.load_all()


def _get_secret(key: str) -> Optional[str]:
    val = os.environ.get(key)
    if val:
        return val
    try:
        has_secrets = (
            Path(".streamlit/secrets.toml").exists()
            or (Path.home() / ".streamlit" / "secrets.toml").exists()
            or os.environ.get("STREAMLIT_SHARING_MODE") is not None
            or os.environ.get("HOME", "") == "/home/appuser"
        )
    except OSError:
        has_secrets = False
    if st is not None and has_secrets:
        try:
            val = st.secrets.get(key)
        except Exception:
            val = None
    return val


def get_feedback_backend(data_dir: str | Path = "data") -> CompositeFeedbackBackend:
    """Build the active feedback backend from environment / st.secrets."""
    local_backend = LocalCSVJSONLBackend(data_dir=data_dir)
    remotes: List[FeedbackBackend] = []

    webhook_url = _get_secret("FEEDBACK_WEBHOOK_URL")
    if webhook_url:
        remotes.append(WebhookFeedbackBackend(webhook_url))

    smtp_user = _get_secret("SMTP_USER")
    smtp_password = _get_secret("SMTP_PASSWORD")
    if smtp_user and smtp_password:
        smtp_host = _get_secret("SMTP_HOST") or "smtp.gmail.com"
        smtp_port = int(_get_secret("SMTP_PORT") or "587")
        recipient = _get_secret("FEEDBACK_EMAIL_TO") or "dhia3gdara@gmail.com"
        remotes.append(EmailFeedbackBackend(smtp_host, smtp_port, smtp_user, smtp_password, recipient))

    hf_token = _get_secret("HF_TOKEN")
    hf_repo = _get_secret("HF_FEEDBACK_REPO")
    if hf_token and hf_repo:
        remotes.append(HuggingFaceDatasetBackend(hf_token, hf_repo, local_backend.jsonl_path))

    return CompositeFeedbackBackend(local_backend, remotes)


def compute_rating_summary(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Google Play-style aggregated star ratings without exposing private comments."""
    distribution = {5: 0, 4: 0, 3: 0, 2: 0, 1: 0}
    stars_list: List[int] = []

    for row in entries:
        raw = row.get("overall_stars")
        if raw is None:
            # Backward compatibility for older entries without overall_stars
            ratings = [
                int(row.get("faithfulness_rating", 4)),
                int(row.get("concision_rating", 4)),
                int(row.get("fluency_rating", 4)),
            ]
            raw = round(sum(ratings) / len(ratings))
        star = max(1, min(5, int(raw)))
        distribution[star] += 1
        stars_list.append(star)

    total = len(stars_list)
    avg = round(sum(stars_list) / total, 1) if total > 0 else 0.0
    return {
        "total_reviews": total,
        "average_stars": avg,
        "distribution": distribution,
    }
