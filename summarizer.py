"""Clinical NLP summarizer using NLTK + TF-IDF."""
from __future__ import annotations
import re
from typing import Dict, List

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer


def _ensure_nltk() -> None:
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


_ensure_nltk()

# Domain keyword buckets for section-based extraction
CLINICAL_KEYWORDS: Dict[str, List[str]] = {
    "Diagnosis": [
        "diagnosis", "diagnosed", "impression", "assessment", "condition",
        "disease", "disorder", "syndrome",
    ],
    "Symptoms": [
        "symptom", "complain", "pain", "fever", "cough", "nausea", "vomit",
        "fatigue", "headache", "dizziness", "shortness of breath", "swelling",
    ],
    "Medications": [
        "prescribed", "medication", "drug", "dose", "mg", "tablet", "capsule",
        "injection", "administered", "therapy",
    ],
    "Tests & Findings": [
        "test", "lab", "result", "mri", "ct", "x-ray", "ultrasound", "biopsy",
        "blood", "hemoglobin", "wbc", "rbc", "glucose", "finding", "report",
    ],
    "Recommendations": [
        "recommend", "advised", "follow-up", "follow up", "refer", "should",
        "suggest", "plan", "monitor",
    ],
}


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return text.strip()


def summarize_tfidf(text: str, num_sentences: int = 5) -> str:
    text = clean_text(text)
    if not text:
        return ""
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    stop_words = set(stopwords.words("english"))
    vectorizer = TfidfVectorizer(stop_words=list(stop_words))
    tfidf_matrix = vectorizer.fit_transform(sentences)
    scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()

    top_idx = np.argsort(scores)[-num_sentences:]
    top_idx = sorted(top_idx)
    return " ".join(sentences[i] for i in top_idx)


def extract_keywords(text: str, top_n: int = 15) -> List[str]:
    text = clean_text(text).lower()
    if not text:
        return []
    stop_words = set(stopwords.words("english"))
    tokens = [
        w for w in word_tokenize(text)
        if w.isalpha() and w not in stop_words and len(w) > 2
    ]
    if not tokens:
        return []
    vectorizer = TfidfVectorizer(stop_words=list(stop_words))
    matrix = vectorizer.fit_transform([" ".join(tokens)])
    scores = matrix.toarray()[0]
    features = vectorizer.get_feature_names_out()
    ranked = sorted(zip(features, scores), key=lambda x: x[1], reverse=True)
    return [w for w, _ in ranked[:top_n]]


def extract_sections(text: str) -> Dict[str, List[str]]:
    """Pull sentences relevant to each clinical bucket."""
    sentences = sent_tokenize(clean_text(text))
    sections: Dict[str, List[str]] = {k: [] for k in CLINICAL_KEYWORDS}
    for sent in sentences:
        low = sent.lower()
        for section, keywords in CLINICAL_KEYWORDS.items():
            if any(k in low for k in keywords):
                sections[section].append(sent.strip())
                break
    return sections


def build_report(original_text: str, num_sentences: int = 5) -> Dict[str, object]:
    return {
        "summary": summarize_tfidf(original_text, num_sentences=num_sentences),
        "keywords": extract_keywords(original_text),
        "sections": extract_sections(original_text),
        "stats": {
            "characters": len(original_text),
            "words": len(original_text.split()),
            "sentences": len(sent_tokenize(clean_text(original_text))) if original_text else 0,
        },
    }
