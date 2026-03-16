"""
Text Analysis Utilities
========================

NLP helper functions for text quality assessment,
pattern detection, and content validation.

Author: Shubham Sunder Kadam
"""

import re
import string
from typing import Dict, List, Tuple, Optional
from collections import Counter


# Common English stop words (subset)
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "but", "or",
    "not", "no", "this", "that", "these", "those", "it", "its", "i", "me",
    "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "what", "which", "who", "whom", "when",
    "where", "why", "how", "all", "each", "every", "both", "few",
    "more", "most", "other", "some", "such", "only", "own", "same",
    "so", "than", "too", "very",
}


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    if lowercase:
        text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    return tokens


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove common English stop words."""
    return [t for t in tokens if t.lower() not in STOP_WORDS]


def type_token_ratio(tokens: List[str]) -> float:
    """Compute vocabulary diversity (unique / total tokens)."""
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def detect_language_heuristic(text: str) -> str:
    """Simple heuristic language detection based on character patterns."""
    # Check for CJK characters
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7a3]", text):
        return "ko"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    if re.search(r"[\u0600-\u06ff]", text):
        return "ar"
    if re.search(r"[\u0400-\u04ff]", text):
        return "ru"
    return "en"


def count_grammar_issues(text: str) -> Dict[str, int]:
    """
    Heuristic grammar issue detection.
    Not a replacement for a full grammar checker, but useful for quick scoring.
    """
    issues = {
        "double_spaces": len(re.findall(r"  +", text)),
        "missing_space_after_punct": len(re.findall(r"[.!?,;:][A-Za-z]", text)),
        "lowercase_sentence_start": 0,
        "missing_final_punct": 0,
        "repeated_punctuation": len(re.findall(r"[.!?]{2,}", text)),
        "all_caps_words": len(re.findall(r"\b[A-Z]{4,}\b", text)),
    }

    # Check sentence starts
    sentences = re.split(r"[.!?]+\s+", text)
    for s in sentences:
        s = s.strip()
        if s and s[0].islower():
            issues["lowercase_sentence_start"] += 1

    # Check final punctuation
    stripped = text.strip()
    if stripped and stripped[-1] not in ".!?":
        issues["missing_final_punct"] = 1

    return issues


def extract_patterns(text: str) -> Dict[str, List[str]]:
    """Extract common patterns from text (emails, URLs, phones, dates)."""
    return {
        "emails": re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text),
        "urls": re.findall(r"https?://\S+", text),
        "phones": re.findall(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", text),
        "dates": re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text),
        "numbers": re.findall(r"\b\d+\.?\d*\b", text),
    }


def text_complexity_score(text: str) -> float:
    """
    Compute a normalized text complexity score [0, 1].
    
    Combines vocabulary diversity, sentence structure,
    and average word length into a single metric.
    """
    tokens = tokenize(text)
    if not tokens:
        return 0.0

    # Vocabulary diversity (type-token ratio)
    ttr = type_token_ratio(tokens)

    # Average word length (longer words = more complex)
    avg_len = sum(len(t) for t in tokens) / len(tokens)
    len_score = min(avg_len / 8.0, 1.0)  # Normalize: 8+ chars = max

    # Sentence count diversity
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sent_lengths = [len(s.split()) for s in sentences]
    if len(sent_lengths) > 1:
        sent_var = min(np.std(sent_lengths) / 5.0, 1.0) if sent_lengths else 0
    else:
        sent_var = 0.0

    # Content words ratio (non-stopwords)
    content = remove_stopwords(tokens)
    content_ratio = len(content) / max(len(tokens), 1)

    # Weighted combination
    score = (0.3 * ttr + 0.2 * len_score + 0.2 * sent_var + 0.3 * content_ratio)
    return min(max(score, 0.0), 1.0)


def compute_ngrams(tokens: List[str], n: int = 2) -> Counter:
    """Compute n-gram frequency distribution."""
    ngrams = zip(*[tokens[i:] for i in range(n)])
    return Counter(ngrams)


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """Compute Jaccard similarity between two sets."""
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / max(union, 1)


def is_boilerplate(text: str, min_unique_ratio: float = 0.3) -> bool:
    """Detect if text is likely boilerplate/template content."""
    tokens = tokenize(text)
    if len(tokens) < 5:
        return False
    ttr = type_token_ratio(tokens)
    return ttr < min_unique_ratio


# Late import for optional numpy dependency
try:
    import numpy as np
except ImportError:
    np = None
