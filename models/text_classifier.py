"""
Text Quality Classifier — Ensemble NLP Model
=============================================

Multi-signal approach combining:
  - TF-IDF vectorization with n-gram features
  - Readability indices (Flesch-Kincaid, Gunning Fog, Coleman-Liau)
  - Grammar & spelling error density
  - Structural completeness heuristics
  - Weighted ensemble of XGBoost + Random Forest + Logistic Regression

Author: Shubham Sunder Kadam
"""

import re
import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
import joblib

logger = logging.getLogger(__name__)


@dataclass
class TextQualityResult:
    """Container for text quality assessment results."""
    scores: np.ndarray              # Per-text quality scores [0, 1]
    grades: List[str]               # Letter grades (A/B/C/D/F)
    feature_breakdown: pd.DataFrame # Feature-level scores per text
    low_quality_indices: List[int]  # Indices of low-quality texts
    summary: Dict


class ReadabilityAnalyzer:
    """Compute readability metrics for text passages."""

    @staticmethod
    def syllable_count(word: str) -> int:
        word = word.lower().strip()
        if len(word) <= 3:
            return 1
        word = re.sub(r"(es|ed)$", "", word)
        vowels = "aeiouy"
        count = 0
        prev_vowel = False
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_vowel:
                count += 1
            prev_vowel = is_vowel
        return max(count, 1)

    @classmethod
    def analyze(cls, text: str) -> Dict[str, float]:
        """Compute multiple readability indices."""
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        words = re.findall(r"\b[a-zA-Z]+\b", text)

        if not words or not sentences:
            return {
                "flesch_kincaid": 0.0,
                "gunning_fog": 0.0,
                "coleman_liau": 0.0,
                "avg_sentence_length": 0.0,
                "avg_word_length": 0.0,
            }

        n_sentences = len(sentences)
        n_words = len(words)
        n_syllables = sum(cls.syllable_count(w) for w in words)
        n_complex = sum(1 for w in words if cls.syllable_count(w) >= 3)

        avg_sent_len = n_words / max(n_sentences, 1)
        avg_syl_per_word = n_syllables / max(n_words, 1)

        # Flesch-Kincaid Grade Level
        fk = 0.39 * avg_sent_len + 11.8 * avg_syl_per_word - 15.59

        # Gunning Fog Index
        fog = 0.4 * (avg_sent_len + 100 * (n_complex / max(n_words, 1)))

        # Coleman-Liau Index
        chars = sum(len(w) for w in words)
        L = (chars / max(n_words, 1)) * 100  # avg chars per 100 words
        S = (n_sentences / max(n_words, 1)) * 100  # avg sentences per 100 words
        cli = 0.0588 * L - 0.296 * S - 15.8

        return {
            "flesch_kincaid": max(0, fk),
            "gunning_fog": max(0, fog),
            "coleman_liau": max(0, cli),
            "avg_sentence_length": avg_sent_len,
            "avg_word_length": np.mean([len(w) for w in words]),
        }


class TextFeatureExtractor:
    """Extract quality-relevant features from text."""

    def __init__(self, max_features: int = 10000, ngram_range: Tuple = (1, 2)):
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words="english",
            sublinear_tf=True,
        )
        self.readability = ReadabilityAnalyzer()
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _structural_features(self, text: str) -> Dict[str, float]:
        """Extract structural quality signals from text."""
        words = re.findall(r"\b\w+\b", text)
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        
        # Word diversity (type-token ratio)
        unique_words = set(w.lower() for w in words)
        ttr = len(unique_words) / max(len(words), 1)

        # Capitalization quality
        cap_errors = sum(
            1 for s in sentences if s and s[0].islower()
        ) / max(len(sentences), 1)

        # Punctuation density
        punct_count = len(re.findall(r"[,;:\"'\-\(\)]", text))
        punct_density = punct_count / max(len(words), 1)

        # Repeated words ratio
        word_counts = Counter(w.lower() for w in words)
        repeated = sum(1 for c in word_counts.values() if c > 2)
        repeat_ratio = repeated / max(len(unique_words), 1)

        # Whitespace/formatting issues
        extra_spaces = len(re.findall(r"  +", text))
        
        # Completeness signals
        has_proper_ending = bool(re.search(r"[.!?]$", text.strip()))
        
        return {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "type_token_ratio": ttr,
            "capitalization_error_rate": cap_errors,
            "punctuation_density": punct_density,
            "repeated_word_ratio": repeat_ratio,
            "extra_spaces": extra_spaces,
            "has_proper_ending": float(has_proper_ending),
            "avg_word_frequency": np.mean(list(word_counts.values())) if word_counts else 0,
            "char_count": len(text),
        }

    def extract(self, texts: List[str]) -> np.ndarray:
        """Extract full feature matrix from texts."""
        # Structural + readability features
        manual_features = []
        for text in texts:
            struct = self._structural_features(text)
            readab = self.readability.analyze(text)
            combined = {**struct, **readab}
            manual_features.append(combined)

        manual_df = pd.DataFrame(manual_features)
        manual_array = manual_df.values.astype(np.float32)

        # TF-IDF features
        if self.is_fitted:
            tfidf_matrix = self.tfidf.transform(texts).toarray()
            manual_scaled = self.scaler.transform(manual_array)
        else:
            tfidf_matrix = self.tfidf.fit_transform(texts).toarray()
            manual_scaled = self.scaler.fit_transform(manual_array)
            self.is_fitted = True

        return np.hstack([manual_scaled, tfidf_matrix]), manual_df

    def feature_names(self) -> List[str]:
        manual = [
            "word_count", "sentence_count", "type_token_ratio",
            "capitalization_error_rate", "punctuation_density",
            "repeated_word_ratio", "extra_spaces", "has_proper_ending",
            "avg_word_frequency", "char_count",
            "flesch_kincaid", "gunning_fog", "coleman_liau",
            "avg_sentence_length", "avg_word_length",
        ]
        tfidf_names = (
            self.tfidf.get_feature_names_out().tolist()
            if self.is_fitted else []
        )
        return manual + tfidf_names


class TextQualityClassifier:
    """
    Ensemble text quality classifier.
    
    Combines three models with configurable weights:
      1. Gradient Boosting (captures non-linear quality patterns)
      2. Random Forest (robust to noise, feature importance)
      3. Logistic Regression (calibrated probabilities)
    
    Usage:
        >>> clf = TextQualityClassifier()
        >>> clf.fit(train_texts, train_labels)  # 1=good, 0=poor
        >>> result = clf.assess(new_texts)
        >>> print(result.summary)
    """

    GRADE_THRESHOLDS = {
        "A": 0.9, "B": 0.75, "C": 0.6, "D": 0.4, "F": 0.0,
    }

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: Tuple = (1, 2),
        ensemble_weights: Optional[List[float]] = None,
        quality_threshold: float = 0.6,
    ):
        self.feature_extractor = TextFeatureExtractor(max_features, ngram_range)
        self.ensemble_weights = ensemble_weights or [0.4, 0.35, 0.25]
        self.quality_threshold = quality_threshold

        self.models = [
            ("gradient_boosting", GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                subsample=0.8, random_state=42
            )),
            ("random_forest", RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=5,
                random_state=42, n_jobs=-1
            )),
            ("logistic_regression", LogisticRegression(
                C=1.0, max_iter=1000, random_state=42
            )),
        ]
        self.is_fitted = False

    def fit(
        self,
        texts: List[str],
        labels: np.ndarray,
        verbose: bool = True,
    ) -> Dict:
        """
        Train the ensemble on labeled text data.
        
        Args:
            texts: List of text strings
            labels: Binary labels (1=good quality, 0=poor quality)
            verbose: Print training metrics
        """
        logger.info(f"Training text quality classifier on {len(texts)} samples...")
        X, _ = self.feature_extractor.extract(texts)
        labels = np.asarray(labels)

        cv_scores = {}
        for name, model in self.models:
            model.fit(X, labels)
            scores = cross_val_score(model, X, labels, cv=5, scoring="f1")
            cv_scores[name] = {
                "mean_f1": float(scores.mean()),
                "std_f1": float(scores.std()),
            }
            if verbose:
                logger.info(f"  {name}: F1 = {scores.mean():.4f} ± {scores.std():.4f}")

        self.is_fitted = True
        return cv_scores

    def _ensemble_predict(self, X: np.ndarray) -> np.ndarray:
        """Get weighted ensemble probability scores."""
        probas = np.zeros(len(X))
        for (name, model), weight in zip(self.models, self.ensemble_weights):
            proba = model.predict_proba(X)[:, 1]
            probas += weight * proba
        return probas

    def _assign_grade(self, score: float) -> str:
        for grade, threshold in self.GRADE_THRESHOLDS.items():
            if score >= threshold:
                return grade
        return "F"

    def assess(self, texts: List[str]) -> TextQualityResult:
        """
        Assess text quality for a list of texts.
        
        Returns:
            TextQualityResult with scores, grades, and feature breakdowns
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")

        X, feature_df = self.feature_extractor.extract(texts)
        scores = self._ensemble_predict(X)
        grades = [self._assign_grade(s) for s in scores]
        low_quality = [i for i, s in enumerate(scores) if s < self.quality_threshold]

        summary = {
            "n_texts": len(texts),
            "mean_score": float(scores.mean()),
            "median_score": float(np.median(scores)),
            "low_quality_count": len(low_quality),
            "low_quality_rate": len(low_quality) / max(len(texts), 1),
            "grade_distribution": dict(Counter(grades)),
        }

        return TextQualityResult(
            scores=scores,
            grades=grades,
            feature_breakdown=feature_df,
            low_quality_indices=low_quality,
            summary=summary,
        )

    def assess_unsupervised(self, texts: List[str]) -> TextQualityResult:
        """
        Assess text quality WITHOUT labeled training data.
        
        Uses heuristic scoring based on structural features, readability,
        and statistical outlier detection. Useful when no labels are available.
        """
        _, feature_df = self.feature_extractor.extract(texts) if self.feature_extractor.is_fitted else (None, None)
        
        if feature_df is None:
            # Extract features without TF-IDF
            manual_features = []
            readability = ReadabilityAnalyzer()
            extractor = TextFeatureExtractor()
            for text in texts:
                struct = extractor._structural_features(text)
                readab = readability.analyze(text)
                manual_features.append({**struct, **readab})
            feature_df = pd.DataFrame(manual_features)

        # Heuristic quality scoring
        scores = np.zeros(len(texts))
        
        # Word count score (longer is generally better, diminishing returns)
        wc = feature_df["word_count"].values
        scores += 0.2 * np.clip(wc / 100, 0, 1)
        
        # Type-token ratio (vocabulary diversity)
        scores += 0.2 * feature_df["type_token_ratio"].values
        
        # Proper ending
        scores += 0.1 * feature_df["has_proper_ending"].values
        
        # Low capitalization errors
        scores += 0.15 * (1 - np.clip(feature_df["capitalization_error_rate"].values, 0, 1))
        
        # Readability (moderate is best — not too simple, not too complex)
        fk = feature_df["flesch_kincaid"].values
        readability_score = 1 - np.abs(fk - 10) / 20  # Peak at grade 10
        scores += 0.15 * np.clip(readability_score, 0, 1)
        
        # Sentence count (having multiple sentences)
        sc = feature_df["sentence_count"].values
        scores += 0.1 * np.clip(sc / 5, 0, 1)
        
        # Low repetition
        scores += 0.1 * (1 - np.clip(feature_df["repeated_word_ratio"].values, 0, 1))

        scores = np.clip(scores, 0, 1)
        grades = [self._assign_grade(s) for s in scores]
        low_quality = [i for i, s in enumerate(scores) if s < self.quality_threshold]

        return TextQualityResult(
            scores=scores,
            grades=grades,
            feature_breakdown=feature_df,
            low_quality_indices=low_quality,
            summary={
                "n_texts": len(texts),
                "mean_score": float(scores.mean()),
                "median_score": float(np.median(scores)),
                "low_quality_count": len(low_quality),
                "low_quality_rate": len(low_quality) / max(len(texts), 1),
                "grade_distribution": dict(Counter(grades)),
                "mode": "unsupervised",
            },
        )

    def save(self, path: str):
        """Save classifier to disk."""
        joblib.dump({
            "models": self.models,
            "feature_extractor": self.feature_extractor,
            "ensemble_weights": self.ensemble_weights,
            "quality_threshold": self.quality_threshold,
        }, path)

    @classmethod
    def load(cls, path: str) -> "TextQualityClassifier":
        """Load saved classifier."""
        data = joblib.load(path)
        clf = cls(ensemble_weights=data["ensemble_weights"])
        clf.models = data["models"]
        clf.feature_extractor = data["feature_extractor"]
        clf.quality_threshold = data["quality_threshold"]
        clf.is_fitted = True
        return clf
