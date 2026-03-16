"""
Test Suite for DataSentinel AI
===============================

Run with: pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import torch
import tempfile
from pathlib import Path

from datasentinel.models.vae_anomaly import VAEAnomalyDetector
from datasentinel.models.text_classifier import TextQualityClassifier, ReadabilityAnalyzer
from datasentinel.models.drift_detector import DriftMonitor
from datasentinel.pipeline.profiler import DataProfiler
from datasentinel.pipeline.quality_engine import QualityPipeline
from datasentinel.config import SentinelConfig


# ═══ Fixtures ═══════════════════════════════════════════════════

@pytest.fixture
def sample_numeric_data():
    """Generate sample numeric dataset."""
    np.random.seed(42)
    n = 1000
    return np.random.randn(n, 10).astype(np.float32)


@pytest.fixture
def sample_dataframe():
    """Generate sample mixed-type DataFrame."""
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "id": range(n),
        "age": np.random.randint(18, 80, n),
        "income": np.random.lognormal(10, 1, n),
        "category": np.random.choice(["A", "B", "C", "D"], n),
        "description": [
            f"This is sample text number {i} with some content." for i in range(n)
        ],
        "score": np.random.uniform(0, 100, n),
        "has_flag": np.random.choice([True, False], n),
    })


@pytest.fixture
def sample_texts():
    return [
        "This is a well-written paragraph with proper grammar and punctuation. "
        "It contains multiple sentences and demonstrates good writing quality.",
        "bad txt no punct no caps",
        "The quick brown fox jumps over the lazy dog. This classic pangram "
        "contains every letter of the English alphabet at least once.",
        "",
        "A" * 500,
    ]


# ═══ VAE Anomaly Detector Tests ════════════════════════════════

class TestVAEAnomalyDetector:
    def test_initialization(self):
        detector = VAEAnomalyDetector(input_dim=10, latent_dim=4)
        assert detector.input_dim == 10
        assert detector.latent_dim == 4
        assert not detector.is_fitted_

    def test_fit(self, sample_numeric_data):
        detector = VAEAnomalyDetector(input_dim=10, latent_dim=4)
        # Normalize
        X = (sample_numeric_data - sample_numeric_data.min(0)) / (
            sample_numeric_data.max(0) - sample_numeric_data.min(0) + 1e-8
        )
        history = detector.fit(X, epochs=5, batch_size=64, verbose=False)
        assert detector.is_fitted_
        assert "train_loss" in history
        assert len(history["train_loss"]) > 0

    def test_detect(self, sample_numeric_data):
        detector = VAEAnomalyDetector(input_dim=10, latent_dim=4)
        X = (sample_numeric_data - sample_numeric_data.min(0)) / (
            sample_numeric_data.max(0) - sample_numeric_data.min(0) + 1e-8
        )
        detector.fit(X, epochs=5, verbose=False)
        result = detector.detect(X)
        assert result.scores.shape == (len(X),)
        assert result.is_anomaly.shape == (len(X),)
        assert result.latent_representations.shape[1] == 4
        assert "n_anomalies" in result.metadata

    def test_detect_catches_anomalies(self, sample_numeric_data):
        detector = VAEAnomalyDetector(input_dim=10, latent_dim=4, threshold_sigma=2.0)
        X = (sample_numeric_data - sample_numeric_data.min(0)) / (
            sample_numeric_data.max(0) - sample_numeric_data.min(0) + 1e-8
        )
        detector.fit(X, epochs=10, verbose=False)

        # Inject obvious anomalies
        anomalous = np.ones((20, 10), dtype=np.float32) * 5.0
        X_test = np.vstack([X[:100], anomalous])
        result = detector.detect(X_test)
        assert result.metadata["n_anomalies"] > 0

    def test_save_load(self, sample_numeric_data, tmp_path):
        detector = VAEAnomalyDetector(input_dim=10, latent_dim=4)
        X = (sample_numeric_data - sample_numeric_data.min(0)) / (
            sample_numeric_data.max(0) - sample_numeric_data.min(0) + 1e-8
        )
        detector.fit(X, epochs=3, verbose=False)

        path = str(tmp_path / "model.pt")
        detector.save(path)

        loaded = VAEAnomalyDetector.load(path)
        assert loaded.is_fitted_
        assert loaded.input_dim == 10


# ═══ Text Quality Tests ════════════════════════════════════════

class TestTextQualityClassifier:
    def test_readability_analyzer(self):
        analyzer = ReadabilityAnalyzer()
        result = analyzer.analyze(
            "The quick brown fox jumps over the lazy dog. "
            "This is a simple sentence for testing."
        )
        assert "flesch_kincaid" in result
        assert "gunning_fog" in result
        assert result["avg_sentence_length"] > 0

    def test_unsupervised_assessment(self, sample_texts):
        clf = TextQualityClassifier()
        result = clf.assess_unsupervised(sample_texts)
        assert len(result.scores) == len(sample_texts)
        assert all(g in "ABCDF" for g in result.grades)
        assert "n_texts" in result.summary

    def test_quality_ordering(self):
        clf = TextQualityClassifier()
        texts = [
            "This is a comprehensive and well-structured paragraph with proper "
            "grammar, varied vocabulary, and clear sentence structure. It demonstrates "
            "excellent writing quality across multiple dimensions.",
            "bad no good txt",
        ]
        result = clf.assess_unsupervised(texts)
        assert result.scores[0] > result.scores[1]


# ═══ Drift Detection Tests ═════════════════════════════════════

class TestDriftMonitor:
    def test_initialization(self):
        monitor = DriftMonitor()
        assert not monitor.is_initialized_

    def test_set_reference(self, sample_dataframe):
        monitor = DriftMonitor()
        monitor.set_reference(sample_dataframe)
        assert monitor.is_initialized_

    def test_no_drift(self, sample_dataframe):
        monitor = DriftMonitor(methods=["ks"])
        monitor.set_reference(sample_dataframe)
        report = monitor.check(sample_dataframe)
        assert report.drift_rate < 0.5  # Same data should show low drift

    def test_detects_drift(self):
        np.random.seed(42)
        ref = pd.DataFrame({"values": np.random.normal(0, 1, 1000)})
        shifted = pd.DataFrame({"values": np.random.normal(5, 1, 1000)})

        monitor = DriftMonitor(methods=["ks"], alert_threshold=0.05)
        monitor.set_reference(ref)
        report = monitor.check(shifted)
        assert report.n_drifted > 0

    def test_psi(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 5000)
        shifted = np.random.normal(2, 1.5, 5000)
        psi = DriftMonitor.psi(ref, shifted)
        assert psi > 0.1  # Significant shift


# ═══ Data Profiler Tests ═══════════════════════════════════════

class TestDataProfiler:
    def test_profile(self, sample_dataframe):
        profiler = DataProfiler()
        profile = profiler.profile(sample_dataframe)
        assert profile.n_rows == len(sample_dataframe)
        assert profile.n_columns == len(sample_dataframe.columns)
        assert 0 <= profile.overall_quality_score <= 1

    def test_null_detection(self):
        df = pd.DataFrame({
            "clean": [1, 2, 3, 4, 5],
            "dirty": [1, None, None, None, 5],
        })
        profiler = DataProfiler(null_threshold=0.3)
        profile = profiler.profile(df)
        dirty_profile = profile.column_profiles["dirty"]
        assert dirty_profile.null_rate > 0.5
        assert len(dirty_profile.issues) > 0


# ═══ Config Tests ══════════════════════════════════════════════

class TestConfig:
    def test_default_config(self):
        config = SentinelConfig.default()
        assert config.pipeline.workers == 4
        assert config.anomaly_detection.latent_dim == 32

    def test_yaml_roundtrip(self, tmp_path):
        import yaml
        config = SentinelConfig.default()
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(yaml.dump(config.to_dict()))

        loaded = SentinelConfig.from_yaml(str(yaml_path))
        assert loaded.pipeline.workers == config.pipeline.workers


# ═══ Integration Test ══════════════════════════════════════════

class TestIntegration:
    def test_full_pipeline(self, sample_dataframe):
        pipeline = QualityPipeline()
        report = pipeline.assess(sample_dataframe, mode="standard")
        assert 0 <= report.overall_score <= 1
        assert report.grade in "ABCDF"
        assert len(report.column_reports) == len(sample_dataframe.columns)
        assert report.execution_time_seconds > 0
