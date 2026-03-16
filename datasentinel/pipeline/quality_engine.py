"""
Quality Engine — Core Pipeline Orchestrator
=============================================

Coordinates all quality assessment components:
  1. Data Ingestion → load & validate
  2. Profiling → statistical analysis
  3. Anomaly Detection → VAE-based outlier flagging
  4. Text Quality → NLP ensemble scoring
  5. Drift Detection → distribution shift monitoring
  6. Reporting → generate quality reports

Author: Shubham Sunder Kadam
"""

import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass, field
from datetime import datetime

from datasentinel.config import SentinelConfig
from datasentinel.pipeline.ingestion import DataIngestor, IngestionResult
from datasentinel.pipeline.profiler import DataProfiler, DataProfile
from datasentinel.models.vae_anomaly import VAEAnomalyDetector, AnomalyResult
from datasentinel.models.text_classifier import TextQualityClassifier, TextQualityResult
from datasentinel.models.drift_detector import DriftMonitor, DriftReport

logger = logging.getLogger(__name__)


@dataclass
class ColumnQualityReport:
    """Quality report for a single column."""
    name: str
    score: float
    grade: str
    issues: List[str]
    stats: Dict[str, Any]


@dataclass
class QualityReport:
    """Complete quality assessment report."""
    overall_score: float
    grade: str
    anomaly_count: int
    drift_alerts: List[str]
    column_reports: List[ColumnQualityReport]
    profile: DataProfile
    anomaly_result: Optional[AnomalyResult]
    text_quality_result: Optional[TextQualityResult]
    drift_result: Optional[DriftReport]
    execution_time_seconds: float
    timestamp: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict:
        """Serialize report to dictionary."""
        return {
            "overall_score": self.overall_score,
            "grade": self.grade,
            "anomaly_count": self.anomaly_count,
            "drift_alerts": self.drift_alerts,
            "n_columns": len(self.column_reports),
            "execution_time": self.execution_time_seconds,
            "timestamp": self.timestamp,
            "column_scores": {
                cr.name: {"score": cr.score, "grade": cr.grade, "issues": cr.issues}
                for cr in self.column_reports
            },
        }


class QualityPipeline:
    """
    End-to-end data quality assessment pipeline.
    
    Orchestrates ingestion, profiling, anomaly detection, text quality
    assessment, and drift monitoring into a single unified pipeline.
    
    Example:
        >>> pipeline = QualityPipeline()
        >>> report = pipeline.assess("data/customers.csv")
        >>> print(f"Score: {report.overall_score:.2f} ({report.grade})")
        >>> print(f"Anomalies: {report.anomaly_count}")
    """

    GRADE_THRESHOLDS = {
        "A": 0.9, "B": 0.8, "C": 0.7, "D": 0.5, "F": 0.0
    }

    def __init__(
        self,
        config: Optional[Union[SentinelConfig, str]] = None,
    ):
        if isinstance(config, str):
            self.config = SentinelConfig.from_yaml(config)
        elif config is None:
            self.config = SentinelConfig.default()
        else:
            self.config = config

        self.ingestor = DataIngestor()
        self.profiler = DataProfiler(
            null_threshold=self.config.pipeline.null_threshold,
            duplicate_threshold=self.config.pipeline.duplicate_threshold,
            workers=self.config.pipeline.workers,
        )
        self.anomaly_detector: Optional[VAEAnomalyDetector] = None
        self.text_classifier: Optional[TextQualityClassifier] = None
        self.drift_monitor: Optional[DriftMonitor] = None

        logger.info("QualityPipeline initialized")

    def _assign_grade(self, score: float) -> str:
        for grade, threshold in self.GRADE_THRESHOLDS.items():
            if score >= threshold:
                return grade
        return "F"

    def assess(
        self,
        source: Union[str, Path, pd.DataFrame],
        reference: Optional[Union[str, Path, pd.DataFrame]] = None,
        mode: str = "full",
    ) -> QualityReport:
        """
        Run quality assessment pipeline.
        
        Args:
            source: Data source (file path or DataFrame)
            reference: Reference data for drift detection
            mode: 'basic' (profiling only), 'standard' (+ anomaly), 'full' (all)
            
        Returns:
            Comprehensive QualityReport
        """
        start_time = time.time()
        logger.info(f"Starting quality assessment (mode={mode})")

        # Step 1: Ingest
        if isinstance(source, pd.DataFrame):
            data = source
        else:
            ingestion = self.ingestor.load(source)
            data = ingestion.data

        # Step 2: Profile
        profile = self.profiler.profile(data)

        # Step 3: Anomaly Detection
        anomaly_result = None
        anomaly_count = 0
        if mode in ("standard", "full") and self.config.anomaly_detection.enabled:
            anomaly_result, anomaly_count = self._run_anomaly_detection(data)

        # Step 4: Text Quality
        text_result = None
        if mode == "full" and self.config.text_quality.enabled:
            text_result = self._run_text_quality(data, profile)

        # Step 5: Drift Detection
        drift_result = None
        drift_alerts = []
        if mode == "full" and self.config.drift_detection.enabled and reference is not None:
            drift_result, drift_alerts = self._run_drift_detection(data, reference)

        # Step 6: Compute overall score
        column_reports = self._build_column_reports(profile, anomaly_result, text_result)
        overall_score = self._compute_overall_score(
            profile, anomaly_result, text_result, drift_result
        )
        grade = self._assign_grade(overall_score)

        elapsed = time.time() - start_time

        report = QualityReport(
            overall_score=overall_score,
            grade=grade,
            anomaly_count=anomaly_count,
            drift_alerts=drift_alerts,
            column_reports=column_reports,
            profile=profile,
            anomaly_result=anomaly_result,
            text_quality_result=text_result,
            drift_result=drift_result,
            execution_time_seconds=elapsed,
            timestamp=datetime.now().isoformat(),
            metadata={
                "mode": mode,
                "n_rows": len(data),
                "n_columns": len(data.columns),
                "source": str(source) if not isinstance(source, pd.DataFrame) else "DataFrame",
            },
        )

        logger.info(
            f"Assessment complete: score={overall_score:.3f} ({grade}), "
            f"anomalies={anomaly_count}, drift_alerts={len(drift_alerts)}, "
            f"time={elapsed:.1f}s"
        )

        return report

    def _run_anomaly_detection(
        self, data: pd.DataFrame
    ) -> tuple:
        """Run VAE anomaly detection on numeric features."""
        numeric_data = data.select_dtypes(include=[np.number]).dropna()
        if numeric_data.empty or numeric_data.shape[1] < 2:
            logger.info("Skipping anomaly detection: insufficient numeric features")
            return None, 0

        X = numeric_data.values.astype(np.float32)

        # Normalize to [0, 1]
        mins = X.min(axis=0)
        maxs = X.max(axis=0)
        ranges = maxs - mins
        ranges[ranges == 0] = 1  # Avoid division by zero
        X_norm = (X - mins) / ranges

        # Initialize and train
        cfg = self.config.anomaly_detection
        detector = VAEAnomalyDetector(
            input_dim=X_norm.shape[1],
            hidden_dims=cfg.hidden_dims,
            latent_dim=min(cfg.latent_dim, X_norm.shape[1]),
            beta=cfg.beta,
            threshold_sigma=cfg.threshold_sigma,
        )

        # Use 80% for training, detect on full
        n_train = int(len(X_norm) * 0.8)
        detector.fit(
            X_norm[:n_train],
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            verbose=False,
        )

        result = detector.detect(X_norm)
        self.anomaly_detector = detector

        return result, int(result.is_anomaly.sum())

    def _run_text_quality(
        self, data: pd.DataFrame, profile: DataProfile
    ) -> Optional[TextQualityResult]:
        """Run text quality assessment on text columns."""
        text_cols = [
            name for name, cp in profile.column_profiles.items()
            if cp.semantic_type == "text"
        ]

        if not text_cols:
            return None

        cfg = self.config.text_quality
        classifier = TextQualityClassifier(
            max_features=cfg.max_features,
            ensemble_weights=cfg.ensemble_weights,
            quality_threshold=cfg.quality_threshold,
        )

        # Combine all text columns
        all_texts = []
        for col in text_cols:
            texts = data[col].dropna().astype(str).tolist()
            texts = [t for t in texts if len(t) >= cfg.min_length]
            all_texts.extend(texts)

        if not all_texts:
            return None

        # Use unsupervised mode (no labels needed)
        result = classifier.assess_unsupervised(all_texts)
        self.text_classifier = classifier

        return result

    def _run_drift_detection(
        self, data: pd.DataFrame, reference: Union[str, Path, pd.DataFrame]
    ) -> tuple:
        """Run drift detection against reference data."""
        if isinstance(reference, (str, Path)):
            ref_ingestion = self.ingestor.load(reference)
            ref_data = ref_ingestion.data
        else:
            ref_data = reference

        cfg = self.config.drift_detection
        monitor = DriftMonitor(
            methods=cfg.methods,
            alert_threshold=cfg.alert_threshold,
        )
        monitor.set_reference(ref_data)

        result = monitor.check(data)
        self.drift_monitor = monitor

        alerts = [
            f"{r.feature}: {r.method} drift detected (severity={r.severity})"
            for r in result.results if r.is_drifted
        ]

        return result, alerts

    def _build_column_reports(
        self,
        profile: DataProfile,
        anomaly_result: Optional[AnomalyResult],
        text_result: Optional[TextQualityResult],
    ) -> List[ColumnQualityReport]:
        """Build per-column quality reports."""
        reports = []
        for name, cp in profile.column_profiles.items():
            stats = {
                "dtype": cp.dtype,
                "null_rate": cp.null_rate,
                "uniqueness": cp.uniqueness,
            }
            if cp.mean is not None:
                stats.update({"mean": cp.mean, "std": cp.std})

            reports.append(ColumnQualityReport(
                name=name,
                score=cp.quality_score,
                grade=self._assign_grade(cp.quality_score),
                issues=cp.issues,
                stats=stats,
            ))

        return reports

    def _compute_overall_score(
        self,
        profile: DataProfile,
        anomaly_result: Optional[AnomalyResult],
        text_result: Optional[TextQualityResult],
        drift_result: Optional[DriftReport],
    ) -> float:
        """Compute weighted overall quality score."""
        score = profile.overall_quality_score
        weights_used = 1.0

        if anomaly_result is not None:
            anomaly_rate = anomaly_result.metadata["anomaly_rate"]
            anomaly_score = 1.0 - min(anomaly_rate * 5, 1.0)  # 20% anomalies → 0
            score = (score * weights_used + anomaly_score * 0.3) / (weights_used + 0.3)
            weights_used += 0.3

        if text_result is not None:
            text_score = text_result.summary["mean_score"]
            score = (score * weights_used + text_score * 0.2) / (weights_used + 0.2)
            weights_used += 0.2

        if drift_result is not None:
            drift_score = 1.0 - drift_result.drift_rate
            score = (score * weights_used + drift_score * 0.2) / (weights_used + 0.2)
            weights_used += 0.2

        return float(np.clip(score, 0, 1))

    def train_anomaly_model(
        self,
        reference_data: Union[str, Path, pd.DataFrame],
        save_path: Optional[str] = None,
    ) -> VAEAnomalyDetector:
        """
        Train a standalone anomaly detection model on reference data.
        
        Useful for creating reusable models that can be loaded later
        for repeated quality checks.
        """
        if isinstance(reference_data, (str, Path)):
            ingestion = self.ingestor.load(reference_data)
            data = ingestion.data
        else:
            data = reference_data

        numeric_data = data.select_dtypes(include=[np.number]).dropna()
        X = numeric_data.values.astype(np.float32)

        # Normalize
        mins, maxs = X.min(axis=0), X.max(axis=0)
        ranges = maxs - mins
        ranges[ranges == 0] = 1
        X_norm = (X - mins) / ranges

        cfg = self.config.anomaly_detection
        detector = VAEAnomalyDetector(
            input_dim=X_norm.shape[1],
            hidden_dims=cfg.hidden_dims,
            latent_dim=min(cfg.latent_dim, X_norm.shape[1]),
            beta=cfg.beta,
            threshold_sigma=cfg.threshold_sigma,
        )

        history = detector.fit(
            X_norm, epochs=cfg.epochs, batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
        )

        if save_path:
            detector.save(save_path)

        self.anomaly_detector = detector
        return detector
