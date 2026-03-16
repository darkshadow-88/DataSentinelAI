"""
Statistical Data Drift Detection Suite
========================================

Detects distribution shifts between reference and current data using
multiple statistical tests:
  - Kolmogorov-Smirnov (KS) test for continuous features
  - Chi-Square test for categorical features
  - Population Stability Index (PSI)
  - Jensen-Shannon (JS) Divergence
  - Wasserstein (Earth Mover's) Distance

Author: Shubham Sunder Kadam
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass, field
from scipy import stats
from scipy.spatial.distance import jensenshannon

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    """Results for a single feature's drift analysis."""
    feature: str
    is_drifted: bool
    method: str
    statistic: float
    p_value: Optional[float]
    severity: str  # low, medium, high, critical
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DriftReport:
    """Aggregate drift report across all features."""
    results: List[DriftResult]
    n_features: int
    n_drifted: int
    drift_rate: float
    overall_severity: str
    timestamp: str
    summary: Dict[str, Any]

    @property
    def drifted_features(self) -> List[str]:
        return [r.feature for r in self.results if r.is_drifted]

    def to_dataframe(self) -> pd.DataFrame:
        records = []
        for r in self.results:
            records.append({
                "feature": r.feature,
                "is_drifted": r.is_drifted,
                "method": r.method,
                "statistic": r.statistic,
                "p_value": r.p_value,
                "severity": r.severity,
            })
        return pd.DataFrame(records)


class DriftMonitor:
    """
    Production drift monitoring system.
    
    Maintains a reference distribution and compares incoming data
    against it using configurable statistical tests.
    
    Supports:
        - Automatic feature type detection (continuous vs categorical)
        - Multiple test methods with configurable thresholds
        - Severity classification (low/medium/high/critical)
        - Historical drift tracking
    
    Example:
        >>> monitor = DriftMonitor()
        >>> monitor.set_reference(df_reference)
        >>> report = monitor.check(df_current)
        >>> print(f"Drifted features: {report.drifted_features}")
    """

    SEVERITY_THRESHOLDS = {
        "critical": 0.5,
        "high": 0.25,
        "medium": 0.1,
        "low": 0.0,
    }

    def __init__(
        self,
        methods: Optional[List[str]] = None,
        alert_threshold: float = 0.05,
        categorical_threshold: int = 20,
        psi_bins: int = 10,
    ):
        self.methods = methods or ["ks", "psi", "js_divergence"]
        self.alert_threshold = alert_threshold
        self.categorical_threshold = categorical_threshold
        self.psi_bins = psi_bins

        self.reference_data_: Optional[pd.DataFrame] = None
        self.reference_stats_: Dict[str, Dict] = {}
        self.feature_types_: Dict[str, str] = {}
        self.drift_history_: List[DriftReport] = []
        self.is_initialized_ = False

    def set_reference(self, data: pd.DataFrame):
        """
        Set the reference (baseline) data distribution.
        
        Args:
            data: Reference DataFrame to compare against
        """
        self.reference_data_ = data.copy()
        self._analyze_feature_types(data)
        self._compute_reference_stats(data)
        self.is_initialized_ = True
        logger.info(
            f"Reference set: {len(data)} samples, "
            f"{len(self.feature_types_)} features "
            f"({sum(1 for v in self.feature_types_.values() if v == 'continuous')} continuous, "
            f"{sum(1 for v in self.feature_types_.values() if v == 'categorical')} categorical)"
        )

    def _analyze_feature_types(self, data: pd.DataFrame):
        """Automatically classify features as continuous or categorical."""
        for col in data.columns:
            if data[col].dtype in ["object", "category", "bool"]:
                self.feature_types_[col] = "categorical"
            elif data[col].nunique() <= self.categorical_threshold:
                self.feature_types_[col] = "categorical"
            else:
                self.feature_types_[col] = "continuous"

    def _compute_reference_stats(self, data: pd.DataFrame):
        """Pre-compute reference distribution statistics."""
        for col in data.columns:
            if self.feature_types_.get(col) == "continuous":
                values = data[col].dropna().values.astype(float)
                self.reference_stats_[col] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "median": float(np.median(values)),
                    "q25": float(np.percentile(values, 25)),
                    "q75": float(np.percentile(values, 75)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "values": values,
                }
            else:
                value_counts = data[col].value_counts(normalize=True)
                self.reference_stats_[col] = {
                    "distribution": value_counts.to_dict(),
                    "categories": list(value_counts.index),
                    "n_categories": len(value_counts),
                }

    # ─── Statistical Tests ─────────────────────────────────────────

    @staticmethod
    def ks_test(ref: np.ndarray, curr: np.ndarray) -> Tuple:
        """Two-sample Kolmogorov-Smirnov test."""
        stat, p_value = stats.ks_2samp(ref, curr)
        return float(stat), float(p_value)

    @staticmethod
    def chi_square_test(ref_dist: Dict, curr_dist: Dict) -> Tuple:
        """Chi-square test for categorical distributions."""
        all_cats = set(ref_dist.keys()) | set(curr_dist.keys())
        ref_counts = np.array([ref_dist.get(c, 1e-10) for c in all_cats])
        curr_counts = np.array([curr_dist.get(c, 1e-10) for c in all_cats])
        
        # Normalize
        ref_counts = ref_counts / ref_counts.sum()
        curr_counts = curr_counts / curr_counts.sum()
        
        stat, p_value = stats.chisquare(curr_counts, f_exp=ref_counts)
        return float(stat), float(p_value)

    @staticmethod
    def psi(ref: np.ndarray, curr: np.ndarray, bins: int = 10) -> float:
        """Population Stability Index."""
        eps = 1e-6
        
        # Create bins from reference data
        breakpoints = np.percentile(ref, np.linspace(0, 100, bins + 1))
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        breakpoints = np.unique(breakpoints)

        ref_counts = np.histogram(ref, bins=breakpoints)[0] / len(ref)
        curr_counts = np.histogram(curr, bins=breakpoints)[0] / len(curr)

        ref_counts = np.clip(ref_counts, eps, None)
        curr_counts = np.clip(curr_counts, eps, None)

        psi_value = np.sum((curr_counts - ref_counts) * np.log(curr_counts / ref_counts))
        return float(psi_value)

    @staticmethod
    def js_divergence(ref: np.ndarray, curr: np.ndarray, bins: int = 50) -> float:
        """Jensen-Shannon Divergence."""
        # Create shared bins
        all_data = np.concatenate([ref, curr])
        bin_edges = np.histogram_bin_edges(all_data, bins=bins)

        ref_hist = np.histogram(ref, bins=bin_edges, density=True)[0]
        curr_hist = np.histogram(curr, bins=bin_edges, density=True)[0]

        # Normalize to probability distributions
        ref_hist = ref_hist / (ref_hist.sum() + 1e-10)
        curr_hist = curr_hist / (curr_hist.sum() + 1e-10)

        return float(jensenshannon(ref_hist, curr_hist))

    @staticmethod
    def wasserstein_distance(ref: np.ndarray, curr: np.ndarray) -> float:
        """Wasserstein (Earth Mover's) distance."""
        return float(stats.wasserstein_distance(ref, curr))

    # ─── Core API ──────────────────────────────────────────────────

    def _classify_severity(self, statistic: float, method: str) -> str:
        """Classify drift severity based on test statistic magnitude."""
        # Different methods have different scale interpretation
        scale_factors = {
            "ks": 1.0, "psi": 5.0, "js_divergence": 2.0,
            "wasserstein": 0.5, "chi_square": 0.1,
        }
        factor = scale_factors.get(method, 1.0)
        normalized = statistic * factor

        for severity, threshold in self.SEVERITY_THRESHOLDS.items():
            if normalized >= threshold:
                return severity
        return "low"

    def check_feature(
        self,
        feature: str,
        current_data: pd.Series,
        method: Optional[str] = None,
    ) -> DriftResult:
        """Check drift for a single feature."""
        ftype = self.feature_types_.get(feature, "continuous")
        ref_stats = self.reference_stats_.get(feature)

        if ref_stats is None:
            return DriftResult(
                feature=feature, is_drifted=False, method="none",
                statistic=0.0, p_value=None, severity="low",
                details={"error": "No reference data for feature"},
            )

        curr_values = current_data.dropna()

        if ftype == "continuous":
            curr = curr_values.values.astype(float)
            ref = ref_stats["values"]
            method = method or "ks"

            if method == "ks":
                stat, p_val = self.ks_test(ref, curr)
                is_drifted = p_val < self.alert_threshold
            elif method == "psi":
                stat = self.psi(ref, curr, self.psi_bins)
                p_val = None
                is_drifted = stat > 0.1  # PSI > 0.1 indicates significant shift
            elif method == "js_divergence":
                stat = self.js_divergence(ref, curr)
                p_val = None
                is_drifted = stat > 0.1
            elif method == "wasserstein":
                stat = self.wasserstein_distance(ref, curr)
                p_val = None
                ref_range = ref_stats["max"] - ref_stats["min"]
                is_drifted = stat > 0.1 * max(ref_range, 1e-8)
            else:
                raise ValueError(f"Unknown method: {method}")

        else:  # categorical
            curr_dist = curr_values.value_counts(normalize=True).to_dict()
            ref_dist = ref_stats["distribution"]
            method = method or "chi_square"

            stat, p_val = self.chi_square_test(ref_dist, curr_dist)
            is_drifted = p_val < self.alert_threshold

        severity = self._classify_severity(stat, method)

        return DriftResult(
            feature=feature,
            is_drifted=is_drifted,
            method=method,
            statistic=stat,
            p_value=p_val,
            severity=severity,
            details={
                "feature_type": ftype,
                "ref_samples": len(ref_stats.get("values", [])) if ftype == "continuous"
                    else sum(ref_stats.get("distribution", {}).values()),
                "curr_samples": len(curr_values),
            },
        )

    def check(
        self,
        current_data: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> DriftReport:
        """
        Run full drift check on current data.
        
        Args:
            current_data: New data to check against reference
            features: Specific features to check (all if None)
        """
        if not self.is_initialized_:
            raise RuntimeError("Monitor not initialized. Call set_reference() first.")

        from datetime import datetime
        features = features or [
            c for c in current_data.columns if c in self.reference_stats_
        ]

        results = []
        for feat in features:
            if feat not in current_data.columns:
                continue
            # Run all configured methods and take the worst result
            worst_result = None
            ftype = self.feature_types_.get(feat, "continuous")

            applicable_methods = (
                [m for m in self.methods if m not in ["chi_square"]]
                if ftype == "continuous"
                else ["chi_square"]
            )

            for method in applicable_methods:
                try:
                    result = self.check_feature(feat, current_data[feat], method)
                    if worst_result is None or result.statistic > worst_result.statistic:
                        worst_result = result
                except Exception as e:
                    logger.warning(f"Drift check failed for {feat}/{method}: {e}")

            if worst_result:
                results.append(worst_result)

        n_drifted = sum(1 for r in results if r.is_drifted)
        drift_rate = n_drifted / max(len(results), 1)

        # Overall severity
        if drift_rate > 0.5:
            overall = "critical"
        elif drift_rate > 0.3:
            overall = "high"
        elif drift_rate > 0.1:
            overall = "medium"
        else:
            overall = "low"

        report = DriftReport(
            results=results,
            n_features=len(results),
            n_drifted=n_drifted,
            drift_rate=drift_rate,
            overall_severity=overall,
            timestamp=datetime.now().isoformat(),
            summary={
                "total_features": len(results),
                "drifted_features": n_drifted,
                "drift_rate": drift_rate,
                "severity_counts": {
                    s: sum(1 for r in results if r.severity == s)
                    for s in ["critical", "high", "medium", "low"]
                },
                "methods_used": list(set(r.method for r in results)),
            },
        )

        self.drift_history_.append(report)
        return report


# Type hint fix for the module
from typing import Tuple
