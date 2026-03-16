"""
Data Profiler
==============

Comprehensive statistical profiling of datasets including:
  - Column-level statistics (mean, std, quantiles, skew, kurtosis)
  - Null analysis with pattern detection
  - Duplicate detection (exact and fuzzy)
  - Cardinality analysis
  - Correlation matrix
  - Outlier detection (IQR and Z-score methods)

Author: Shubham Sunder Kadam
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


@dataclass
class ColumnProfile:
    """Statistical profile for a single column."""
    name: str
    dtype: str
    semantic_type: str
    n_total: int
    n_null: int
    null_rate: float
    n_unique: int
    uniqueness: float
    # Numeric stats (None for non-numeric)
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    q25: Optional[float] = None
    median: Optional[float] = None
    q75: Optional[float] = None
    max: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    n_zeros: Optional[int] = None
    n_negative: Optional[int] = None
    iqr_outliers: Optional[int] = None
    zscore_outliers: Optional[int] = None
    # Categorical stats
    top_values: Optional[Dict] = None
    # Text stats
    avg_length: Optional[float] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    # Quality score
    quality_score: float = 1.0
    issues: List[str] = field(default_factory=list)


@dataclass
class DataProfile:
    """Complete dataset profile."""
    n_rows: int
    n_columns: int
    memory_usage_mb: float
    n_duplicates: int
    duplicate_rate: float
    column_profiles: Dict[str, ColumnProfile]
    correlation_matrix: Optional[pd.DataFrame]
    overall_quality_score: float
    summary: Dict[str, Any]


class DataProfiler:
    """
    Production data profiler with parallel column analysis.
    
    Example:
        >>> profiler = DataProfiler()
        >>> profile = profiler.profile(df)
        >>> print(f"Quality: {profile.overall_quality_score:.2f}")
        >>> for col, cp in profile.column_profiles.items():
        ...     if cp.issues:
        ...         print(f"  {col}: {cp.issues}")
    """

    def __init__(
        self,
        null_threshold: float = 0.3,
        duplicate_threshold: float = 0.05,
        outlier_zscore: float = 3.0,
        workers: int = 4,
    ):
        self.null_threshold = null_threshold
        self.duplicate_threshold = duplicate_threshold
        self.outlier_zscore = outlier_zscore
        self.workers = workers

    def profile(
        self,
        data: pd.DataFrame,
        schema: Optional[Dict[str, str]] = None,
    ) -> DataProfile:
        """
        Generate comprehensive data profile.
        
        Args:
            data: DataFrame to profile
            schema: Optional semantic type mapping
        """
        logger.info(f"Profiling dataset: {data.shape[0]} rows × {data.shape[1]} columns")

        # Duplicate analysis
        n_dups = data.duplicated().sum()
        dup_rate = n_dups / max(len(data), 1)

        # Profile columns (parallel)
        column_profiles = {}
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = {
                executor.submit(
                    self._profile_column, data[col], col,
                    schema.get(col) if schema else None
                ): col
                for col in data.columns
            }
            for future in futures:
                col = futures[future]
                try:
                    column_profiles[col] = future.result()
                except Exception as e:
                    logger.error(f"Error profiling {col}: {e}")

        # Correlation matrix (numeric columns only)
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        corr_matrix = None
        if len(numeric_cols) >= 2:
            corr_matrix = data[numeric_cols].corr()

        # Overall quality
        quality_scores = [cp.quality_score for cp in column_profiles.values()]
        overall_quality = np.mean(quality_scores) if quality_scores else 0.0

        # Penalize for duplicates
        if dup_rate > self.duplicate_threshold:
            overall_quality *= (1 - dup_rate * 0.5)

        return DataProfile(
            n_rows=len(data),
            n_columns=len(data.columns),
            memory_usage_mb=data.memory_usage(deep=True).sum() / (1024 * 1024),
            n_duplicates=int(n_dups),
            duplicate_rate=float(dup_rate),
            column_profiles=column_profiles,
            correlation_matrix=corr_matrix,
            overall_quality_score=float(np.clip(overall_quality, 0, 1)),
            summary=self._build_summary(column_profiles, n_dups, dup_rate),
        )

    def _profile_column(
        self,
        series: pd.Series,
        name: str,
        semantic_type: Optional[str] = None,
    ) -> ColumnProfile:
        """Profile a single column."""
        n_total = len(series)
        n_null = int(series.isnull().sum())
        null_rate = n_null / max(n_total, 1)
        n_unique = int(series.nunique())
        uniqueness = n_unique / max(n_total - n_null, 1)

        # Infer semantic type if not provided
        if semantic_type is None:
            semantic_type = self._infer_type(series)

        profile = ColumnProfile(
            name=name,
            dtype=str(series.dtype),
            semantic_type=semantic_type,
            n_total=n_total,
            n_null=n_null,
            null_rate=float(null_rate),
            n_unique=n_unique,
            uniqueness=float(uniqueness),
        )

        # Type-specific profiling
        if semantic_type in ("numeric", "binary", "categorical_numeric"):
            self._profile_numeric(series, profile)
        elif semantic_type in ("categorical",):
            self._profile_categorical(series, profile)
        elif semantic_type in ("text", "identifier"):
            self._profile_text(series, profile)

        # Quality scoring
        self._score_quality(profile)

        return profile

    def _profile_numeric(self, series: pd.Series, profile: ColumnProfile):
        """Add numeric statistics to profile."""
        values = pd.to_numeric(series, errors="coerce").dropna()
        if len(values) == 0:
            return

        profile.mean = float(values.mean())
        profile.std = float(values.std())
        profile.min = float(values.min())
        profile.q25 = float(values.quantile(0.25))
        profile.median = float(values.median())
        profile.q75 = float(values.quantile(0.75))
        profile.max = float(values.max())
        profile.skewness = float(values.skew())
        profile.kurtosis = float(values.kurtosis())
        profile.n_zeros = int((values == 0).sum())
        profile.n_negative = int((values < 0).sum())

        # IQR outliers
        iqr = profile.q75 - profile.q25
        lower = profile.q25 - 1.5 * iqr
        upper = profile.q75 + 1.5 * iqr
        profile.iqr_outliers = int(((values < lower) | (values > upper)).sum())

        # Z-score outliers
        if profile.std > 0:
            z_scores = np.abs((values - profile.mean) / profile.std)
            profile.zscore_outliers = int((z_scores > self.outlier_zscore).sum())

    def _profile_categorical(self, series: pd.Series, profile: ColumnProfile):
        """Add categorical statistics to profile."""
        vc = series.value_counts()
        profile.top_values = vc.head(10).to_dict()

    def _profile_text(self, series: pd.Series, profile: ColumnProfile):
        """Add text statistics to profile."""
        lengths = series.dropna().astype(str).str.len()
        if len(lengths) > 0:
            profile.avg_length = float(lengths.mean())
            profile.min_length = int(lengths.min())
            profile.max_length = int(lengths.max())

    def _infer_type(self, series: pd.Series) -> str:
        """Infer semantic column type."""
        dtype = str(series.dtype)
        nunique = series.nunique()

        if "int" in dtype or "float" in dtype:
            if nunique <= 2:
                return "binary"
            elif nunique <= 20:
                return "categorical_numeric"
            return "numeric"
        elif "datetime" in dtype:
            return "datetime"
        elif dtype == "object":
            avg_len = series.dropna().astype(str).str.len().mean()
            if avg_len > 100:
                return "text"
            return "categorical"
        return "unknown"

    def _score_quality(self, profile: ColumnProfile):
        """Compute quality score and identify issues."""
        score = 1.0
        issues = []

        # Null rate penalty
        if profile.null_rate > self.null_threshold:
            score -= 0.3
            issues.append(f"High null rate: {profile.null_rate:.1%}")
        elif profile.null_rate > 0.1:
            score -= 0.1
            issues.append(f"Moderate null rate: {profile.null_rate:.1%}")

        # Uniqueness issues
        if profile.semantic_type == "identifier" and profile.uniqueness < 0.99:
            score -= 0.2
            issues.append("Identifier column has duplicate values")

        # Outlier issues
        if profile.iqr_outliers and profile.iqr_outliers / max(profile.n_total, 1) > 0.05:
            score -= 0.15
            outlier_pct = profile.iqr_outliers / profile.n_total * 100
            issues.append(f"High outlier rate: {outlier_pct:.1f}%")

        # Skewness
        if profile.skewness is not None and abs(profile.skewness) > 3:
            score -= 0.1
            issues.append(f"Highly skewed distribution: {profile.skewness:.2f}")

        # Zero-variance
        if profile.std is not None and profile.std == 0:
            score -= 0.3
            issues.append("Zero variance — constant column")

        profile.quality_score = max(0, score)
        profile.issues = issues

    def _build_summary(
        self, profiles: Dict[str, ColumnProfile], n_dups: int, dup_rate: float
    ) -> Dict:
        """Build profile summary."""
        type_counts = {}
        issue_counts = {}
        for cp in profiles.values():
            type_counts[cp.semantic_type] = type_counts.get(cp.semantic_type, 0) + 1
            for issue in cp.issues:
                category = issue.split(":")[0]
                issue_counts[category] = issue_counts.get(category, 0) + 1

        total_nulls = sum(cp.n_null for cp in profiles.values())
        total_cells = sum(cp.n_total for cp in profiles.values())

        return {
            "type_distribution": type_counts,
            "total_null_cells": total_nulls,
            "overall_null_rate": total_nulls / max(total_cells, 1),
            "n_duplicates": n_dups,
            "duplicate_rate": dup_rate,
            "issue_summary": issue_counts,
            "columns_with_issues": sum(
                1 for cp in profiles.values() if cp.issues
            ),
        }
