"""
Visualization Utilities
========================

Matplotlib/Plotly-based plotting helpers for quality reports,
anomaly analysis, drift comparisons, and profiling dashboards.

Author: Shubham Sunder Kadam
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


GRADE_COLORS = {
    "A": "#2ecc71", "B": "#27ae60", "C": "#f39c12",
    "D": "#e67e22", "F": "#e74c3c",
}

SENTINEL_PALETTE = [
    "#667eea", "#764ba2", "#f093fb", "#4facfe",
    "#00f2fe", "#43e97b", "#fa709a", "#fee140",
]


def plot_anomaly_scores(
    scores: np.ndarray,
    threshold: float,
    is_anomaly: Optional[np.ndarray] = None,
    title: str = "Anomaly Score Distribution",
    figsize: tuple = (10, 5),
):
    """Plot histogram of anomaly scores with threshold line."""
    if not HAS_MPL:
        raise ImportError("matplotlib required for this function")

    fig, ax = plt.subplots(figsize=figsize)
    
    if is_anomaly is not None:
        ax.hist(scores[~is_anomaly], bins=50, alpha=0.7, color="#2ecc71",
                label="Normal", edgecolor="white")
        ax.hist(scores[is_anomaly], bins=50, alpha=0.7, color="#e74c3c",
                label="Anomaly", edgecolor="white")
    else:
        ax.hist(scores, bins=50, alpha=0.7, color="#667eea", edgecolor="white")

    ax.axvline(threshold, color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Count")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_latent_space(
    latent: np.ndarray,
    is_anomaly: np.ndarray,
    title: str = "VAE Latent Space",
    figsize: tuple = (8, 6),
):
    """Plot 2D projection of latent space with anomaly coloring."""
    if not HAS_MPL:
        raise ImportError("matplotlib required")

    # Use first 2 dims or PCA if >2
    if latent.shape[1] > 2:
        from sklearn.decomposition import PCA
        proj = PCA(n_components=2).fit_transform(latent)
    else:
        proj = latent[:, :2]

    fig, ax = plt.subplots(figsize=figsize)
    normal = proj[~is_anomaly]
    anomalous = proj[is_anomaly]

    ax.scatter(normal[:, 0], normal[:, 1], c="#2ecc71", alpha=0.4,
               s=10, label="Normal")
    ax.scatter(anomalous[:, 0], anomalous[:, 1], c="#e74c3c", alpha=0.8,
               s=30, marker="x", label="Anomaly")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Latent Dim 1")
    ax.set_ylabel("Latent Dim 2")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_drift_comparison(
    ref_values: np.ndarray,
    curr_values: np.ndarray,
    feature_name: str,
    figsize: tuple = (10, 5),
):
    """Plot overlapping distributions for drift comparison."""
    if not HAS_MPL:
        raise ImportError("matplotlib required")

    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(ref_values, bins=50, alpha=0.6, color="#667eea",
            label="Reference", density=True, edgecolor="white")
    ax.hist(curr_values, bins=50, alpha=0.6, color="#e74c3c",
            label="Current", density=True, edgecolor="white")
    ax.set_xlabel(feature_name)
    ax.set_ylabel("Density")
    ax.set_title(f"Distribution Shift: {feature_name}", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_column_quality_heatmap(
    column_reports: List,
    figsize: tuple = (12, 6),
):
    """Create a heatmap of column quality scores."""
    if not HAS_MPL:
        raise ImportError("matplotlib required")

    names = [cr.name for cr in column_reports]
    scores = [cr.score for cr in column_reports]

    fig, ax = plt.subplots(figsize=figsize)
    colors = [GRADE_COLORS.get(cr.grade, "#95a5a6") for cr in column_reports]
    bars = ax.barh(names, scores, color=colors, edgecolor="white")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Quality Score")
    ax.set_title("Column Quality Scores", fontweight="bold")
    ax.axvline(0.6, color="#e74c3c", linestyle=":", alpha=0.5, label="Threshold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_null_pattern(
    data: pd.DataFrame,
    max_cols: int = 30,
    figsize: tuple = (14, 6),
):
    """Visualize null value patterns across columns."""
    if not HAS_MPL:
        raise ImportError("matplotlib required")

    null_matrix = data.isnull()
    null_rates = null_matrix.mean().sort_values(ascending=False)
    cols = null_rates.head(max_cols).index

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize,
                                     gridspec_kw={"width_ratios": [2, 1]})

    # Pattern matrix
    ax1.imshow(null_matrix[cols].values[:200].T, aspect="auto",
               cmap="RdYlGn_r", interpolation="nearest")
    ax1.set_yticks(range(len(cols)))
    ax1.set_yticklabels(cols, fontsize=8)
    ax1.set_xlabel("Row Index (first 200)")
    ax1.set_title("Null Pattern Matrix", fontweight="bold")

    # Bar chart
    ax2.barh(range(len(cols)), null_rates[cols].values,
             color=["#e74c3c" if r > 0.3 else "#f39c12" if r > 0.1
                    else "#2ecc71" for r in null_rates[cols]])
    ax2.set_yticks(range(len(cols)))
    ax2.set_yticklabels(cols, fontsize=8)
    ax2.set_xlabel("Null Rate")
    ax2.set_title("Null Rates", fontweight="bold")
    ax2.invert_yaxis()

    plt.tight_layout()
    return fig


def plot_training_history(
    history: Dict[str, List[float]],
    figsize: tuple = (12, 4),
):
    """Plot VAE training loss curves."""
    if not HAS_MPL:
        raise ImportError("matplotlib required")

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    axes[0].plot(history["train_loss"], color="#667eea", label="Train")
    axes[0].plot(history["val_loss"], color="#e74c3c", label="Validation")
    axes[0].set_title("Total Loss", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["recon_loss"], color="#764ba2")
    axes[1].set_title("Reconstruction Loss", fontweight="bold")
    axes[1].grid(alpha=0.3)

    axes[2].plot(history["kl_loss"], color="#f093fb")
    axes[2].set_title("KL Divergence", fontweight="bold")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Epoch")

    plt.tight_layout()
    return fig


def create_quality_dashboard_plotly(report) -> go.Figure:
    """Create an interactive Plotly dashboard figure."""
    if not HAS_PLOTLY:
        raise ImportError("plotly required")

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Column Quality Scores", "Null Rates",
                        "Quality Grade Distribution", "Issue Counts"),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "pie"}, {"type": "bar"}]],
    )

    # Column quality scores
    names = [cr.name for cr in report.column_reports]
    scores = [cr.score for cr in report.column_reports]
    colors = [GRADE_COLORS.get(cr.grade, "#95a5a6") for cr in report.column_reports]

    fig.add_trace(
        go.Bar(x=names, y=scores, marker_color=colors, name="Quality"),
        row=1, col=1,
    )

    # Null rates
    null_rates = [
        report.profile.column_profiles[n].null_rate for n in names
        if n in report.profile.column_profiles
    ]
    fig.add_trace(
        go.Bar(x=names[:len(null_rates)], y=null_rates,
               marker_color="#e74c3c", name="Null Rate"),
        row=1, col=2,
    )

    # Grade distribution
    from collections import Counter
    grade_counts = Counter(cr.grade for cr in report.column_reports)
    fig.add_trace(
        go.Pie(
            labels=list(grade_counts.keys()),
            values=list(grade_counts.values()),
            marker_colors=[GRADE_COLORS.get(g, "#95a5a6") for g in grade_counts.keys()],
        ),
        row=2, col=1,
    )

    # Issue counts per column
    issue_counts = [len(cr.issues) for cr in report.column_reports]
    fig.add_trace(
        go.Bar(x=names, y=issue_counts, marker_color="#f39c12", name="Issues"),
        row=2, col=2,
    )

    fig.update_layout(
        height=700, showlegend=False,
        title_text=f"DataSentinel Quality Dashboard — Score: {report.overall_score:.1%} ({report.grade})",
    )
    return fig
