"""
DataSentinel AI — Interactive Dashboard
=========================================

Streamlit-based dashboard for real-time data quality monitoring.
Launch with: streamlit run datasentinel/dashboard/app.py

Author: Shubham Sunder Kadam
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datasentinel.pipeline.quality_engine import QualityPipeline
from datasentinel.pipeline.profiler import DataProfiler
from datasentinel.pipeline.reporter import QualityReporter
from datasentinel.config import SentinelConfig


def main():
    st.set_page_config(
        page_title="DataSentinel AI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
    <style>
    .main-header { font-size: 2.2em; font-weight: 700; color: #667eea;
                   margin-bottom: 0; }
    .sub-header { color: #7f8c8d; margin-top: 0; }
    .metric-box { background: #f8f9fa; border-radius: 10px; padding: 15px;
                  text-align: center; border: 1px solid #ecf0f1; }
    .grade-badge { font-size: 2.5em; font-weight: 800; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-header">🛡️ DataSentinel AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Intelligent Data Quality Assessment Dashboard</p>',
                unsafe_allow_html=True)
    st.divider()

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        mode = st.selectbox("Assessment Mode", ["basic", "standard", "full"],
                           index=2, help="full = profiling + anomaly + text + drift")
        
        st.subheader("Anomaly Detection")
        latent_dim = st.slider("Latent Dimension", 4, 64, 32)
        threshold_sigma = st.slider("Threshold (σ)", 1.0, 5.0, 2.5, 0.5)
        epochs = st.slider("Training Epochs", 10, 200, 50)

        st.subheader("Text Quality")
        text_threshold = st.slider("Quality Threshold", 0.0, 1.0, 0.6, 0.05)

        st.divider()
        st.markdown("**Built by Shubham Sunder Kadam**")

    # File upload
    uploaded = st.file_uploader(
        "📁 Upload dataset for quality assessment",
        type=["csv", "json", "parquet", "xlsx"],
    )

    reference_file = st.file_uploader(
        "📁 (Optional) Upload reference data for drift detection",
        type=["csv", "json", "parquet", "xlsx"],
    )

    if uploaded is not None:
        # Load data
        try:
            if uploaded.name.endswith(".csv"):
                data = pd.read_csv(uploaded)
            elif uploaded.name.endswith(".json"):
                data = pd.read_json(uploaded)
            elif uploaded.name.endswith(".parquet"):
                data = pd.read_parquet(uploaded)
            elif uploaded.name.endswith((".xlsx", ".xls")):
                data = pd.read_excel(uploaded)
            else:
                st.error("Unsupported format")
                return
        except Exception as e:
            st.error(f"Error loading file: {e}")
            return

        st.success(f"Loaded **{uploaded.name}**: {data.shape[0]:,} rows × {data.shape[1]} columns")

        # Data preview
        with st.expander("👀 Data Preview", expanded=False):
            st.dataframe(data.head(100), use_container_width=True)

        # Run assessment
        if st.button("🚀 Run Quality Assessment", type="primary", use_container_width=True):
            config = SentinelConfig.default()
            config.anomaly_detection.latent_dim = latent_dim
            config.anomaly_detection.threshold_sigma = threshold_sigma
            config.anomaly_detection.epochs = epochs
            config.text_quality.quality_threshold = text_threshold

            pipeline = QualityPipeline(config=config)

            ref_data = None
            if reference_file:
                if reference_file.name.endswith(".csv"):
                    ref_data = pd.read_csv(reference_file)
                elif reference_file.name.endswith(".json"):
                    ref_data = pd.read_json(reference_file)

            with st.spinner("Running quality assessment..."):
                progress = st.progress(0)
                for i in range(20):
                    time.sleep(0.05)
                    progress.progress(i * 5)

                report = pipeline.assess(data, reference=ref_data, mode=mode)
                progress.progress(100)

            # ── Results ──────────────────────────────────

            st.divider()
            st.header("📊 Assessment Results")

            # Top metrics
            grade_colors = {"A": "🟢", "B": "🟢", "C": "🟡", "D": "🟠", "F": "🔴"}
            grade_emoji = grade_colors.get(report.grade, "⚪")

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Overall Grade", f"{grade_emoji} {report.grade}")
            c2.metric("Quality Score", f"{report.overall_score:.1%}")
            c3.metric("Anomalies", report.anomaly_count)
            c4.metric("Drift Alerts", len(report.drift_alerts))
            c5.metric("Processing Time", f"{report.execution_time_seconds:.1f}s")

            # Column quality chart
            st.subheader("📋 Column Quality Breakdown")
            col_df = pd.DataFrame([
                {"Column": cr.name, "Score": cr.score, "Grade": cr.grade,
                 "Issues": len(cr.issues)}
                for cr in report.column_reports
            ]).sort_values("Score")

            fig = px.bar(
                col_df, x="Score", y="Column", orientation="h",
                color="Score", color_continuous_scale="RdYlGn",
                range_color=[0, 1], title="Column Quality Scores",
            )
            fig.update_layout(height=max(300, len(col_df) * 30))
            st.plotly_chart(fig, use_container_width=True)

            # Null analysis
            st.subheader("🔍 Null Analysis")
            null_data = pd.DataFrame([
                {"Column": name, "Null Rate": cp.null_rate, "Null Count": cp.n_null}
                for name, cp in report.profile.column_profiles.items()
            ]).sort_values("Null Rate", ascending=False)

            fig_null = px.bar(
                null_data, x="Column", y="Null Rate",
                color="Null Rate", color_continuous_scale="Reds",
                title="Null Rates by Column",
            )
            st.plotly_chart(fig_null, use_container_width=True)

            # Anomaly results
            if report.anomaly_result is not None:
                st.subheader("🔮 Anomaly Detection")
                col_a, col_b = st.columns(2)

                with col_a:
                    fig_scores = px.histogram(
                        x=report.anomaly_result.scores,
                        nbins=50, title="Anomaly Score Distribution",
                        labels={"x": "Anomaly Score", "y": "Count"},
                    )
                    fig_scores.add_vline(
                        x=0.5, line_dash="dash", line_color="red",
                        annotation_text="Threshold",
                    )
                    st.plotly_chart(fig_scores, use_container_width=True)

                with col_b:
                    latent = report.anomaly_result.latent_representations
                    if latent.shape[1] >= 2:
                        fig_latent = px.scatter(
                            x=latent[:, 0], y=latent[:, 1],
                            color=report.anomaly_result.is_anomaly.astype(str),
                            title="Latent Space (first 2 dims)",
                            labels={"x": "Dim 1", "y": "Dim 2", "color": "Anomaly"},
                            color_discrete_map={"False": "#2ecc71", "True": "#e74c3c"},
                        )
                        st.plotly_chart(fig_latent, use_container_width=True)

            # Drift alerts
            if report.drift_alerts:
                st.subheader("⚠️ Drift Alerts")
                for alert in report.drift_alerts:
                    st.warning(alert)

            # Issues table
            st.subheader("🐛 Issues Summary")
            issues_rows = []
            for cr in report.column_reports:
                for issue in cr.issues:
                    issues_rows.append({
                        "Column": cr.name, "Grade": cr.grade,
                        "Score": cr.score, "Issue": issue
                    })
            if issues_rows:
                st.dataframe(pd.DataFrame(issues_rows), use_container_width=True)
            else:
                st.success("No issues detected! 🎉")

            # Export
            st.divider()
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                json_str = pd.io.json.dumps(report.to_dict())
                st.download_button(
                    "📥 Download JSON Report",
                    data=json_str, file_name="quality_report.json",
                    mime="application/json", use_container_width=True,
                )

    else:
        # Landing state
        st.info("👆 Upload a dataset to get started with quality assessment.")

        st.markdown("""
        ### What DataSentinel AI can do:
        
        - **🔍 Deep Anomaly Detection** — VAE-based statistical outlier flagging
        - **📝 Text Quality Analysis** — NLP ensemble scoring for free-text columns
        - **📊 Drift Detection** — KS, PSI, JS divergence for distribution shifts
        - **📈 Comprehensive Profiling** — Null analysis, duplicates, cardinality, outliers
        - **📋 Exportable Reports** — HTML dashboards and JSON for API integration
        """)


if __name__ == "__main__":
    main()
