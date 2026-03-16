# 🛡️ DataSentinel AI

### Intelligent Multi-Modal Data Quality Assessment Framework

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-red?logo=pytorch" />
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn" />
  <img src="https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

> **DataSentinel AI** is an end-to-end framework for automated data quality assessment that combines deep learning anomaly detection, NLP-based text quality classification, statistical drift detection, and real-time monitoring — all wrapped in an interactive dashboard.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DataSentinel AI Pipeline                     │
├─────────────┬─────────────┬──────────────┬──────────────────────┤
│  Ingestion  │  Profiling   │   ML Engine  │    Reporting Layer   │
│  Layer      │  Layer       │              │                      │
│             │              │              │                      │
│ • CSV/JSON  │ • Schema     │ • Autoencoder│ • Streamlit Dashboard│
│ • Parquet   │   Inference  │   Anomaly    │ • PDF Reports        │
│ • Database  │ • Statistics │   Detection  │ • Slack/Email Alerts │
│ • API       │ • Null/Dup   │ • Text NLP   │ • REST API           │
│   Streams   │   Analysis   │   Classifier │                      │
│             │ • Type       │ • Data Drift │                      │
│             │   Detection  │   Monitor    │                      │
│             │              │ • Ensemble   │                      │
│             │              │   Scoring    │                      │
└─────────────┴─────────────┴──────────────┴──────────────────────┘
```

## ✨ Key Features

| Feature | Description |
|---|---|
| **🔍 Deep Anomaly Detection** | PyTorch Variational Autoencoder (VAE) trained on dataset distributions to flag statistical outliers with reconstruction-error scoring |
| **📝 Text Quality Classifier** | TF-IDF + Gradient Boosted Ensemble model that scores free-text columns for grammar, completeness, and semantic coherence |
| **📊 Statistical Drift Detection** | Kolmogorov-Smirnov, Population Stability Index (PSI), and Jensen-Shannon divergence to detect distribution shifts |
| **🧬 Automated Schema Inference** | Learns expected schemas from reference data and flags structural anomalies (type mismatches, cardinality violations) |
| **📈 Interactive Dashboard** | Real-time Streamlit dashboard with drill-down capabilities, heatmaps, and exportable reports |
| **🔌 Plugin Architecture** | Extensible quality check system — write custom checks as Python classes |
| **⚡ Parallel Processing** | Multi-threaded pipeline with configurable worker pools for large-scale datasets |
| **📋 Audit Trail** | Every quality decision logged with timestamps, confidence scores, and remediation suggestions |

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/shubhamkadam/DataSentinelAI.git
cd DataSentinelAI
pip install -e .
```

### Run Quality Assessment (CLI)

```bash
# Basic scan
datasentinel scan --input data/sample/customers.csv --output reports/

# Full pipeline with anomaly detection
datasentinel scan --input data/sample/ --mode full --threshold 0.85

# Train custom anomaly model on your data
datasentinel train --input data/reference/ --model-out models/custom_vae.pt

# Launch dashboard
datasentinel dashboard --port 8501
```

### Python API

```python
from datasentinel import QualityPipeline, AnomalyDetector, DriftMonitor

# Initialize pipeline
pipeline = QualityPipeline(config="config.yaml")

# Run full assessment
report = pipeline.assess("data/customers.csv")

# Access results
print(f"Overall Quality Score: {report.overall_score:.2f}")
print(f"Anomalies Detected: {report.anomaly_count}")
print(f"Drift Alerts: {len(report.drift_alerts)}")

# Get column-level breakdown
for col_report in report.column_reports:
    print(f"  {col_report.name}: {col_report.score:.2f} ({col_report.grade})")
```

## 📐 Model Details

### Variational Autoencoder (Anomaly Detection)

The VAE learns the latent distribution of "normal" data during training. At inference, high reconstruction error signals anomalous records.

- **Architecture**: Encoder(D→128→64→32) → μ,σ → Decoder(32→64→128→D)
- **Loss**: Reconstruction (MSE) + KL Divergence (β=0.5)
- **Threshold**: Adaptive, set at μ + 2.5σ of training reconstruction errors

### Text Quality Ensemble

Multi-signal approach combining:
- TF-IDF vectorization (max 10K features, bigrams)
- Readability indices (Flesch-Kincaid, Gunning Fog)
- Grammar error density (language-tool integration)
- Semantic completeness score (cosine similarity to reference embeddings)

Final score: Weighted ensemble of XGBoost + LightGBM + Logistic Regression

### Drift Detection Suite

| Method | Use Case | Sensitivity |
|---|---|---|
| KS Test | Continuous features | Medium |
| Chi-Square | Categorical features | Medium |
| PSI | Production monitoring | Low |
| JS Divergence | Distribution comparison | High |
| Wasserstein Distance | Fine-grained shifts | Very High |

## 📁 Project Structure

```
DataSentinelAI/
├── datasentinel/
│   ├── __init__.py
│   ├── config.py              # Configuration management
│   ├── models/
│   │   ├── __init__.py
│   │   ├── vae_anomaly.py     # Variational Autoencoder
│   │   ├── text_classifier.py # Text quality ensemble
│   │   └── drift_detector.py  # Statistical drift detection
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── ingestion.py       # Data loading & validation
│   │   ├── profiler.py        # Statistical profiling
│   │   ├── quality_engine.py  # Core quality scoring
│   │   └── reporter.py        # Report generation
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── statistics.py      # Statistical helpers
│   │   ├── text_analysis.py   # NLP utilities
│   │   └── visualization.py   # Plotting helpers
│   └── dashboard/
│       └── app.py             # Streamlit dashboard
├── tests/
│   ├── test_vae.py
│   ├── test_pipeline.py
│   └── test_drift.py
├── scripts/
│   └── generate_sample_data.py
├── notebooks/
│   └── exploration.ipynb
├── config.yaml
├── setup.py
├── requirements.txt
└── README.md
```

## 📊 Performance Benchmarks

Tested on UCI ML Repository datasets + synthetic corruption:

| Dataset | Records | Anomaly AUC-ROC | Drift Detection F1 | Text Quality Acc | Pipeline Time |
|---|---|---|---|---|---|
| Adult Census | 48,842 | 0.943 | 0.891 | — | 12.4s |
| Yelp Reviews | 50,000 | — | — | 0.917 | 18.7s |
| Credit Card | 284,807 | 0.961 | 0.923 | — | 34.2s |
| Synthetic Mix | 100,000 | 0.938 | 0.905 | 0.924 | 41.8s |

## 🛠️ Configuration

```yaml
# config.yaml
pipeline:
  workers: 4
  batch_size: 1024
  
anomaly_detection:
  enabled: true
  model: vae
  latent_dim: 32
  threshold_sigma: 2.5
  epochs: 50

text_quality:
  enabled: true
  min_length: 10
  language: en
  ensemble_weights: [0.4, 0.35, 0.25]

drift_detection:
  enabled: true
  reference_window: 10000
  methods: [ks, psi, js_divergence]
  alert_threshold: 0.05

reporting:
  format: [html, json]
  include_visualizations: true
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## 👤 Author

**Shubham Sunder Kadam**  
B.Tech — Electronics & Telecommunication Engineering  
Bharati Vidyapeeth University College of Engineering, Pune  
📧 shubhamsunderkadam99@gmail.com

---

<p align="center"><i>Built with ❤️ for better data quality</i></p>
