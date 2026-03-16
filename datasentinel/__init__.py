"""
DataSentinel AI — Intelligent Multi-Modal Data Quality Assessment Framework
============================================================================

A production-grade framework combining deep learning anomaly detection,
NLP-based text quality classification, statistical drift detection,
and real-time monitoring for automated data quality assurance.

Author: Shubham Sunder Kadam
"""

__version__ = "1.0.0"
__author__ = "Shubham Sunder Kadam"

from datasentinel.pipeline.quality_engine import QualityPipeline
from datasentinel.models.vae_anomaly import VAEAnomalyDetector
from datasentinel.models.text_classifier import TextQualityClassifier
from datasentinel.models.drift_detector import DriftMonitor
from datasentinel.pipeline.profiler import DataProfiler
from datasentinel.pipeline.reporter import QualityReporter
from datasentinel.config import SentinelConfig

__all__ = [
    "QualityPipeline",
    "VAEAnomalyDetector",
    "TextQualityClassifier",
    "DriftMonitor",
    "DataProfiler",
    "QualityReporter",
    "SentinelConfig",
]
