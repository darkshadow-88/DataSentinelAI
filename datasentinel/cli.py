"""
DataSentinel AI — Command Line Interface
==========================================

Usage:
    datasentinel scan --input data.csv --output reports/
    datasentinel train --input reference/ --model-out models/vae.pt
    datasentinel dashboard --port 8501

Author: Shubham Sunder Kadam
"""

import click
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


@click.group()
@click.version_option(version="1.0.0", prog_name="DataSentinel AI")
def cli():
    """🛡️ DataSentinel AI — Intelligent Data Quality Assessment"""
    pass


@cli.command()
@click.option("--input", "-i", required=True, help="Input file or directory path")
@click.option("--output", "-o", default="reports", help="Output directory for reports")
@click.option("--reference", "-r", default=None, help="Reference data for drift detection")
@click.option("--mode", "-m", default="full", type=click.Choice(["basic", "standard", "full"]))
@click.option("--config", "-c", default=None, help="YAML config file path")
@click.option("--threshold", "-t", default=0.85, type=float, help="Quality threshold")
@click.option("--format", "-f", "output_format", default="html",
              type=click.Choice(["html", "json", "both"]))
def scan(input, output, reference, mode, config, threshold, output_format):
    """Scan dataset for quality issues."""
    from datasentinel.pipeline.quality_engine import QualityPipeline
    from datasentinel.pipeline.reporter import QualityReporter
    from datasentinel.config import SentinelConfig

    click.echo("🛡️ DataSentinel AI — Quality Scan")
    click.echo(f"   Input: {input}")
    click.echo(f"   Mode: {mode}")
    click.echo()

    cfg = SentinelConfig.from_yaml(config) if config else SentinelConfig.default()
    pipeline = QualityPipeline(config=cfg)

    report = pipeline.assess(input, reference=reference, mode=mode)

    # Print summary
    reporter = QualityReporter(output_dir=output)
    reporter.print_summary(report)

    # Generate reports
    if output_format in ("html", "both"):
        path = reporter.generate_html(report)
        click.echo(f"📄 HTML report: {path}")

    if output_format in ("json", "both"):
        path = reporter.generate_json(report)
        click.echo(f"📄 JSON report: {path}")

    # Exit code based on quality
    if report.overall_score < threshold:
        click.echo(
            f"\n❌ Quality score ({report.overall_score:.1%}) below threshold ({threshold:.1%})"
        )
        sys.exit(1)
    else:
        click.echo(f"\n✅ Quality check passed ({report.overall_score:.1%})")
        sys.exit(0)


@cli.command()
@click.option("--input", "-i", required=True, help="Reference data for training")
@click.option("--model-out", "-o", default="models/vae_model.pt", help="Output model path")
@click.option("--epochs", "-e", default=50, type=int)
@click.option("--latent-dim", "-d", default=32, type=int)
def train(input, model_out, epochs, latent_dim):
    """Train anomaly detection model on reference data."""
    from datasentinel.pipeline.quality_engine import QualityPipeline
    from datasentinel.config import SentinelConfig

    click.echo("🛡️ DataSentinel AI — Model Training")

    cfg = SentinelConfig.default()
    cfg.anomaly_detection.epochs = epochs
    cfg.anomaly_detection.latent_dim = latent_dim

    pipeline = QualityPipeline(config=cfg)

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    detector = pipeline.train_anomaly_model(input, save_path=model_out)

    click.echo(f"✅ Model saved to {model_out}")


@cli.command()
@click.option("--port", "-p", default=8501, type=int)
@click.option("--host", default="0.0.0.0")
def dashboard(port, host):
    """Launch interactive Streamlit dashboard."""
    import subprocess
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    click.echo(f"🚀 Launching dashboard at http://{host}:{port}")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port),
        "--server.address", host,
    ])


if __name__ == "__main__":
    cli()
