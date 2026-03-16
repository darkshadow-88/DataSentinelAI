"""
Quality Report Generator
=========================

Generates quality reports in multiple formats:
  - Interactive HTML with charts
  - Structured JSON for API consumption
  - Console-friendly summary tables

Author: Shubham Sunder Kadam
"""

import json
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class QualityReporter:
    """Generate and export quality assessment reports."""

    GRADE_COLORS = {
        "A": "#2ecc71", "B": "#27ae60", "C": "#f39c12",
        "D": "#e67e22", "F": "#e74c3c",
    }

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_html(self, report, filename: Optional[str] = None) -> str:
        """Generate interactive HTML report."""
        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"quality_report_{ts}.html"

        grade_color = self.GRADE_COLORS.get(report.grade, "#95a5a6")

        # Column rows
        col_rows = ""
        for cr in sorted(report.column_reports, key=lambda x: x.score):
            cr_color = self.GRADE_COLORS.get(cr.grade, "#95a5a6")
            issues_html = "<br>".join(cr.issues) if cr.issues else "No issues"
            col_rows += f"""
            <tr>
                <td><strong>{cr.name}</strong></td>
                <td style="text-align:center"><span style="background:{cr_color};
                    color:white;padding:2px 10px;border-radius:4px">{cr.grade}</span></td>
                <td style="text-align:center">{cr.score:.3f}</td>
                <td>{issues_html}</td>
            </tr>"""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DataSentinel Quality Report</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #f5f6fa; color: #2c3e50; padding: 20px; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
             color: white; padding: 30px; border-radius: 12px; margin-bottom: 20px; }}
  .header h1 {{ font-size: 1.8em; margin-bottom: 5px; }}
  .header .subtitle {{ opacity: 0.85; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
              gap: 15px; margin-bottom: 20px; }}
  .metric-card {{ background: white; padding: 20px; border-radius: 10px;
                  box-shadow: 0 2px 10px rgba(0,0,0,0.08); text-align: center; }}
  .metric-value {{ font-size: 2em; font-weight: 700; }}
  .metric-label {{ color: #7f8c8d; font-size: 0.9em; margin-top: 5px; }}
  .section {{ background: white; padding: 25px; border-radius: 10px;
              box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 20px; }}
  .section h2 {{ margin-bottom: 15px; color: #2c3e50; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #ecf0f1; }}
  th {{ background: #f8f9fa; font-weight: 600; }}
  .footer {{ text-align: center; color: #95a5a6; margin-top: 30px; font-size: 0.85em; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>🛡️ DataSentinel Quality Report</h1>
    <div class="subtitle">Generated: {report.timestamp} | Processing time: {report.execution_time_seconds:.1f}s</div>
  </div>

  <div class="metrics">
    <div class="metric-card">
      <div class="metric-value" style="color:{grade_color}">{report.grade}</div>
      <div class="metric-label">Overall Grade</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">{report.overall_score:.1%}</div>
      <div class="metric-label">Quality Score</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">{report.anomaly_count}</div>
      <div class="metric-label">Anomalies Detected</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">{len(report.drift_alerts)}</div>
      <div class="metric-label">Drift Alerts</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">{report.metadata.get('n_rows', 0):,}</div>
      <div class="metric-label">Total Records</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">{report.metadata.get('n_columns', 0)}</div>
      <div class="metric-label">Columns Analyzed</div>
    </div>
  </div>

  <div class="section">
    <h2>Column Quality Breakdown</h2>
    <table>
      <thead>
        <tr><th>Column</th><th style="text-align:center">Grade</th>
            <th style="text-align:center">Score</th><th>Issues</th></tr>
      </thead>
      <tbody>{col_rows}</tbody>
    </table>
  </div>

  {"<div class='section'><h2>Drift Alerts</h2><ul>" +
   "".join(f"<li>{a}</li>" for a in report.drift_alerts) +
   "</ul></div>" if report.drift_alerts else ""}

  <div class="footer">
    <p>DataSentinel AI v1.0.0 — Intelligent Data Quality Assessment</p>
    <p>Author: Shubham Sunder Kadam</p>
  </div>
</div>
</body>
</html>"""

        output_path = self.output_dir / filename
        output_path.write_text(html)
        logger.info(f"HTML report saved: {output_path}")
        return str(output_path)

    def generate_json(self, report, filename: Optional[str] = None) -> str:
        """Generate JSON report."""
        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"quality_report_{ts}.json"

        data = report.to_dict()
        output_path = self.output_dir / filename
        output_path.write_text(json.dumps(data, indent=2, default=str))
        logger.info(f"JSON report saved: {output_path}")
        return str(output_path)

    def print_summary(self, report):
        """Print a console-friendly summary."""
        print("\n" + "=" * 60)
        print("  🛡️  DataSentinel AI — Quality Report")
        print("=" * 60)
        print(f"  Overall Score : {report.overall_score:.1%} ({report.grade})")
        print(f"  Records       : {report.metadata.get('n_rows', 0):,}")
        print(f"  Columns       : {report.metadata.get('n_columns', 0)}")
        print(f"  Anomalies     : {report.anomaly_count}")
        print(f"  Drift Alerts  : {len(report.drift_alerts)}")
        print(f"  Time          : {report.execution_time_seconds:.1f}s")
        print("-" * 60)

        for cr in sorted(report.column_reports, key=lambda x: x.score):
            status = "✓" if not cr.issues else "✗"
            print(f"  {status} {cr.name:30s}  {cr.grade}  ({cr.score:.3f})")
            for issue in cr.issues:
                print(f"      └─ {issue}")

        if report.drift_alerts:
            print("-" * 60)
            print("  Drift Alerts:")
            for alert in report.drift_alerts:
                print(f"    ⚠ {alert}")

        print("=" * 60 + "\n")
