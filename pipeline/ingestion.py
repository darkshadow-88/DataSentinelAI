"""
Data Ingestion Layer
=====================

Loads data from multiple formats (CSV, JSON, Parquet, Excel, SQL)
with automatic schema inference and basic validation.

Author: Shubham Sunder Kadam
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Result of data ingestion."""
    data: pd.DataFrame
    source: str
    format: str
    n_rows: int
    n_columns: int
    inferred_schema: Dict[str, str]
    warnings: List[str]


class DataIngestor:
    """
    Multi-format data loader with validation.
    
    Supported formats:
        - CSV (.csv)
        - JSON (.json, .jsonl)
        - Parquet (.parquet)
        - Excel (.xlsx, .xls)
        - TSV (.tsv)
    """

    FORMAT_MAP = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".json": "json",
        ".jsonl": "jsonl",
        ".parquet": "parquet",
        ".xlsx": "excel",
        ".xls": "excel",
    }

    def __init__(self, encoding: str = "utf-8", max_rows: Optional[int] = None):
        self.encoding = encoding
        self.max_rows = max_rows

    def load(
        self,
        source: Union[str, Path],
        format: Optional[str] = None,
        **kwargs,
    ) -> IngestionResult:
        """
        Load data from a file source.
        
        Args:
            source: File path to load
            format: Override format detection
            **kwargs: Passed to pandas reader
        """
        source = Path(source)
        warnings = []

        if not source.exists():
            raise FileNotFoundError(f"Source not found: {source}")

        # Detect format
        fmt = format or self.FORMAT_MAP.get(source.suffix.lower())
        if fmt is None:
            raise ValueError(f"Unsupported format: {source.suffix}")

        logger.info(f"Loading {fmt} data from {source}")

        # Load based on format
        if fmt == "csv":
            df = pd.read_csv(source, encoding=self.encoding, nrows=self.max_rows, **kwargs)
        elif fmt == "tsv":
            df = pd.read_csv(source, sep="\t", encoding=self.encoding, nrows=self.max_rows, **kwargs)
        elif fmt == "json":
            df = pd.read_json(source, encoding=self.encoding, **kwargs)
            if self.max_rows:
                df = df.head(self.max_rows)
        elif fmt == "jsonl":
            df = pd.read_json(source, lines=True, encoding=self.encoding, **kwargs)
            if self.max_rows:
                df = df.head(self.max_rows)
        elif fmt == "parquet":
            df = pd.read_parquet(source, **kwargs)
            if self.max_rows:
                df = df.head(self.max_rows)
        elif fmt == "excel":
            df = pd.read_excel(source, nrows=self.max_rows, **kwargs)
        else:
            raise ValueError(f"Unhandled format: {fmt}")

        # Basic validation
        if df.empty:
            warnings.append("Loaded DataFrame is empty")

        if df.columns.duplicated().any():
            dup_cols = df.columns[df.columns.duplicated()].tolist()
            warnings.append(f"Duplicate column names: {dup_cols}")

        # Infer schema
        schema = self._infer_schema(df)

        for w in warnings:
            logger.warning(w)

        return IngestionResult(
            data=df,
            source=str(source),
            format=fmt,
            n_rows=len(df),
            n_columns=len(df.columns),
            inferred_schema=schema,
            warnings=warnings,
        )

    def _infer_schema(self, df: pd.DataFrame) -> Dict[str, str]:
        """Infer semantic data types for each column."""
        schema = {}
        for col in df.columns:
            dtype = str(df[col].dtype)
            nunique = df[col].nunique()
            null_rate = df[col].isnull().mean()

            if "int" in dtype or "float" in dtype:
                if nunique <= 2:
                    schema[col] = "binary"
                elif nunique <= 20 and nunique / len(df) < 0.05:
                    schema[col] = "categorical_numeric"
                else:
                    schema[col] = "numeric"
            elif "datetime" in dtype:
                schema[col] = "datetime"
            elif "bool" in dtype:
                schema[col] = "boolean"
            elif dtype == "object":
                avg_len = df[col].dropna().astype(str).str.len().mean()
                if avg_len > 100:
                    schema[col] = "text"
                elif nunique / max(len(df), 1) > 0.9:
                    schema[col] = "identifier"
                else:
                    schema[col] = "categorical"
            else:
                schema[col] = dtype

        return schema

    def load_directory(
        self,
        directory: Union[str, Path],
        pattern: str = "*.csv",
        concat: bool = True,
    ) -> Union[IngestionResult, List[IngestionResult]]:
        """Load all matching files from a directory."""
        directory = Path(directory)
        files = sorted(directory.glob(pattern))

        if not files:
            raise FileNotFoundError(f"No files matching {pattern} in {directory}")

        results = [self.load(f) for f in files]

        if concat:
            combined = pd.concat([r.data for r in results], ignore_index=True)
            return IngestionResult(
                data=combined,
                source=str(directory),
                format="directory",
                n_rows=len(combined),
                n_columns=len(combined.columns),
                inferred_schema=self._infer_schema(combined),
                warnings=[w for r in results for w in r.warnings],
            )
        return results
