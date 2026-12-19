"""Robust data-loading module with local Parquet caching and manifest sync.

Loads training, validation, test, and response-time rule datasets from local
Parquet files when available, with an optional manifest download utility that
keeps the original `dataset/read_dataset.py` untouched.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from src.config import (
    DATASET_DIR,
    DEFAULT_MANIFEST_URL,
    MANIFEST_FILE_MAP,
    RULES_PATH,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)

logger = logging.getLogger(__name__)


def get_manifest_url() -> str:
    """Return the manifest URL from environment variable or project default."""
    return os.environ.get("CGIS_MANIFEST_URL", DEFAULT_MANIFEST_URL)


def fetch_manifest(manifest_url: Optional[str] = None, timeout: int = 60) -> list[dict]:
    """Fetch the list of downloadable files from the dataset manifest."""
    url = manifest_url or get_manifest_url()
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if "files" not in payload or not isinstance(payload["files"], list):
        raise ValueError("Unexpected manifest payload: missing 'files' list.")
    return payload["files"]


def download_file(url: str, destination: Path, timeout: int = 120) -> Path:
    """Stream-download a single remote file to `destination` atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(destination)
    return destination


def download_dataset_files(
    targets: Optional[Iterable[str]] = None,
    overwrite: bool = False,
    manifest_url: Optional[str] = None,
) -> dict[str, Path]:
    """Download dataset files defined in the manifest into `dataset/`.

    Parameters
    ----------
    targets:
        Optional subset of keys: {"train", "val", "test", "rules", "docs"}.
        When None, downloads all mapped files.
    overwrite:
        If False (default), skips files that already exist locally.
    manifest_url:
        Optional override for the manifest URL.

    Returns
    -------
    dict[str, Path]
        Mapping of remote manifest path to local file path.
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    target_filter = set(targets) if targets is not None else None
    key_by_remote = {
        "statement_6/train/complaints.parquet": "train",
        "statement_6/val/complaints.parquet": "val",
        "statement_6/test/complaints.parquet": "test",
        "statement_6/reference/response_time_rules.parquet": "rules",
        "statement_6/DATA_DICTIONARY.md": "docs",
        "statement_6/README.md": "docs",
    }

    selected_map = {
        remote: local
        for remote, local in MANIFEST_FILE_MAP.items()
        if target_filter is None or key_by_remote[remote] in target_filter
    }

    missing = {
        remote: local
        for remote, local in selected_map.items()
        if overwrite or not local.exists()
    }
    if not missing:
        logger.info("All requested dataset files are already cached locally.")
        return selected_map

    files = fetch_manifest(manifest_url=manifest_url)
    url_by_path = {entry["path"]: entry["url"] for entry in files}

    for remote, local in missing.items():
        if remote not in url_by_path:
            raise FileNotFoundError(
                f"Expected file '{remote}' not found in dataset manifest."
            )
        logger.info("Downloading %s -> %s", remote, local)
        download_file(url_by_path[remote], local)

    return selected_map


def _read_local_parquet(path: Path, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Read a local Parquet file cleanly into a pandas DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Local Parquet file not found: {path}. "
            "Run `python -m src.data_loader --download` or place the file there."
        )
    table = pq.read_table(path, columns=columns)
    return table.to_pandas()


def load_train(
    columns: Optional[list[str]] = None,
    auto_download: bool = False,
) -> pd.DataFrame:
    """Load the training dataset (Apr–Nov 2025) from local Parquet."""
    if not TRAIN_PATH.exists() and auto_download:
        download_dataset_files(targets=["train"])
    return _read_local_parquet(TRAIN_PATH, columns=columns)


def load_val(
    columns: Optional[list[str]] = None,
    auto_download: bool = False,
) -> pd.DataFrame:
    """Load the official chronological validation dataset (Dec 2025–Jan 2026)."""
    if not VAL_PATH.exists() and auto_download:
        download_dataset_files(targets=["val"])
    return _read_local_parquet(VAL_PATH, columns=columns)


def load_test(
    columns: Optional[list[str]] = None,
    auto_download: bool = False,
) -> pd.DataFrame:
    """Load the hidden test dataset (Feb–Mar 2026, intake features only).

    Note: Use ONLY for schema verification or final inference—never for tuning.
    """
    if not TEST_PATH.exists() and auto_download:
        download_dataset_files(targets=["test"])
    return _read_local_parquet(TEST_PATH, columns=columns)


def load_response_time_rules(auto_download: bool = False) -> pd.DataFrame:
    """Load the official response-time rules lookup table."""
    if not RULES_PATH.exists() and auto_download:
        download_dataset_files(targets=["rules"])
    return _read_local_parquet(RULES_PATH)


def save_parquet(df: pd.DataFrame, path: Path, compression: str = "snappy") -> Path:
    """Save a DataFrame to Parquet format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression=compression)
    return path


def load_split_info() -> dict[str, dict]:
    """Return lightweight metadata (row count, columns) without loading full data."""
    info: dict[str, dict] = {}
    for name, path in [
        ("train", TRAIN_PATH),
        ("val", VAL_PATH),
        ("test", TEST_PATH),
        ("rules", RULES_PATH),
    ]:
        if path.exists():
            pf = pq.ParquetFile(path)
            info[name] = {
                "path": str(path),
                "exists": True,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "num_rows": pf.metadata.num_rows,
                "num_columns": pf.metadata.num_columns,
                "columns": pf.schema_arrow.names,
            }
        else:
            info[name] = {"path": str(path), "exists": False}
    return info


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Download or inspect CGIS datasets.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing dataset files from the official manifest.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=["train", "val", "test", "rules", "docs"],
        default=None,
        help="Subset of dataset files to download.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local files when downloading.",
    )
    args = parser.parse_args()

    if args.download:
        download_dataset_files(targets=args.targets, overwrite=args.overwrite)

    for split_name, meta in load_split_info().items():
        if meta["exists"]:
            print(
                f"{split_name:>6}: {meta['num_rows']:>9,} rows x {meta['num_columns']:>2} cols "
                f"({meta['size_mb']:.2f} MB) -> {meta['path']}"
            )
        else:
            print(f"{split_name:>6}: MISSING -> {meta['path']}")
