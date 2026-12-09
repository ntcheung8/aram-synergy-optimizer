"""Shared pytest configuration and session-scoped local Spark + Delta fixture."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest


def _has_java_runtime() -> bool:
    try:
        result = subprocess.run(
            ["java", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=5,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _has_spark_and_delta() -> bool:
    return (
        importlib.util.find_spec("pyspark") is not None
        and importlib.util.find_spec("delta") is not None
        and _has_java_runtime()
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-spark",
        action="store_true",
        default=False,
        help="Require Spark + Delta tests to execute (fail rather than skip if unavailable).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-spark"):
        return

    if _has_spark_and_delta():
        return

    skip_spark = pytest.mark.skip(
        reason=(
            "Local PySpark/Delta/Java 17 runtime not detected. "
            "Install JDK 17 + `make setup`, or pass `--run-spark` in CI."
        )
    )
    for item in items:
        if "spark" in item.keywords:
            item.add_marker(skip_spark)


@pytest.fixture(scope="session")
def spark(tmp_path_factory: pytest.TempPathFactory):
    """Session-scoped local SparkSession configured with Delta Lake and ANSI SQL mode."""
    from aram_optimizer.spark.session import build_local_spark_session

    warehouse: Path = tmp_path_factory.mktemp("spark_warehouse")
    session = build_local_spark_session(
        app_name="aram-optimizer-pytest",
        master="local[2]",
        warehouse_dir=warehouse,
        shuffle_partitions=2,
        enable_delta=True,
    )
    yield session
    session.stop()
