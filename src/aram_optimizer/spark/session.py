"""Local SparkSession + Delta Lake factory with ANSI mode and AQE enabled."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


def build_local_spark_session(
    app_name: str = "aram-draft-optimizer",
    *,
    master: str = "local[*]",
    warehouse_dir: Path | None = None,
    shuffle_partitions: int = 4,
    enable_delta: bool = True,
) -> SparkSession:
    """Create a local SparkSession matching Databricks SQL semantics (ANSI, UTC, AQE, Delta).

    Parameters
    ----------
    app_name:
        Spark application name.
    master:
        Spark master URL (default ``local[*]``).
    warehouse_dir:
        Optional local directory for Spark SQL warehouse storage.
    shuffle_partitions:
        Number of shuffle partitions (kept small for fast local dev and tests).
    enable_delta:
        Configure Delta Lake extensions and catalog via ``delta-spark``.
    """
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .config("spark.sql.ansi.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.ui.enabled", "false")
    )

    if warehouse_dir is not None:
        warehouse_dir.mkdir(parents=True, exist_ok=True)
        builder = builder.config("spark.sql.warehouse.dir", str(warehouse_dir.resolve()))

    if enable_delta:
        builder = builder.config(
            "spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension",
        ).config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        from delta import configure_spark_with_delta_pip

        return configure_spark_with_delta_pip(builder).getOrCreate()

    return builder.getOrCreate()


def get_or_create_spark_session(
    app_name: str = "aram-draft-optimizer",
    *,
    master: str = "local[*]",
    warehouse_dir: Path | None = None,
    shuffle_partitions: int = 4,
    enable_delta: bool = True,
) -> tuple[SparkSession, bool]:
    """Return an active Databricks/Spark session if present, else create a local Delta session.

    Returns ``(spark, created_locally)`` so entry points only call ``spark.stop()``
    when they own a locally created session (never stopping a managed cluster session).
    """
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        return active, False

    return (
        build_local_spark_session(
            app_name=app_name,
            master=master,
            warehouse_dir=warehouse_dir,
            shuffle_partitions=shuffle_partitions,
            enable_delta=enable_delta,
        ),
        True,
    )
