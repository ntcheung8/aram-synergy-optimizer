"""Canonical Delta Lake table writer supporting idempotent MERGE upserts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


def write_delta_table(
    df: DataFrame,
    target_path: Path,
    merge_condition: str,
    *,
    mode: Literal["merge", "overwrite"] = "merge",
) -> None:
    """Create a Delta table on first write, or perform an idempotent Delta MERGE upsert."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    path_str = str(target_path)

    if mode == "merge":
        from delta.tables import DeltaTable

        if DeltaTable.isDeltaTable(df.sparkSession, path_str):
            (
                DeltaTable.forPath(df.sparkSession, path_str)
                .alias("t")
                .merge(df.alias("s"), merge_condition)
                .whenMatchedUpdateAll()
                .whenNotMatchedInsertAll()
                .execute()
            )
            return

    df.write.format("delta").mode("overwrite").save(path_str)
