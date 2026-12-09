"""Explicit PySpark schemas for Bronze match-v5 payloads and Silver tables.

Imports from ``pyspark.sql.types`` happen inside builder functions so lightweight
non-Spark packages (such as the FastAPI serving layer) can import this package
without requiring a JVM or PySpark installation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql.types import StructType


def raw_match_v5_schema() -> StructType:
    """Explicit schema for the subset of Riot match-v5 JSON fields consumed in Bronze -> Silver."""
    from pyspark.sql.types import (
        ArrayType,
        BooleanType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    participant_schema = StructType(
        [
            StructField("puuid", StringType(), True),
            StructField("teamId", IntegerType(), True),
            StructField("championId", IntegerType(), True),
            StructField("championName", StringType(), True),
            StructField("win", BooleanType(), True),
            StructField("gameEndedInEarlySurrender", BooleanType(), True),
            StructField("physicalDamageDealtToChampions", LongType(), True),
            StructField("magicDamageDealtToChampions", LongType(), True),
            StructField("trueDamageDealtToChampions", LongType(), True),
            StructField("totalDamageTaken", LongType(), True),
            StructField("timeCCingOthers", IntegerType(), True),
            StructField("goldEarned", IntegerType(), True),
        ]
    )

    return StructType(
        [
            StructField(
                "metadata",
                StructType(
                    [
                        StructField("matchId", StringType(), False),
                        StructField("dataVersion", StringType(), True),
                    ]
                ),
                False,
            ),
            StructField(
                "info",
                StructType(
                    [
                        StructField("queueId", IntegerType(), True),
                        StructField("mapId", IntegerType(), True),
                        StructField("gameModeMutators", ArrayType(StringType()), True),
                        StructField("gameVersion", StringType(), True),
                        StructField("gameDuration", LongType(), True),
                        StructField("gameCreation", LongType(), True),
                        StructField("endOfGameResult", StringType(), True),
                        StructField("platformId", StringType(), True),
                        StructField("participants", ArrayType(participant_schema), True),
                    ]
                ),
                False,
            ),
            # Ingestion audit columns attached at landing/Bronze time
            StructField("_region", StringType(), True),
            StructField("_routing", StringType(), True),
            StructField("_ingested_at", StringType(), True),
        ]
    )
