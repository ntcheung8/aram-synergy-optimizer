"""Typed, environment-driven configuration for the ARAM Lakehouse and API."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

VALID_ROUTING_REGIONS = frozenset({"americas", "europe", "asia", "sea"})


class AppSettings(BaseSettings):
    """Application settings loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_prefix="ARAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["local", "dev", "prod"] = "local"
    data_dir: Path = Path("data")
    delta_dir: Path = Path("data/delta")
    min_game_duration_sec: int = Field(default=300, ge=60, le=1200)
    spark_master: str = "local[*]"
    spark_shuffle_partitions: int = Field(default=4, ge=1, le=2000)
    routing_regions: str | tuple[str, ...] = ("americas", "europe", "asia")
    riot_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("RIOT_API_KEY", "ARAM_RIOT_API_KEY"),
    )

    @field_validator("routing_regions", mode="before")
    @classmethod
    def _parse_routing_regions(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, str):
            regions = tuple(r.strip().lower() for r in value.split(",") if r.strip())
        elif isinstance(value, (list, tuple, set)):
            regions = tuple(str(r).strip().lower() for r in value if str(r).strip())
        else:
            raise TypeError("routing_regions must be a comma-separated string or sequence")

        if not regions:
            raise ValueError("routing_regions must contain at least one Riot routing region")

        invalid = sorted(set(regions) - VALID_ROUTING_REGIONS)
        if invalid:
            raise ValueError(
                f"Invalid Riot routing regions: {invalid}. "
                f"Expected subset of {sorted(VALID_ROUTING_REGIONS)}"
            )
        return regions


def get_settings() -> AppSettings:
    """Create a fresh settings instance from the current environment."""
    return AppSettings()
