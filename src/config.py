"""Configuration and runtime settings for the Benzara E-Commerce AI Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Pipeline configuration loaded from environment variables and CLI args."""

    input_path: Path = Path("test_data.xlsx")
    output_dir: Path = Path("output")
    images_dir: Path = Path("images")

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    text_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite").strip()
    )
    image_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1").strip()
    )

    # Execution controls
    image_limit: int | None = None
    competitor_limit: int = 6
    content_limit: int | None = None
    max_retries: int = 3
    request_timeout_sec: float = 90.0

    @classmethod
    def from_env(
        cls,
        input_path: str | Path = "test_data.xlsx",
        output_dir: str | Path = "output",
        images_dir: str | Path = "images",
        image_limit: int | None = None,
        competitor_limit: int = 6,
        content_limit: int | None = None,
    ) -> "Settings":
        """Load .env if present and construct Settings."""
        load_dotenv(override=False)
        return cls(
            input_path=Path(input_path),
            output_dir=Path(output_dir),
            images_dir=Path(images_dir),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            text_model=os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite").strip(),
            image_model=os.getenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1").strip(),
            image_limit=image_limit,
            competitor_limit=competitor_limit,
            content_limit=content_limit,
        )
