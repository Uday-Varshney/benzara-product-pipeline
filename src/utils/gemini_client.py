"""Google Gemini API client wrapper using the official google-genai SDK."""

from __future__ import annotations

import base64
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.config import Settings
from src.utils.retry import run_with_retry

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class GeminiClient:
    """Thin, retry-enabled wrapper around google.genai.Client."""

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to .env or your environment before running."
            )
        self.settings = settings
        self.client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.request_timeout_sec * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def generate_structured(
        self,
        *,
        prompt: str,
        schema: Type[T],
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> T:
        """Generate a validated Pydantic model using Gemini structured output."""

        def _call() -> T:
            config = types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema,
                system_instruction=system_instruction,
            )
            response = self.client.models.generate_content(
                model=self.settings.text_model,
                contents=prompt,
                config=config,
            )
            if getattr(response, "parsed", None) is not None:
                return response.parsed  # type: ignore[return-value]
            return schema.model_validate_json(response.text)

        return run_with_retry(_call, max_attempts=self.settings.max_retries)

    def search_and_structure(
        self,
        *,
        research_prompt: str,
        schema: Type[T],
        system_instruction: str | None = None,
    ) -> T:
        """Run Google Search-grounded research via Interactions API, then parse into schema."""

        def _research() -> str:
            def _run():
                return self.client.interactions.create(
                    model=self.settings.text_model,
                    input=research_prompt,
                    tools=[{"type": "google_search"}],
                    system_instruction=system_instruction,
                )

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_run)
                try:
                    interaction = fut.result(timeout=25.0)
                except FuturesTimeoutError as exc:
                    raise TimeoutError("Interactions search timed out (likely 429 backoff)") from exc
            return interaction.output_text or ""

        grounded_notes = run_with_retry(_research, max_attempts=self.settings.max_retries)
        parse_prompt = (
            "Convert the following grounded market research notes into the exact JSON schema.\n"
            "Do not invent prices or URLs not present in the notes.\n\n"
            f"RESEARCH NOTES:\n{grounded_notes}"
        )
        return self.generate_structured(
            prompt=parse_prompt,
            schema=schema,
            system_instruction="You extract structured competitor pricing records accurately.",
            temperature=0.0,
        )

    def generate_lifestyle_image(
        self,
        *,
        prompt: str,
        reference_image_bytes: bytes,
        reference_mime_type: str = "image/jpeg",
        aspect_ratio: str = "4:3",
    ) -> bytes:
        """Generate a lifestyle product image using gemini-nano-banana-2.1 with reference image."""

        def _call() -> bytes:
            b64_img = base64.b64encode(reference_image_bytes).decode("utf-8")

            def _run():
                return self.client.interactions.create(
                    model=self.settings.image_model,
                    input=[
                        {"type": "text", "text": prompt},
                        {
                            "type": "image",
                            "data": b64_img,
                            "mime_type": reference_mime_type,
                        },
                    ],
                    response_format={
                        "type": "image",
                        "aspect_ratio": aspect_ratio,
                    },
                )

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_run)
                try:
                    interaction = fut.result(timeout=30.0)
                except FuturesTimeoutError as exc:
                    raise TimeoutError("Image interaction timed out (likely 429 backoff)") from exc
            if getattr(interaction, "output_image", None) and interaction.output_image.data:
                return base64.b64decode(interaction.output_image.data)
            raise RuntimeError(
                f"No output_image returned by {self.settings.image_model}: "
                f"{getattr(interaction, 'output_text', '')}"
            )

        return run_with_retry(_call, max_attempts=self.settings.max_retries)
