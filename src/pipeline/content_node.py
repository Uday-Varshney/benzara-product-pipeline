"""Generates marketplace-ready product listings strictly from cleaned vendor records."""

from __future__ import annotations

import json
import logging
from typing import Any

from src.config import Settings
from src.schemas import PipelineState, ProductContent
from src.utils.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

CONTENT_SYSTEM_PROMPT = """You are an expert e-commerce catalog copywriter for furniture marketplaces (Amazon, Wayfair, Home Depot, Target).
STRICT RULES:
1. Derive EVERY claim, dimension, material, color, weight capacity, and feature strictly from the provided vendor JSON.
2. NEVER invent specifications, certifications, warranties, or measurements not present in the vendor data.
3. No placeholder text, no truncated sentences, no marketing fluff that contradicts the attributes.
4. Return exactly 5 concise, scannable key features.
5. In important_attributes, always include Color, Material, Assembly Required, Dimensions, Product Weight, Shipping Weight, Brand, and Category, plus any notable extras (e.g., Weight Capacity, Collection, Ports/Lighting) found in the vendor bullets."""


def generate_content_node(state: PipelineState, settings: Settings) -> PipelineState:
    """Generate structured marketplace content for each vendor SKU."""
    gemini = GeminiClient(settings)
    vendor_skus: list[dict[str, Any]] = state.get("vendor_skus", [])
    if settings.content_limit is not None:
        vendor_skus = vendor_skus[: settings.content_limit]

    results: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))

    for idx, sku_data in enumerate(vendor_skus, start=1):
        sku = sku_data["sku"]
        logger.info("[%d/%d] Generating content for SKU %s", idx, len(vendor_skus), sku)
        prompt = (
            "Generate marketplace-ready e-commerce listing content for this furniture SKU.\n"
            "Use ONLY facts present in the vendor record below.\n\n"
            f"VENDOR RECORD:\n{json.dumps(sku_data, indent=2)}"
        )
        try:
            content = gemini.generate_structured(
                prompt=prompt,
                schema=ProductContent,
                system_instruction=CONTENT_SYSTEM_PROMPT,
                temperature=0.2,
            )
            content.sku = sku
            content.source_mode = f"gemini:{settings.text_model}"
            results.append(content.model_dump())
        except Exception as exc:
            msg = f"Content generation failed for {sku}: {exc}"
            logger.error(msg)
            errors.append(msg)

    return {"generated_content": results, "errors": errors}
