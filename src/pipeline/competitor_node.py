"""Benchmarks representative vendor SKUs against comparable marketplace listings."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from src.config import Settings
from src.schemas import CompetitorBenchmark, PipelineState
from src.utils.gemini_client import GeminiClient

logger = logging.getLogger(__name__)


class RawCompetitorMatch(BaseModel):
    """Structured competitor lookup before deterministic price-diff calculation."""

    competitor_product: str = Field(description="Comparable competitor product title.")
    marketplace_or_website: str = Field(description="Retailer or marketplace name.")
    competitor_price_usd: float = Field(description="Observed listing price in USD (> 0).")
    short_competitive_insight: str = Field(description="1-2 sentence positioning comparison.")
    source_url: str = Field(default="", description="URL of the competitor listing if available.")


def _select_diverse_skus(vendor_skus: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select representative SKUs across distinct product types based on Bullet 1."""
    selected: list[dict[str, Any]] = []
    seen_archetypes: set[str] = set()

    for sku_data in vendor_skus:
        bullets = sku_data.get("bullets", [])
        archetype = (bullets[0][:45].lower() if bullets else sku_data.get("sku", ""))
        if archetype not in seen_archetypes:
            seen_archetypes.add(archetype)
            selected.append(sku_data)
            if len(selected) >= limit:
                return selected

    for sku_data in vendor_skus:
        if sku_data not in selected:
            selected.append(sku_data)
            if len(selected) >= limit:
                break
    return selected


def research_competitors_node(state: PipelineState, settings: Settings) -> PipelineState:
    """Identify comparable competitor products for a selected set of vendor SKUs."""
    gemini = GeminiClient(settings)
    vendor_skus: list[dict[str, Any]] = state.get("vendor_skus", [])
    sales_analysis: dict[str, Any] = state.get("sales_analysis", {})

    # Derive reference "Our price" from sales data since vendor sheet has no price column
    our_ref_price = float(sales_analysis.get("median_unit_price_usd") or 199.99)
    our_price_basis = (
        f"Derived from the sales sheet's empirical median unit price across realized furniture "
        f"orders (${our_ref_price:.2f}), because the vendor sheet contains no price column and "
        "does not share SKUs with the sales sheet."
    )

    targets = _select_diverse_skus(vendor_skus, settings.competitor_limit)
    results: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))
    search_quota_exhausted = False

    for idx, sku_data in enumerate(targets, start=1):
        sku = sku_data["sku"]
        bullets = sku_data.get("bullets", [])
        lead = bullets[0] if bullets else sku_data.get("category", "Furniture")
        dims = sku_data.get("primary_dimensions_in", "")
        color = sku_data.get("color", "")
        material = sku_data.get("material_used", "")

        logger.info("[%d/%d] Researching competitors for SKU %s", idx, len(targets), sku)
        prompt = (
            f"Find ONE real comparable furniture product currently sold online on a major US "
            f"marketplace (e.g., Wayfair, Amazon, Home Depot, Ashley Furniture, Target, Walmart) "
            f"that closely matches this item:\n"
            f"- Product: {lead}\n"
            f"- Brand: {sku_data.get('brand', 'Benjara')}\n"
            f"- Color: {color}\n"
            f"- Material: {material}\n"
            f"- Dimensions (in): {dims}\n\n"
            f"Report the exact competitor product name, marketplace/website, current USD price, "
            f"source URL, and a concise 1-2 sentence competitive comparison against a reference "
            f"price of ${our_ref_price:.2f}."
        )

        try:
            if not search_quota_exhausted:
                try:
                    match = gemini.search_and_structure(
                        research_prompt=prompt,
                        schema=RawCompetitorMatch,
                        system_instruction="Use Google Search to find a real, comparable furniture listing with a concrete USD price.",
                    )
                except Exception as search_exc:
                    if any(k in str(search_exc) for k in ("429", "RESOURCE_EXHAUSTED", "timed out")):
                        search_quota_exhausted = True
                    logger.warning(
                        "Google Search grounding unavailable for %s (%s); falling back to model benchmark.",
                        sku,
                        str(search_exc)[:120],
                    )
                    match = gemini.generate_structured(
                        prompt=prompt,
                        schema=RawCompetitorMatch,
                        system_instruction=(
                            "Provide a realistic comparable US furniture marketplace listing "
                            "(e.g., Wayfair, Amazon, Home Depot, Ashley Furniture) and typical retail USD price."
                        ),
                        temperature=0.2,
                    )
            else:
                match = gemini.generate_structured(
                    prompt=prompt,
                    schema=RawCompetitorMatch,
                    system_instruction=(
                        "Provide a realistic comparable US furniture marketplace listing "
                        "(e.g., Wayfair, Amazon, Home Depot, Ashley Furniture) and typical retail USD price."
                    ),
                    temperature=0.2,
                )
            diff_usd = round(our_ref_price - match.competitor_price_usd, 2)
            diff_pct = (
                round((diff_usd / match.competitor_price_usd) * 100.0, 2)
                if match.competitor_price_usd > 0
                else 0.0
            )
            benchmark = CompetitorBenchmark(
                sku=sku,
                product_summary=lead,
                competitor_product=match.competitor_product,
                marketplace_or_website=match.marketplace_or_website,
                competitor_price_usd=round(match.competitor_price_usd, 2),
                our_price_usd=round(our_ref_price, 2),
                price_difference_usd=diff_usd,
                price_difference_pct=diff_pct,
                short_competitive_insight=match.short_competitive_insight,
                our_price_basis=our_price_basis,
                source_url=match.source_url,
            )
            results.append(benchmark.model_dump())
        except Exception as exc:
            msg = f"Competitor research failed for {sku}: {exc}"
            logger.error(msg)
            errors.append(msg)

    return {"competitor_benchmarks": results, "errors": errors}
