"""Pydantic schemas and LangGraph state definitions."""

from __future__ import annotations

from typing import Any, TypedDict

from pydantic import BaseModel, Field


class CartonDimensions(BaseModel):
    """Non-zero product or shipping carton dimensions."""

    carton_index: int
    weight_lbs: float = 0.0
    length_in: float = 0.0
    width_in: float = 0.0
    height_in: float = 0.0
    dim_str: str = ""


class VendorSKU(BaseModel):
    """Cleaned, normalized representation of one row from 'vendor data'."""

    sku: str
    masked_sku: str
    vendor_name: str
    brand: str
    category: str
    color: str
    material_used: str
    assembly_required: str
    bullets: list[str] = Field(default_factory=list)
    image_url: str = ""
    product_cartons: list[CartonDimensions] = Field(default_factory=list)
    shipping_cartons: list[CartonDimensions] = Field(default_factory=list)
    total_product_weight_lbs: float = 0.0
    total_shipping_weight_lbs: float = 0.0
    primary_dimensions_in: str = ""


class AttributePair(BaseModel):
    """Key-value pair for structured product attributes (avoids dict additionalProperties)."""

    name: str
    value: str


class ProductContent(BaseModel):
    """Marketplace-ready generated listing content strictly derived from vendor data."""

    sku: str
    product_title: str = Field(
        description="Clear, marketplace-ready product title derived strictly from vendor attributes and bullets."
    )
    product_description: str = Field(
        description="Cohesive, polished e-commerce product description with no hallucinated claims or truncated sentences."
    )
    key_features: list[str] = Field(
        min_length=5,
        max_length=5,
        description="Exactly 5 concise, high-impact bullet features derived strictly from vendor copy.",
    )
    important_attributes: list[AttributePair] = Field(
        description="Key structured listing attributes: Color, Material, Assembly Required, Dimensions, Product Weight, Shipping Weight, Brand, Category, plus notable extras."
    )
    source_mode: str = Field(
        default="gemini",
        description="'gemini' when generated via Gemini API, or error/fallback marker.",
    )


class LifestyleImageResult(BaseModel):
    """Result of lifestyle image generation for a single SKU."""

    sku: str
    source_image_url: str
    output_path: str | None = None
    status: str  # "generated", "skipped_limit", "failed"
    prompt_used: str = ""
    error: str | None = None


class CompetitorBenchmark(BaseModel):
    """Structured competitor benchmarking entry for a SKU."""

    sku: str
    product_summary: str
    competitor_product: str = Field(description="Comparable competitor product name.")
    marketplace_or_website: str = Field(description="Retailer or marketplace (e.g., Wayfair, Amazon, Home Depot).")
    competitor_price_usd: float = Field(description="Competitor listing price in USD.")
    our_price_usd: float = Field(description="Derived reference price in USD.")
    price_difference_usd: float = Field(description="our_price_usd - competitor_price_usd.")
    price_difference_pct: float = Field(description="Percentage difference relative to competitor price.")
    short_competitive_insight: str = Field(description="Concise 1-2 sentence competitive positioning insight.")
    our_price_basis: str = Field(description="How our_price_usd was derived from sales data.")
    source_url: str = Field(default="", description="Reference URL if returned by Google Search grounding.")


class SKUSalesMetric(BaseModel):
    """Aggregated sales metric for a Masked SKU."""

    masked_sku: str
    item_name: str
    units_sold: int
    total_sales_usd: float
    order_lines: int
    avg_unit_price_usd: float


class SalesAnalysisReport(BaseModel):
    """Complete sales analysis output derived from 'sales data'."""

    date_range_start: str
    date_range_end: str
    raw_row_count: int
    realized_row_count: int
    excluded_cancelled_rows: int
    excluded_pending_rows: int
    zero_amount_processed_rows: int
    unmapped_carrier_rows: int
    total_sales_usd: float
    units_sold: int
    unique_skus_sold: int
    median_unit_price_usd: float
    mean_unit_price_usd: float
    cancelled_value_usd: float
    pending_value_usd: float
    status_breakdown: dict[str, dict[str, Any]]
    carrier_breakdown: dict[str, dict[str, Any]]
    vendor_channel_breakdown: dict[str, dict[str, Any]]
    top_performing_skus: list[SKUSalesMetric]
    low_and_non_moving_skus: list[SKUSalesMetric]
    zero_realized_cancelled_only_skus: list[str]
    business_insights: list[str]
    filtering_methodology: str


class PipelineState(TypedDict, total=False):
    """Shared LangGraph state passed between pipeline nodes."""

    input_path: str
    output_dir: str
    images_dir: str
    vendor_skus: list[dict[str, Any]]
    sales_cleaning_notes: dict[str, Any]
    sales_df_records: list[dict[str, Any]]
    sales_analysis: dict[str, Any]
    generated_content: list[dict[str, Any]]
    lifestyle_images: list[dict[str, Any]]
    competitor_benchmarks: list[dict[str, Any]]
    output_files: dict[str, str]
    errors: list[str]
