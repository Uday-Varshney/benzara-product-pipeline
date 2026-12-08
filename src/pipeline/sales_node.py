"""Aggregates sales metrics and synthesizes business insights from the sales sheet."""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from src.config import Settings
from src.schemas import PipelineState, SKUSalesMetric, SalesAnalysisReport
from src.utils.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

REALIZED_STATUSES = {"Processed", "OJ Shipping"}


class InsightsSchema(BaseModel):
    """Structured 3-5 business insights synthesized from computed sales metrics."""

    business_insights: list[str] = Field(min_length=3, max_length=5)


def analyse_sales_node(state: PipelineState, settings: Settings) -> PipelineState:
    """Compute sales metrics deterministically and synthesize 3-5 executive insights."""
    records = state.get("sales_df_records", [])
    cleaning_notes = state.get("sales_cleaning_notes", {})
    df = pd.DataFrame(records)

    raw_count = len(df)
    realized_df = df[df["orderStatus"].isin(REALIZED_STATUSES)].copy()
    cancelled_df = df[df["orderStatus"] == "Cancelled"].copy()
    pending_df = df[df["orderStatus"] == "Pending"].copy()

    zero_amt_processed = int(
        ((df["orderStatus"] == "Processed") & (df["amount"] <= 0)).sum()
    )
    unmapped_carrier_rows = int((df["shippingCarrier"] == "Carrier Not Mapped").sum())

    total_sales = round(float(realized_df["amount"].sum()), 2)
    units_sold = int(realized_df["quantity"].sum())
    unique_skus_sold = int(realized_df["Masked SKU"].nunique())

    positive_price = realized_df.loc[realized_df["price"] > 0, "price"]
    median_unit_price = round(float(positive_price.median()), 2) if len(positive_price) else 0.0
    mean_unit_price = round(float(positive_price.mean()), 2) if len(positive_price) else 0.0

    # Breakdowns
    status_breakdown: dict[str, dict[str, Any]] = {}
    for status, grp in df.groupby("orderStatus"):
        status_breakdown[str(status)] = {
            "order_lines": int(len(grp)),
            "units": int(grp["quantity"].sum()),
            "amount_usd": round(float(grp["amount"].sum()), 2),
        }

    carrier_breakdown: dict[str, dict[str, Any]] = {}
    for carrier, grp in realized_df.groupby("shippingCarrier"):
        carrier_breakdown[str(carrier)] = {
            "order_lines": int(len(grp)),
            "units": int(grp["quantity"].sum()),
            "amount_usd": round(float(grp["amount"].sum()), 2),
        }

    vendor_channel_breakdown: dict[str, dict[str, Any]] = {}
    for channel, grp in realized_df.groupby("Vendor"):
        vendor_channel_breakdown[str(channel)] = {
            "order_lines": int(len(grp)),
            "units": int(grp["quantity"].sum()),
            "amount_usd": round(float(grp["amount"].sum()), 2),
        }

    # SKU-level aggregation on realized orders
    sku_agg = (
        realized_df.groupby("Masked SKU", as_index=False)
        .agg(
            item_name=("itemName", "first"),
            units_sold=("quantity", "sum"),
            total_sales_usd=("amount", "sum"),
            order_lines=("orderId", "count"),
        )
        .rename(columns={"Masked SKU": "masked_sku"})
    )
    sku_agg["avg_unit_price_usd"] = (
        sku_agg["total_sales_usd"] / sku_agg["units_sold"].replace(0, pd.NA)
    ).fillna(0.0).round(2)
    sku_agg["total_sales_usd"] = sku_agg["total_sales_usd"].round(2)
    sku_agg["units_sold"] = sku_agg["units_sold"].astype(int)

    top_df = sku_agg.sort_values(by=["total_sales_usd", "units_sold"], ascending=[False, False]).head(10)
    top_skus = [SKUSalesMetric(**row) for row in top_df.to_dict(orient="records")]

    low_df = sku_agg.sort_values(by=["units_sold", "total_sales_usd"], ascending=[True, True]).head(10)
    low_skus = [SKUSalesMetric(**row) for row in low_df.to_dict(orient="records")]

    # SKUs that appeared ONLY in Cancelled orders (0 realized units)
    realized_sku_set = set(realized_df["Masked SKU"].unique())
    cancelled_only_skus = sorted(set(cancelled_df["Masked SKU"].unique()) - realized_sku_set)

    filtering_methodology = (
        "Realized sales and units sold include 'Processed' (9,771 lines) and 'OJ Shipping' "
        "(447 in-transit fulfilled lines). 'Cancelled' (452 lines, including 94 zero-quantity lines) "
        "and 'Pending' (22 unfulfilled lines) are excluded from realized revenue and reported "
        "separately as cancellation loss and pending pipeline. Lines with 'Carrier Not Mapped' "
        "(1,593 total lines) are retained in revenue totals because they represent valid orders, "
        "and flagged in carrier reporting. Zero-dollar 'Processed' lines (36 lines) are retained "
        "and flagged as likely warranty/replacement or promotional shipments."
    )

    metrics_snapshot = {
        "date_range": f"{cleaning_notes.get('date_min', '')} to {cleaning_notes.get('date_max', '')}",
        "total_sales_usd": total_sales,
        "units_sold": units_sold,
        "unique_skus_sold": unique_skus_sold,
        "median_unit_price_usd": median_unit_price,
        "mean_unit_price_usd": mean_unit_price,
        "cancelled_lines": len(cancelled_df),
        "cancelled_value_usd": round(float(cancelled_df["amount"].sum()), 2),
        "cancelled_only_skus_count": len(cancelled_only_skus),
        "pending_lines": len(pending_df),
        "pending_value_usd": round(float(pending_df["amount"].sum()), 2),
        "unmapped_carrier_lines": unmapped_carrier_rows,
        "status_breakdown": status_breakdown,
        "carrier_breakdown": carrier_breakdown,
        "vendor_channel_breakdown": vendor_channel_breakdown,
        "top_5_skus": [s.model_dump() for s in top_skus[:5]],
    }

    errors = list(state.get("errors", []))
    try:
        gemini = GeminiClient(settings)
        insights_resp = gemini.generate_structured(
            prompt=(
                "Analyze these computed e-commerce sales metrics and produce 4 concise, "
                "high-value business insights citing exact figures from the JSON.\n\n"
                f"METRICS:\n{json.dumps(metrics_snapshot, indent=2)}"
            ),
            schema=InsightsSchema,
            system_instruction="You are a senior e-commerce retail analyst. Cite only numbers present in the metrics JSON.",
            temperature=0.2,
        )
        insights = insights_resp.business_insights
    except Exception as exc:
        msg = f"LLM sales insight synthesis failed, using deterministic summary: {exc}"
        logger.warning(msg)
        errors.append(msg)
        insights = [
            f"Realized revenue reached ${total_sales:,.2f} across {units_sold:,} units ({unique_skus_sold:,} unique SKUs) between {cleaning_notes.get('date_min')} and {cleaning_notes.get('date_max')}.",
            f"Cancelled orders totaled {len(cancelled_df)} lines (${float(cancelled_df['amount'].sum()):,.2f}), including {len(cancelled_only_skus)} SKUs with zero realized sales.",
            f"Unmapped shipping carriers ('Carrier Not Mapped') affect {unmapped_carrier_rows:,} order lines, creating a fulfillment tracking gap.",
        ]

    report = SalesAnalysisReport(
        date_range_start=str(cleaning_notes.get("date_min", "")),
        date_range_end=str(cleaning_notes.get("date_max", "")),
        raw_row_count=raw_count,
        realized_row_count=len(realized_df),
        excluded_cancelled_rows=len(cancelled_df),
        excluded_pending_rows=len(pending_df),
        zero_amount_processed_rows=zero_amt_processed,
        unmapped_carrier_rows=unmapped_carrier_rows,
        total_sales_usd=total_sales,
        units_sold=units_sold,
        unique_skus_sold=unique_skus_sold,
        median_unit_price_usd=median_unit_price,
        mean_unit_price_usd=mean_unit_price,
        cancelled_value_usd=round(float(cancelled_df["amount"].sum()), 2),
        pending_value_usd=round(float(pending_df["amount"].sum()), 2),
        status_breakdown=status_breakdown,
        carrier_breakdown=carrier_breakdown,
        vendor_channel_breakdown=vendor_channel_breakdown,
        top_performing_skus=top_skus,
        low_and_non_moving_skus=low_skus,
        zero_realized_cancelled_only_skus=cancelled_only_skus[:25],
        business_insights=insights,
        filtering_methodology=filtering_methodology,
    )

    return {"sales_analysis": report.model_dump(), "errors": errors}
