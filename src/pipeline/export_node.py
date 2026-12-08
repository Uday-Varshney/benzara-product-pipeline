"""Writes the final JSON, Excel, and Markdown deliverables to the output directory."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings
from src.schemas import PipelineState

logger = logging.getLogger(__name__)


def _write_excel_deliverable(
    out_xlsx: Path,
    content_rows: list[dict[str, Any]],
    competitor_rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
    sales: dict[str, Any],
) -> None:
    """Write a multi-sheet Excel deliverable for non-technical reviewers."""
    content_flat = []
    for item in content_rows:
        attrs = item.get("important_attributes", [])
        if isinstance(attrs, dict):
            attr_str = "; ".join(f"{k}: {v}" for k, v in attrs.items())
        else:
            attr_str = "; ".join(f"{a.get('name', '')}: {a.get('value', '')}" for a in attrs)
        features = item.get("key_features", [])
        content_flat.append(
            {
                "SKU": item.get("sku", ""),
                "Product Title": item.get("product_title", ""),
                "Product Description": item.get("product_description", ""),
                "Key Feature 1": features[0] if len(features) > 0 else "",
                "Key Feature 2": features[1] if len(features) > 1 else "",
                "Key Feature 3": features[2] if len(features) > 2 else "",
                "Key Feature 4": features[3] if len(features) > 3 else "",
                "Key Feature 5": features[4] if len(features) > 4 else "",
                "Important Attributes": attr_str,
                "Source Mode": item.get("source_mode", ""),
            }
        )

    sales_summary_rows = [
        {"Metric": "Date Range", "Value": f"{sales.get('date_range_start')} to {sales.get('date_range_end')}"},
        {"Metric": "Raw Order Lines", "Value": sales.get("raw_row_count")},
        {"Metric": "Realized Order Lines (Processed + OJ Shipping)", "Value": sales.get("realized_row_count")},
        {"Metric": "Excluded Cancelled Lines", "Value": sales.get("excluded_cancelled_rows")},
        {"Metric": "Excluded Pending Lines", "Value": sales.get("excluded_pending_rows")},
        {"Metric": "Zero-Amount Processed Lines", "Value": sales.get("zero_amount_processed_rows")},
        {"Metric": "Unmapped Carrier Lines", "Value": sales.get("unmapped_carrier_rows")},
        {"Metric": "Total Sales (USD)", "Value": sales.get("total_sales_usd")},
        {"Metric": "Units Sold", "Value": sales.get("units_sold")},
        {"Metric": "Unique SKUs Sold", "Value": sales.get("unique_skus_sold")},
        {"Metric": "Median Unit Price (USD)", "Value": sales.get("median_unit_price_usd")},
        {"Metric": "Mean Unit Price (USD)", "Value": sales.get("mean_unit_price_usd")},
        {"Metric": "Cancelled Order Value (USD)", "Value": sales.get("cancelled_value_usd")},
        {"Metric": "Pending Pipeline Value (USD)", "Value": sales.get("pending_value_usd")},
    ]

    insights_rows = [
        {"Insight #": i + 1, "Business Insight": text}
        for i, text in enumerate(sales.get("business_insights", []))
    ]

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        pd.DataFrame(content_flat).to_excel(writer, sheet_name="Product Content", index=False)
        pd.DataFrame(competitor_rows).to_excel(writer, sheet_name="Competitor Analysis", index=False)
        pd.DataFrame(sales_summary_rows).to_excel(writer, sheet_name="Sales Summary", index=False)
        pd.DataFrame(sales.get("top_performing_skus", [])).to_excel(
            writer, sheet_name="Top Performing SKUs", index=False
        )
        pd.DataFrame(sales.get("low_and_non_moving_skus", [])).to_excel(
            writer, sheet_name="Low Moving SKUs", index=False
        )
        pd.DataFrame(insights_rows).to_excel(writer, sheet_name="Business Insights", index=False)
        pd.DataFrame(image_rows).to_excel(writer, sheet_name="Lifestyle Images", index=False)


def _write_markdown_report(
    out_md: Path,
    content_rows: list[dict[str, Any]],
    competitor_rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
    sales: dict[str, Any],
    errors: list[str],
) -> None:
    """Write a clean human-readable executive report in Markdown."""
    lines: list[str] = [
        "# Benzara E-Commerce AI Agent — Pipeline Output Report",
        "",
        "## 1. Sales Analysis Summary",
        f"- **Date Range:** {sales.get('date_range_start')} to {sales.get('date_range_end')}",
        f"- **Total Sales (Realized):** ${sales.get('total_sales_usd', 0):,.2f}",
        f"- **Units Sold (Realized):** {sales.get('units_sold', 0):,}",
        f"- **Unique SKUs Sold:** {sales.get('unique_skus_sold', 0):,}",
        f"- **Median / Mean Unit Price:** ${sales.get('median_unit_price_usd', 0):,.2f} / ${sales.get('mean_unit_price_usd', 0):,.2f}",
        f"- **Excluded Cancelled Orders:** {sales.get('excluded_cancelled_rows', 0)} lines (${sales.get('cancelled_value_usd', 0):,.2f})",
        f"- **Excluded Pending Orders:** {sales.get('excluded_pending_rows', 0)} lines (${sales.get('pending_value_usd', 0):,.2f})",
        "",
        "### Filtering & Data Hygiene Methodology",
        sales.get("filtering_methodology", ""),
        "",
        "### Key Business Insights",
    ]
    for i, insight in enumerate(sales.get("business_insights", []), start=1):
        lines.append(f"{i}. {insight}")

    lines.extend(["", "## 2. Competitor Benchmarking", ""])
    if competitor_rows:
        lines.append("| SKU | Competitor Product | Marketplace | Competitor Price | Our Price | Diff | Insight |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for c in competitor_rows:
            lines.append(
                f"| {c.get('sku')} | {c.get('competitor_product')} | {c.get('marketplace_or_website')} | "
                f"${c.get('competitor_price_usd', 0):,.2f} | ${c.get('our_price_usd', 0):,.2f} | "
                f"${c.get('price_difference_usd', 0):+,.2f} ({c.get('price_difference_pct', 0):+.1f}%) | "
                f"{c.get('short_competitive_insight')} |"
            )
    else:
        lines.append("_No competitor records generated._")

    gen_imgs = [r for r in image_rows if str(r.get("status", "")).startswith("generated")]
    lines.extend([
        "",
        "## 3. Lifestyle Image Generation",
        f"- **Generated:** {len(gen_imgs)} / {len(image_rows)} SKUs",
        "",
    ])
    for r in gen_imgs:
        lines.append(f"- `{r.get('sku')}` → `{r.get('output_path')}`")

    lines.extend([
        "",
        "## 4. Product Content Generation",
        f"- **Generated Listings:** {len(content_rows)} SKUs",
        "",
    ])
    for item in content_rows[:5]:
        lines.append(f"### {item.get('sku')} — {item.get('product_title')}")
        lines.append(item.get("product_description", ""))
        lines.append("")
        for feat in item.get("key_features", []):
            lines.append(f"- {feat}")
        lines.append("")

    if errors:
        lines.extend(["## 5. Pipeline Warnings / Errors", ""])
        for err in errors:
            lines.append(f"- {err}")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def export_outputs_node(state: PipelineState, settings: Settings) -> PipelineState:
    """Persist JSON, Excel, and Markdown deliverables into /output."""
    output_dir = Path(state.get("output_dir", settings.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    content_rows = state.get("generated_content", [])
    competitor_rows = state.get("competitor_benchmarks", [])
    image_rows = state.get("lifestyle_images", [])
    sales = state.get("sales_analysis", {})
    errors = state.get("errors", [])

    out_json = output_dir / "final_report.json"
    out_xlsx = output_dir / "final_report.xlsx"
    out_md = output_dir / "final_report.md"

    payload = {
        "input_path": state.get("input_path"),
        "sales_cleaning_notes": state.get("sales_cleaning_notes", {}),
        "product_content": content_rows,
        "lifestyle_images": image_rows,
        "competitor_analysis": competitor_rows,
        "sales_analysis": sales,
        "errors": errors,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_excel_deliverable(out_xlsx, content_rows, competitor_rows, image_rows, sales)
    _write_markdown_report(out_md, content_rows, competitor_rows, image_rows, sales, errors)

    logger.info("Exported deliverables to %s", output_dir)
    return {
        "output_files": {
            "json": str(out_json),
            "xlsx": str(out_xlsx),
            "markdown": str(out_md),
        }
    }
