"""Reads the input workbook and cleans both vendor and sales sheets in-memory."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.schemas import CartonDimensions, PipelineState, VendorSKU

logger = logging.getLogger(__name__)


def _clean_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return " ".join(str(value).strip().split())


def _safe_float(value: Any) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _extract_cartons(row: pd.Series, *, shipping: bool) -> list[CartonDimensions]:
    """Extract non-zero carton dimensions from numbered columns (1..8 or 1..7)."""
    prefix = "Ship " if shipping else ""
    max_idx = 8 if shipping else 7
    cartons: list[CartonDimensions] = []
    for idx in range(1, max_idx + 1):
        w = _safe_float(row.get(f"{prefix}Weight{idx}"))
        l = _safe_float(row.get(f"{prefix}Length{idx}"))
        wi = _safe_float(row.get(f"{prefix}Width{idx}"))
        h = _safe_float(row.get(f"{prefix}Height{idx}"))
        dim = "" if shipping else _clean_str(row.get(f"Dim{idx}"))
        if any(val > 0 for val in (w, l, wi, h)) or dim:
            cartons.append(
                CartonDimensions(
                    carton_index=idx,
                    weight_lbs=w,
                    length_in=l,
                    width_in=wi,
                    height_in=h,
                    dim_str=dim or f"{l:g}x{wi:g}x{h:g}",
                )
            )
    return cartons


def _clean_vendor_sheet(df: pd.DataFrame) -> list[VendorSKU]:
    """Normalize ragged bullets, missing attributes, and multi-carton dimensions."""
    bullet_cols = [f"Bullet {i}" for i in range(1, 21) if f"Bullet {i}" in df.columns]
    skus: list[VendorSKU] = []

    for _, row in df.iterrows():
        sku = _clean_str(row.get("SKU"))
        if not sku:
            continue

        # Deduplicate and clean ragged bullet columns while preserving order
        seen_bullets: set[str] = set()
        bullets: list[str] = []
        for col in bullet_cols:
            text = _clean_str(row.get(col))
            if text and text.lower() not in seen_bullets:
                seen_bullets.add(text.lower())
                bullets.append(text)

        product_cartons = _extract_cartons(row, shipping=False)
        shipping_cartons = _extract_cartons(row, shipping=True)

        total_prod_wt = round(sum(c.weight_lbs for c in product_cartons), 2)
        total_ship_wt = round(sum(c.weight_lbs for c in shipping_cartons), 2)
        primary_dim = product_cartons[0].dim_str if product_cartons else ""

        skus.append(
            VendorSKU(
                sku=sku,
                masked_sku=_clean_str(row.get("Masked SKU")) or sku,
                vendor_name=_clean_str(row.get("Vendor1 Name")),
                brand=_clean_str(row.get("Brand")),
                category=_clean_str(row.get("Category")),
                color=_clean_str(row.get("Color")),
                material_used=_clean_str(row.get("Material Used")),
                assembly_required=_clean_str(row.get("Assembly Required")),
                bullets=bullets,
                image_url=_clean_str(row.get("Image URL 1")),
                product_cartons=product_cartons,
                shipping_cartons=shipping_cartons,
                total_product_weight_lbs=total_prod_wt,
                total_shipping_weight_lbs=total_ship_wt,
                primary_dimensions_in=primary_dim,
            )
        )

    return skus


def _clean_sales_sheet(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Clean sales order lines, normalize dates, and record data-hygiene metadata."""
    df = df.copy()
    raw_count = len(df)

    # Parse orderDate (supports Excel serial dates or string dates)
    if pd.api.types.is_numeric_dtype(df["orderDate"]):
        df["order_date_parsed"] = pd.to_datetime(
            df["orderDate"], unit="D", origin="1899-12-30", errors="coerce"
        )
    else:
        df["order_date_parsed"] = pd.to_datetime(df["orderDate"], errors="coerce")

    for col in ("quantity", "price", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for col in ("orderStatus", "shippingCarrier", "Vendor", "vendorType", "Masked SKU", "itemName", "Customer Name"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    df["order_date_str"] = df["order_date_parsed"].dt.strftime("%Y-%m-%d").fillna("")

    cleaning_notes = {
        "raw_row_count": raw_count,
        "status_counts": df["orderStatus"].value_counts().to_dict(),
        "carrier_counts": df["shippingCarrier"].value_counts().to_dict(),
        "unmapped_carrier_rows": int((df["shippingCarrier"] == "Carrier Not Mapped").sum()),
        "zero_or_negative_qty_rows": int((df["quantity"] <= 0).sum()),
        "zero_or_negative_amount_rows": int((df["amount"] <= 0).sum()),
        "date_min": str(df["order_date_str"].min()),
        "date_max": str(df["order_date_str"].max()),
    }

    records = df[
        [
            "order_date_str",
            "orderId",
            "itemName",
            "Masked SKU",
            "quantity",
            "price",
            "amount",
            "Customer Name",
            "orderStatus",
            "shippingCarrier",
            "Vendor",
            "vendorType",
        ]
    ].to_dict(orient="records")

    return records, cleaning_notes


def ingest_data_node(state: PipelineState) -> PipelineState:
    """Read both sheets directly from the Excel workbook and clean them in-pipeline."""
    input_path = Path(state["input_path"])
    if not input_path.exists():
        raise FileNotFoundError(f"Input workbook not found: {input_path}")

    logger.info("Reading workbook directly from %s", input_path)
    vendor_df = pd.read_excel(input_path, sheet_name="vendor data")
    sales_df = pd.read_excel(input_path, sheet_name="sales data")

    vendor_skus = _clean_vendor_sheet(vendor_df)
    sales_records, cleaning_notes = _clean_sales_sheet(sales_df)

    logger.info(
        "Ingested %d vendor SKUs and %d sales order lines (%s to %s).",
        len(vendor_skus),
        len(sales_records),
        cleaning_notes["date_min"],
        cleaning_notes["date_max"],
    )

    return {
        "vendor_skus": [s.model_dump() for s in vendor_skus],
        "sales_df_records": sales_records,
        "sales_cleaning_notes": cleaning_notes,
        "errors": list(state.get("errors", [])),
    }
