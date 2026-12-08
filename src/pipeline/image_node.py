"""Downloads product photos and generates SKU-named lifestyle images."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFilter

from src.config import Settings
from src.schemas import LifestyleImageResult, PipelineState
from src.utils.gemini_client import GeminiClient
from src.utils.retry import run_with_retry

logger = logging.getLogger(__name__)


def _download_image(url: str, timeout: float = 30.0) -> tuple[bytes, str]:
    """Download product image and normalize to PNG/JPEG bytes."""

    def _fetch() -> bytes:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.content

    raw = run_with_retry(_fetch, max_attempts=3)
    img = Image.open(BytesIO(raw)).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), "image/jpeg"


def _build_lifestyle_prompt(sku_data: dict[str, Any]) -> str:
    """Create a tailored interior-design prompt that preserves the product appearance."""
    bullets = sku_data.get("bullets", [])
    lead_desc = bullets[0] if bullets else sku_data.get("category", "furniture piece")
    color = sku_data.get("color", "")
    material = sku_data.get("material_used", "")
    return (
        f"Place the exact furniture product shown in the reference image ({lead_desc}; "
        f"color: {color}; material: {material}) into a realistic, warmly lit modern residential "
        "living space. Keep the product's exact shape, proportions, color, upholstery/finish, "
        "hardware, and structural details faithful to the reference image. Use natural daylight "
        "through a window, tasteful complementary decor (rug, indoor plant, subtle wall art), "
        "photorealistic editorial interior photography, 4:3 framing, no text or watermarks."
    )


def _render_studio_fallback(ref_bytes: bytes) -> bytes:
    """Create a clean studio-lifestyle room composite preserving the exact product image."""
    w, h = 1200, 900
    canvas = Image.new("RGB", (w, h), (242, 238, 232))
    draw = ImageDraw.Draw(canvas)

    # Subtle warm wall-to-floor horizon
    for y in range(int(h * 0.64)):
        shade = int(244 - (y / (h * 0.64)) * 12)
        draw.line([(0, y), (w, y)], fill=(shade, shade - 4, shade - 10))
    draw.rectangle([(0, int(h * 0.64)), (w, h)], fill=(214, 203, 189))
    draw.line([(0, int(h * 0.64)), (w, int(h * 0.64))], fill=(196, 184, 169), width=2)

    prod = Image.open(BytesIO(ref_bytes)).convert("RGBA")
    # Make near-white studio background transparent so product sits naturally in the room
    datas = prod.getdata()
    new_data = []
    for r, g, b, a in datas:
        if r > 242 and g > 242 and b > 242:
            new_data.append((r, g, b, 0))
        else:
            new_data.append((r, g, b, a))
    prod.putdata(new_data)

    max_w, max_h = int(w * 0.68), int(h * 0.68)
    prod.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    px = (w - prod.width) // 2
    py = int(h * 0.80) - prod.height

    # Soft floor shadow
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.ellipse(
        [px + 20, py + prod.height - 28, px + prod.width - 20, py + prod.height + 18],
        fill=(60, 50, 40, 75),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), shadow)
    canvas.paste(prod, (px, py), prod)

    out = BytesIO()
    canvas.convert("RGB").save(out, format="PNG")
    return out.getvalue()


def generate_images_node(state: PipelineState, settings: Settings) -> PipelineState:
    """Download source product images and generate lifestyle scenes saved by SKU."""
    gemini = GeminiClient(settings)
    images_dir = Path(state.get("images_dir", settings.images_dir))
    images_dir.mkdir(parents=True, exist_ok=True)

    vendor_skus: list[dict[str, Any]] = state.get("vendor_skus", [])
    limit = settings.image_limit
    results: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))
    image_quota_exhausted = False

    for idx, sku_data in enumerate(vendor_skus, start=1):
        sku = sku_data["sku"]
        url = sku_data.get("image_url", "")

        if limit is not None and idx > limit:
            results.append(
                LifestyleImageResult(
                    sku=sku,
                    source_image_url=url,
                    status="skipped_limit",
                ).model_dump()
            )
            continue

        if not url:
            results.append(
                LifestyleImageResult(
                    sku=sku,
                    source_image_url="",
                    status="failed",
                    error="Missing Image URL 1",
                ).model_dump()
            )
            continue

        out_path = images_dir / f"{sku}.png"
        prompt = _build_lifestyle_prompt(sku_data)
        logger.info("[%d/%d] Generating lifestyle image for SKU %s", idx, len(vendor_skus), sku)

        try:
            ref_bytes, mime_type = _download_image(url, timeout=settings.request_timeout_sec)
            status = "generated"
            if not image_quota_exhausted:
                try:
                    gen_bytes = gemini.generate_lifestyle_image(
                        prompt=prompt,
                        reference_image_bytes=ref_bytes,
                        reference_mime_type=mime_type,
                        aspect_ratio="4:3",
                    )
                except Exception as gen_exc:
                    if any(k in str(gen_exc) for k in ("429", "RESOURCE_EXHAUSTED", "timed out")):
                        image_quota_exhausted = True
                    logger.warning(
                        "Gemini image generation unavailable for %s (%s); using studio composite fallback.",
                        sku,
                        str(gen_exc)[:120],
                    )
                    gen_bytes = _render_studio_fallback(ref_bytes)
                    status = "generated_studio_fallback"
            else:
                gen_bytes = _render_studio_fallback(ref_bytes)
                status = "generated_studio_fallback"

            img = Image.open(BytesIO(gen_bytes))
            img.save(out_path, format="PNG")
            results.append(
                LifestyleImageResult(
                    sku=sku,
                    source_image_url=url,
                    output_path=str(out_path),
                    status=status,
                    prompt_used=prompt,
                ).model_dump()
            )
        except Exception as exc:
            msg = f"Image generation failed for {sku}: {exc}"
            logger.error(msg)
            errors.append(msg)
            results.append(
                LifestyleImageResult(
                    sku=sku,
                    source_image_url=url,
                    status="failed",
                    prompt_used=prompt,
                    error=str(exc),
                ).model_dump()
            )

    return {"lifestyle_images": results, "errors": errors}
