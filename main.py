"""Single CLI entry point for the Benzara E-Commerce AI Agent."""

from __future__ import annotations

import argparse
import logging
import sys

from src.config import Settings
from src.pipeline.graph import build_pipeline_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end AI Agent for e-commerce content, lifestyle images, competitor benchmarking, and sales analysis."
    )
    parser.add_argument(
        "--input",
        default="test_data.xlsx",
        help="Path to the input Excel workbook (default: test_data.xlsx).",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for final JSON, Excel, and Markdown deliverables (default: output).",
    )
    parser.add_argument(
        "--images-dir",
        default="images",
        help="Directory for generated lifestyle images named by SKU (default: images).",
    )
    parser.add_argument(
        "--image-limit",
        type=int,
        default=None,
        help="Optional cap on number of SKUs for lifestyle image generation (default: all SKUs).",
    )
    parser.add_argument(
        "--competitor-limit",
        type=int,
        default=6,
        help="Number of representative SKUs to benchmark against competitors (default: 6).",
    )
    parser.add_argument(
        "--content-limit",
        type=int,
        default=None,
        help="Optional cap on number of SKUs for content generation (default: all SKUs).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    args = parse_args()

    settings = Settings.from_env(
        input_path=args.input,
        output_dir=args.output_dir,
        images_dir=args.images_dir,
        image_limit=args.image_limit,
        competitor_limit=args.competitor_limit,
        content_limit=args.content_limit,
    )

    if not settings.gemini_api_key:
        logging.error(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your Gemini API key."
        )
        return 1

    app = build_pipeline_graph(settings)
    final_state = app.invoke(
        {
            "input_path": str(settings.input_path),
            "output_dir": str(settings.output_dir),
            "images_dir": str(settings.images_dir),
            "errors": [],
        }
    )

    output_files = final_state.get("output_files", {})
    errors = final_state.get("errors", [])
    logging.info("Pipeline complete. Outputs: %s", output_files)
    if errors:
        logging.warning("Completed with %d warning(s)/error(s).", len(errors))
    return 0


if __name__ == "__main__":
    sys.exit(main())
