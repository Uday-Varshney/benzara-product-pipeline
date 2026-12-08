# Benzara E-Commerce Automation Agent

Automated pipeline for the AI Engineer screening test (Track A: Python + LangGraph + Google Gemini).

Given `test_data.xlsx`, a single run ingests both sheets, cleans the raw vendor and order data in-memory, and outputs marketplace listings, lifestyle images, competitor benchmarks, and a sales report.

## Stack & Design Choices

- **Orchestration:** LangGraph (`StateGraph`) so each stage has typed state and isolated error handling.
- **LLM & Vision:** `google-genai` SDK (`gemini-3.5-flash-lite` for structured JSON copy/insights, `gemini-nano-banana-2.1` for lifestyle image generation, plus Google Search grounding for competitor lookups).
- **Data & Schemas:** Pandas + OpenPyXL for Excel ingestion/export, Pydantic v2 for strict output schemas, Tenacity for exponential backoff on transient failures.

A couple of practical choices made after inspecting the data and testing against the Gemini Developer API:
- **Sales runs before competitor benchmarking.** Since `vendor data` has no price column and shares no SKU IDs with `sales data`, running sales analysis first gives us an empirical median unit price (`$152.37`) from realized orders to use as `"Our price"` instead of hardcoding a guess.
- **Avoid `dict[str, str]` in Gemini `response_schema`.** The Gemini Developer API rejects JSON schemas containing `additionalProperties`, so `ProductContent.important_attributes` uses a list of `AttributePair(name, value)` objects instead of a raw dict.
- **Fail-fast + quota caching on `429`.** On free-tier API keys, `google_search` grounding and `gemini-nano-banana-2.1` can return `429 RESOURCE_EXHAUSTED` and trigger long SDK retry sleeps. The client caps `HttpRetryOptions(attempts=1)` and wraps `interactions.create` with a timeout, then falls back cleanly (structured model estimates for competitors; local Pillow studio compositing for lifestyle images) so the full pipeline still completes without hanging. On a paid-tier key, both live search and `gemini-nano-banana-2.1` run automatically.

## Pipeline Flow

`ingest_data` -> `analyse_sales` -> `generate_content` -> `research_competitors` -> `generate_images` -> `export_outputs`

- `src/pipeline/ingest.py` — Reads `test_data.xlsx` directly, strips/deduplicates ragged `Bullet 1`–`Bullet 20` columns, drops zero-valued carton slots, and parses Excel serial dates.
- `src/pipeline/sales_node.py` — Computes realized revenue/units, SKU rankings, carrier/channel breakdowns, and synthesizes 4 business insights.
- `src/pipeline/content_node.py` — Generates titles, descriptions, 5 key features, and attribute lists grounded strictly in vendor fields.
- `src/pipeline/competitor_node.py` — Picks 6 diverse SKUs across product types and benchmarks them against US furniture marketplaces.
- `src/pipeline/image_node.py` — Fetches `Image URL 1` and produces `images/{SKU}.png` for each SKU.
- `src/pipeline/export_node.py` — Writes `output/final_report.json`, `output/final_report.xlsx`, and `output/final_report.md`.

## Setup & Usage

Requires Python 3.11+ (tested on 3.13) and `uv` (or `pip`).

```bash
uv sync
cp .env.example .env
```

Add your key to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_TEXT_MODEL=gemini-3.5-flash-lite
GEMINI_IMAGE_MODEL=gemini-nano-banana-2.1
```

Run the full pipeline from one command:

```bash
uv run python main.py --input test_data.xlsx
```

Useful CLI flags:
- `--image-limit 5` — Limit image generation to the first N SKUs (default: all 25)
- `--competitor-limit 6` — Number of representative SKUs to benchmark (default: 6)
- `--content-limit N` — Limit content generation to N SKUs (default: all 25)
- `--output-dir` / `--images-dir` — Override output directories

## Data Cleaning & Assumptions

1. **No shared SKUs between sheets:** `vendor data` (25 SKUs) and `sales data` (10,692 order lines, 3,343 unique `Masked SKU`s from `2025-07-02` to `2025-09-01`) are disjoint, so they are processed as separate datasets aside from deriving the reference price.
2. **Ragged vendor copy & cartons:** Blank bullets are dropped and duplicates removed; zero-valued `Weight1..7` and `Ship Weight1..8` entries are ignored when summing product/shipping weights.
3. **Order status filtering:**
   - Included in realized totals (`$2,667,260.23` across `12,281` units): `Processed` (9,771 lines) and `OJ Shipping` (447 in-transit fulfilled lines).
   - Excluded from realized totals and reported separately: `Cancelled` (452 lines / `$143,191.49`, including 94 zero-qty lines) and `Pending` (22 lines / `$12,412.88`).
   - Flagged as data-hygiene items: 36 zero-dollar `Processed` lines (likely replacements/promos) and 1,593 `Carrier Not Mapped` lines (kept in revenue since orders are valid).
4. **Non-moving SKUs:** Along with the lowest-volume realized SKUs (1 unit sold), the report flags 142 SKUs that appeared only in `Cancelled` orders (0 realized units).
5. **Reference price (`$152.37`):** Derived from the median unit price of realized `sales data` lines and documented in `our_price_basis` on each competitor record.
