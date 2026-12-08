"""LangGraph orchestration wiring all 6 pipeline nodes end-to-end."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from src.config import Settings
from src.pipeline.competitor_node import research_competitors_node
from src.pipeline.content_node import generate_content_node
from src.pipeline.export_node import export_outputs_node
from src.pipeline.image_node import generate_images_node
from src.pipeline.ingest import ingest_data_node
from src.pipeline.sales_node import analyse_sales_node
from src.schemas import PipelineState


def build_pipeline_graph(settings: Settings):
    """Compile the end-to-end LangGraph StateGraph."""
    graph = StateGraph(PipelineState)

    graph.add_node("ingest_data", ingest_data_node)
    graph.add_node("analyse_sales", partial(analyse_sales_node, settings=settings))
    graph.add_node("generate_content", partial(generate_content_node, settings=settings))
    graph.add_node("research_competitors", partial(research_competitors_node, settings=settings))
    graph.add_node("generate_images", partial(generate_images_node, settings=settings))
    graph.add_node("export_outputs", partial(export_outputs_node, settings=settings))

    # Sales analysis runs before competitor research so derived reference pricing is available
    graph.add_edge(START, "ingest_data")
    graph.add_edge("ingest_data", "analyse_sales")
    graph.add_edge("analyse_sales", "generate_content")
    graph.add_edge("generate_content", "research_competitors")
    graph.add_edge("research_competitors", "generate_images")
    graph.add_edge("generate_images", "export_outputs")
    graph.add_edge("export_outputs", END)

    return graph.compile()
