"""Pydantic schemas for structured documents, layout blocks, summaries, and QA."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class WordToken(BaseModel):
    text: str
    bbox: List[int] = Field(..., description="Pixel bbox [x1, y1, x2, y2]")
    bbox_norm: List[int] = Field(..., description="LayoutLMv3 normalized bbox [x1, y1, x2, y2] in 0..1000")
    confidence: float = 1.0
    line_id: int = 0
    block_id: Optional[str] = None
    entity_label: Optional[str] = None


class LayoutBlock(BaseModel):
    id: str
    page_number: int
    reading_order: int
    block_type: str = Field(..., description="title | header | paragraph | list_item | key_value | table_row | footer")
    text: str
    bbox: List[int]
    bbox_norm: List[int]
    confidence: float = 1.0
    word_count: int = 0
    column_index: int = 0
    importance_score: float = 0.0
    layoutlm_norm: Optional[float] = None
    key: Optional[str] = None
    value: Optional[str] = None
    entity_label: Optional[str] = None


class KeyValuePair(BaseModel):
    key: str
    value: str
    page_number: int
    block_id: str
    bbox: List[int]
    bbox_norm: List[int]
    confidence: float = 1.0


class TableCandidate(BaseModel):
    table_id: str
    page_number: int
    rows: List[List[str]]
    bbox: List[int]
    bbox_norm: List[int]


class PageData(BaseModel):
    page_number: int
    source_filename: str
    image_filename: str
    width: int
    height: int
    ocr_engine_used: str
    raw_text: str
    ordered_text: str
    word_count: int
    layoutlmv3_processed: bool = False
    layoutlmv3_model: Optional[str] = None
    layoutlmv3_stats: Dict[str, Any] = Field(default_factory=dict)
    tokens: List[WordToken] = Field(default_factory=list)
    blocks: List[LayoutBlock] = Field(default_factory=list)
    key_values: List[KeyValuePair] = Field(default_factory=list)
    tables: List[TableCandidate] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    model_used: str
    method: str
    overview: str
    key_points: List[str] = Field(default_factory=list)
    section_summaries: List[Dict[str, Any]] = Field(default_factory=list)
    metadata_highlights: List[Dict[str, str]] = Field(default_factory=list)
    stats: Dict[str, Any] = Field(default_factory=dict)


class StructuredDocument(BaseModel):
    doc_id: str
    title: str
    created_at: str
    source_files: List[str]
    page_count: int
    total_words: int
    layout_model_used: str
    ocr_engines_used: List[str]
    offline_mode: bool
    processing_time_sec: float
    pages: List[PageData] = Field(default_factory=list)
    key_values: List[KeyValuePair] = Field(default_factory=list)
    combined_text: str = ""
    summary: Optional[DocumentSummary] = None
    export_paths: Dict[str, str] = Field(default_factory=dict)


class QACitation(BaseModel):
    page_number: int
    block_id: str
    block_type: str
    bbox: List[int]
    bbox_norm: List[int]
    snippet: str
    score: float


class QAResponse(BaseModel):
    doc_id: str
    question: str
    answer: str
    confidence: float
    model_used: str
    method: str
    citations: List[QACitation] = Field(default_factory=list)
    alternative_answers: List[Dict[str, Any]] = Field(default_factory=list)


class QARequest(BaseModel):
    question: str
    doc_id: Optional[str] = None
    doc_ids: Optional[List[str]] = None
    top_k: int = 4


class SummarizeRequest(BaseModel):
    max_sentences: int = 5
    style: str = "balanced"  # concise | balanced | detailed


class ModelSettingsUpdate(BaseModel):
    offline_mode: Optional[bool] = None
    device: Optional[str] = None
    layout_model: Optional[str] = None
    ocr_engine: Optional[str] = None
    summarization_model: Optional[str] = None
    qa_model: Optional[str] = None
    custom_layout_model_id: Optional[str] = None
    custom_summarization_model_id: Optional[str] = None
    custom_qa_model_id: Optional[str] = None
