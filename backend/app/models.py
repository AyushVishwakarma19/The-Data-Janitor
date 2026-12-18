"""Pydantic schemas for profiling, AI planning, cleaning execution, stats, and API payloads."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


SafetyTier = Literal[
    "SAFE_AUTOMATIC",
    "STATISTICAL_CORRECTION",
    "CONTEXT_DEPENDENT",
    "DESTRUCTIVE",
    "FLAG_ONLY",
]


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    semantic_hint: str = "general"
    is_protected_id: bool = False
    non_null_count: int
    missing_count: int
    missing_pct: float
    string_missing_tokens: int = 0
    unique_count: int
    cardinality_ratio: float = 0.0
    sample_values: List[Any] = Field(default_factory=list)
    min_value: Optional[Any] = None
    max_value: Optional[Any] = None
    mean_value: Optional[float] = None
    median_value: Optional[float] = None
    mode_value: Optional[Any] = None
    std_value: Optional[float] = None
    skewness: Optional[float] = None
    distribution_shape: Optional[str] = None
    has_compact_currency: bool = False
    has_mixed_currencies: bool = False
    has_internal_newlines: bool = False
    has_year_range_pattern: bool = False
    domain_placeholder_candidates: List[str] = Field(default_factory=list)
    sentinel_placeholders: List[str] = Field(default_factory=list)
    pattern_signatures: List[str] = Field(default_factory=list)
    top_values: List[Dict[str, Any]] = Field(default_factory=list)
    anomaly_hints: List[str] = Field(default_factory=list)


class QualityMetrics(BaseModel):
    row_count: int
    column_count: int
    total_cells: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    empty_rows: int
    empty_columns: int
    whitespace_issues: int
    inconsistent_missing_tokens: int
    type_mismatch_columns: int
    outlier_cells: int
    data_quality_score: float
    type_distribution: Dict[str, int] = Field(default_factory=dict)


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    columns: List[ColumnProfile]
    quality: QualityMetrics
    correlation_hints: List[Dict[str, Any]] = Field(default_factory=list)
    missingness_patterns: List[str] = Field(default_factory=list)
    sample_rows: List[Dict[str, Any]] = Field(default_factory=list)


class PlannedOperation(BaseModel):
    operation: str
    target_columns: List[str] = Field(default_factory=list)
    params: Dict[str, Any] = Field(default_factory=dict)
    safety_tier: SafetyTier = "SAFE_AUTOMATIC"
    reason: str = ""
    expected_impact: str = ""
    validation_requirements: str = ""
    risk_level: Literal["safe", "moderate", "review_only"] = "safe"


class CleaningPlan(BaseModel):
    domain: str = "General tabular dataset"
    dataset_summary: str = ""
    column_semantics: Dict[str, str] = Field(default_factory=dict)
    protected_columns: List[str] = Field(default_factory=list)
    operations: List[PlannedOperation] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class OperationLogEntry(BaseModel):
    step_index: int
    detected_issue: str
    affected_column: str
    operation: str
    affected_count: int
    selected_method: Optional[str] = None
    before_samples: List[Any] = Field(default_factory=list)
    after_samples: List[Any] = Field(default_factory=list)
    reason: str
    validation_result: str
    status: Literal["applied", "flagged", "skipped", "failed", "user_edit"] = "applied"
    timestamp: str


FlagCategory = Literal["needs_review", "kept_as_is", "protected_skip"]


class FlaggedIssue(BaseModel):
    id: str
    row_index: Optional[int] = None
    column: str
    issue_type: str
    original_value: Any = None
    message: str
    severity: Literal["info", "warning", "high"] = "warning"
    category: FlagCategory = "needs_review"
    plain_english: str = ""


class ProcessingStageInfo(BaseModel):
    session_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    stage_index: int
    stage_name: str
    progress_pct: int
    ai_mode: Literal["ai", "fallback", "pending"] = "pending"
    ai_notice: str = ""
    error: Optional[str] = None


class NLCommandRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=1000)
    target_type: Literal["dataset", "column", "row", "cell"] = "dataset"
    target_column: Optional[str] = None
    target_row: Optional[int] = None
    confirm_destructive: bool = False


class NLCommandPlan(BaseModel):
    interpreted_intent: str
    operations: List[PlannedOperation] = Field(default_factory=list)
    cannot_execute_reason: Optional[str] = None


class StatQueryPlan(BaseModel):
    metric: Literal[
        "mean",
        "median",
        "mode",
        "min",
        "max",
        "std",
        "sum",
        "count",
        "describe",
        "missing_summary",
        "value_counts",
        "correlation",
        "outliers",
        "dataset_summary",
        "cleaning_summary",
        "readiness_check",
        "column_audit",
        "flag_explanation",
        "provenance_summary",
        "changes_summary",
    ]
    column: Optional[str] = None
    columns: List[str] = Field(default_factory=list)
    top_k: int = 10


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    answer: str
    metric: str
    stats_result: Dict[str, Any] = Field(default_factory=dict)
    chart_data: Optional[Dict[str, Any]] = None
    ai_mode: Literal["ai", "fallback"]
    ai_notice: str = ""


class SessionSummary(BaseModel):
    session_id: str
    dataset_name: str
    original_format: str
    sheet_name: Optional[str] = None
    sheets: List[str] = Field(default_factory=list)
    upload_date: str
    original_rows: int
    original_cols: int
    cleaned_rows: int
    cleaned_cols: int
    status: str
    cleaning_status: str = "ready_to_export"
    detailed_status: Optional[str] = None
    transformations_count: int
    quality_score_before: float
    quality_score_after: float
    ai_mode: str
    ai_provider: str
    ai_model: str
    ai_notice: str


class VerificationProof(BaseModel):
    schema_valid: bool = True
    pandera_version: str = ""
    checks_passed: int = 0
    checks_total: int = 0
    failed_checks: List[Dict[str, Any]] = Field(default_factory=list)
    row_reconciliation: Dict[str, int] = Field(default_factory=dict)
    residual_issues_count: int = 0
    column_contracts: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    verified_at: str = ""
    contract_summary: str = ""


class PipelineTelemetry(BaseModel):
    total_duration_ms: float = 0.0
    llm_calls_count: int = 0
    llm_total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider_attempts: List[str] = Field(default_factory=list)
    pass1_ops_planned: int = 0
    pass2_reflection_ops_planned: int = 0
    safety_gate_blocked_count: int = 0
    pandera_checks_passed: int = 0
    pandera_checks_total: int = 0


class ManualOperationRequest(BaseModel):
    op: Literal["set_cell_value", "replace_values", "rename_column", "delete_rows"]
    column: Optional[str] = None
    row_index: Optional[int] = None
    value: Any = None
    old_value: Any = None
    new_value: Any = None
    new_name: Optional[str] = None
    row_indices: Optional[List[int]] = None
    case_sensitive: bool = False


class AbbreviationSuggestion(BaseModel):
    id: str
    column: str
    short_value: str
    canonical_value: str
    affected_rows: int
    sample_rows: List[int] = Field(default_factory=list)


class WorksheetInfo(BaseModel):
    sheet_name: str
    row_count: int
    col_count: int
    preview_columns: List[str] = Field(default_factory=list)
    is_recommended: bool = False


class WorkbookInspectResponse(BaseModel):
    filename: str
    is_xlsx: bool = True
    sheets: List[WorksheetInfo] = Field(default_factory=list)


class CleaningRecipe(BaseModel):
    schema_version: str = "1.0"
    dataset_name: str = ""
    domain: str = ""
    source_columns: List[str] = Field(default_factory=list)
    protected_columns: List[str] = Field(default_factory=list)
    operations: List[PlannedOperation] = Field(default_factory=list)


class SessionOverview(BaseModel):
    summary: SessionSummary
    domain: str = ""
    ai_summary: str = ""
    cleaned_sheets: List[str] = Field(default_factory=list)
    active_sheet: Optional[str] = None
    column_semantics: Dict[str, str] = Field(default_factory=dict)
    protected_columns: List[str] = Field(default_factory=list)
    before_quality: Dict[str, Any] = Field(default_factory=dict)
    after_quality: Dict[str, Any] = Field(default_factory=dict)
    verification_proof: Dict[str, Any] = Field(default_factory=dict)
    suggested_questions: List[str] = Field(default_factory=list)
    column_disposition: List[Dict[str, Any]] = Field(default_factory=list)
    export_summary: Dict[str, Any] = Field(default_factory=dict)
    operation_logs: List[Dict[str, Any]] = Field(default_factory=list)
    flagged_issues: List[Dict[str, Any]] = Field(default_factory=list)
    chat_messages: List[Dict[str, Any]] = Field(default_factory=list)
    telemetry: Optional[PipelineTelemetry] = None
    undo_count: int = 0
    redo_count: int = 0
    abbreviation_suggestions: List[AbbreviationSuggestion] = Field(default_factory=list)


class SystemMetrics(BaseModel):
    total_datasets_cleaned: int = 0
    total_sessions: int = 0
    average_quality_score_lift: float = 0.0
    average_pipeline_latency_ms: float = 0.0
    total_llm_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_llm_calls: int = 0
    provider_fallback_rate: float = 0.0
    provider_fallback_rate_pct: float = 0.0
    safety_gate_block_count: int = 0
    provider_breakdown: Dict[str, int] = Field(default_factory=dict)


class GridRow(BaseModel):
    row_index: int
    values: Dict[str, Any]
    changed_columns: List[str] = Field(default_factory=list)
    imputed_columns: Dict[str, str] = Field(default_factory=dict)
    flagged_columns: List[str] = Field(default_factory=list)
    original_values: Dict[str, Any] = Field(default_factory=dict)


class GridQueryResponse(BaseModel):
    session_id: str
    columns: List[ColumnProfile]
    renamed_columns: Dict[str, str] = Field(default_factory=dict)
    rows: List[GridRow]
    total_rows: int
    filtered_rows: int
    page: int
    page_size: int
    total_pages: int
    filter_counts: Dict[str, int] = Field(default_factory=dict)
    matched_columns: Dict[str, int] = Field(default_factory=dict)
