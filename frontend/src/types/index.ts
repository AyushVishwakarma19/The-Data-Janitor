export interface ColumnProfile {
  name: string;
  dtype: string;
  semantic_hint: string;
  is_protected_id: boolean;
  non_null_count: number;
  missing_count: number;
  missing_pct: number;
  string_missing_tokens: number;
  unique_count: number;
  cardinality_ratio?: number;
  sample_values: unknown[];
  min_value?: unknown;
  max_value?: unknown;
  mean_value?: number | null;
  median_value?: number | null;
  mode_value?: unknown;
  std_value?: number | null;
  skewness?: number | null;
  distribution_shape?: string | null;
  has_compact_currency?: boolean;
  has_mixed_currencies?: boolean;
  has_internal_newlines?: boolean;
  has_year_range_pattern?: boolean;
  domain_placeholder_candidates?: string[];
  sentinel_placeholders?: string[];
  pattern_signatures?: string[];
  top_values: { value: unknown; count: number }[];
  anomaly_hints: string[];
}

export interface QualityMetrics {
  row_count: number;
  column_count: number;
  total_cells: number;
  missing_cells: number;
  missing_pct: number;
  duplicate_rows: number;
  empty_rows: number;
  empty_columns: number;
  whitespace_issues: number;
  inconsistent_missing_tokens: number;
  type_mismatch_columns: number;
  outlier_cells: number;
  data_quality_score: number;
  type_distribution: Record<string, number>;
}

export interface OperationLogEntry {
  step_index: number;
  detected_issue: string;
  affected_column: string;
  operation: string;
  affected_count: number;
  selected_method?: string | null;
  before_samples: unknown[];
  after_samples: unknown[];
  reason: string;
  validation_result: string;
  status: "applied" | "flagged" | "skipped" | "failed" | "user_edit";
  timestamp: string;
}

export type FlagCategory = "needs_review" | "kept_as_is" | "protected_skip";

export interface FlaggedIssue {
  id: string;
  row_index: number | null;
  column: string;
  issue_type: string;
  original_value: unknown;
  message: string;
  severity: "info" | "warning" | "high";
  category?: FlagCategory;
  plain_english?: string;
}

export interface VerificationProof {
  schema_valid: boolean;
  pandera_version?: string;
  checks_passed: number;
  checks_total: number;
  failed_checks?: { column: string; check: string; failure_case?: unknown }[];
  row_reconciliation?: {
    original_rows: number;
    cleaned_rows: number;
    rows_delta: number;
    original_cols: number;
    cleaned_cols: number;
  };
  residual_issues_count?: number;
  column_contracts?: Record<
    string,
    { dtype: string; nullable: boolean; missing_count: number; protected: boolean }
  >;
  verified_at?: string;
  contract_summary?: string;
}

export interface SessionSummary {
  session_id: string;
  dataset_name: string;
  original_format: string;
  sheet_name?: string | null;
  sheets?: string[];
  upload_date: string;
  original_rows: number;
  original_cols: number;
  cleaned_rows: number;
  cleaned_cols: number;
  status: "queued" | "processing" | "completed" | "failed";
  cleaning_status?: string;
  detailed_status?: string | null;
  transformations_count: number;
  quality_score_before: number;
  quality_score_after: number;
  ai_mode: "ai" | "fallback" | "pending";
  ai_provider: string;
  ai_model: string;
  ai_notice: string;
}

export interface ProcessingStageInfo {
  session_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  stage_index: number;
  stage_name: string;
  progress_pct: number;
  ai_mode: "ai" | "fallback" | "pending";
  ai_notice: string;
  error?: string | null;
}

export interface ChatMessage {
  id?: number;
  role: "user" | "assistant";
  content: string;
  meta?: {
    metric?: string;
    stats_result?: Record<string, unknown>;
    ai_mode?: string;
    ai_notice?: string;
  };
  created_at?: string;
}

export interface ColumnDisposition {
  column: string;
  dtype: string;
  observed_count: number;
  imputed_count: number;
  imputed_methods: string[];
  remaining_missing: number;
  missing_pct: number;
  flagged_count: number;
  disposition: string;
}

export interface ExportSummary {
  original_rows: number;
  exported_rows: number;
  exact_duplicates_removed: number;
  remaining_duplicates: number;
  values_corrected: number;
  values_imputed: number;
  remaining_missing: number;
  issues_flagged: number;
  needs_review_count?: number;
  kept_as_is_count?: number;
  protected_skip_count?: number;
  readiness_headline?: string;
  readiness_subtitle?: string;
  cleaning_status: string;
  detailed_status?: string;
  verification_proof?: VerificationProof;
}

export interface PipelineTelemetry {
  total_duration_ms: number;
  llm_calls_count: number;
  llm_total_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  provider_attempts: string[];
  pass1_ops_planned: number;
  pass2_reflection_ops_planned: number;
  safety_gate_blocked_count: number;
  pandera_checks_passed: number;
  pandera_checks_total: number;
}

export interface SystemMetrics {
  total_datasets_cleaned: number;
  total_sessions: number;
  average_quality_score_lift: number;
  average_pipeline_latency_ms: number;
  total_llm_tokens: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_llm_calls: number;
  provider_fallback_rate: number;
  provider_fallback_rate_pct: number;
  safety_gate_block_count: number;
  provider_breakdown: Record<string, number>;
}

export interface AbbreviationSuggestion {
  id: string;
  column: string;
  short_value: string;
  canonical_value: string;
  affected_rows: number;
  sample_rows: number[];
}

export interface ManualOperationPayload {
  op: "set_cell_value" | "replace_values" | "rename_column" | "delete_rows";
  column?: string;
  row_index?: number;
  value?: unknown;
  old_value?: unknown;
  new_value?: unknown;
  new_name?: string;
  row_indices?: number[];
  case_sensitive?: boolean;
}

export interface WorksheetInfo {
  sheet_name: string;
  row_count: number;
  col_count: number;
  preview_columns: string[];
  is_recommended: boolean;
}

export interface WorkbookInspectResponse {
  filename: string;
  is_xlsx: boolean;
  sheets: WorksheetInfo[];
}

export interface CleaningRecipe {
  schema_version: string;
  dataset_name: string;
  domain: string;
  source_columns: string[];
  protected_columns: string[];
  operations: Record<string, unknown>[];
}

export interface SessionOverview {
  summary: SessionSummary;
  domain: string;
  ai_summary: string;
  cleaned_sheets?: string[];
  active_sheet?: string | null;
  column_semantics: Record<string, string>;
  protected_columns: string[];
  before_quality: QualityMetrics;
  after_quality: QualityMetrics;
  verification_proof?: VerificationProof;
  suggested_questions?: string[];
  column_disposition?: ColumnDisposition[];
  export_summary?: ExportSummary;
  operation_logs: OperationLogEntry[];
  flagged_issues: FlaggedIssue[];
  chat_messages: ChatMessage[];
  telemetry?: PipelineTelemetry | null;
  undo_count?: number;
  redo_count?: number;
  abbreviation_suggestions?: AbbreviationSuggestion[];
}

export interface GridRow {
  row_index: number;
  values: Record<string, unknown>;
  changed_columns: string[];
  imputed_columns: Record<string, string>;
  flagged_columns: string[];
  original_values: Record<string, unknown>;
}

export interface GridQueryResponse {
  session_id: string;
  columns: ColumnProfile[];
  renamed_columns?: Record<string, string>;
  rows: GridRow[];
  total_rows: number;
  filtered_rows: number;
  page: number;
  page_size: number;
  total_pages: number;
  filter_counts?: Record<string, number>;
  matched_columns?: Record<string, number>;
}

export interface HealthInfo {
  status: string;
  ai_configured: boolean;
  ai_provider: string;
  ai_model: string;
  max_file_size_mb: number;
  max_upload_mb?: number;
  max_rows: number;
  session_retention_hours?: number;
  auth_required?: boolean;
}
