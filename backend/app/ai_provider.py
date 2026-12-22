"""Replaceable AI provider abstraction (strict JSON-schema Groq/OpenAI + Local Deterministic Fallback)."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx
import pandas as pd

from .config import Settings
from .models import (
    CleaningPlan,
    DatasetProfile,
    PlannedOperation,
    StatQueryPlan,
)
from .operations import OPERATION_REGISTRY
from .profiler import is_structured_categorical_imputable, profile_dataframe
from .stats_engine import build_schema_suggestions, execute_stat_query, filter_valid_suggestions


_provider_usage_ctx: ContextVar[Optional[Dict[str, Any]]] = ContextVar("_provider_usage_ctx", default=None)
_pipeline_telemetry_ctx: ContextVar[Optional[Dict[str, Any]]] = ContextVar("_pipeline_telemetry_ctx", default=None)


@contextmanager
def collect_ai_telemetry() -> Iterator[Dict[str, Any]]:
    """Scope-isolated telemetry collector for one cleaning pipeline execution."""
    bucket: Dict[str, Any] = {
        "llm_calls_count": 0,
        "llm_total_latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "provider_attempts": [],
    }
    token = _pipeline_telemetry_ctx.set(bucket)
    try:
        yield bucket
    finally:
        _pipeline_telemetry_ctx.reset(token)


def _classify_provider_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 429:
            return "rate_limited"
        if code in {401, 403}:
            return "auth_error"
        if code == 400:
            return "bad_request"
        return f"http_{code}"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.RequestError):
        return "network_error"
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return "invalid_response"
    return "error"


class BaseAIProvider(ABC):
    """Interface for replaceable AI model providers."""

    name: str = "base"

    @abstractmethod
    async def generate_cleaning_plan(self, profile: DatasetProfile) -> CleaningPlan:
        ...

    @abstractmethod
    async def generate_reflection_plan(
        self,
        profile: DatasetProfile,
        residual_diagnostics: Dict[str, Any],
        pass1_logs: List[Dict[str, Any]],
    ) -> CleaningPlan:
        ...

    @abstractmethod
    async def parse_stat_query(self, question: str, profile: DatasetProfile) -> StatQueryPlan:
        ...

    @abstractmethod
    async def format_stat_answer(
        self, question: str, stats_result: Dict[str, Any], raw_summary: str
    ) -> str:
        ...


class OpenAICompatibleProvider(BaseAIProvider):
    """HTTP structured-JSON client supporting Groq, Gemini, OpenRouter, and OpenAI-compatible APIs."""

    def __init__(
        self,
        settings: Settings,
        provider_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.settings = settings
        self.name = (provider_name or settings.ai_provider).strip()
        self.api_key = (api_key if api_key is not None else settings.effective_api_key).strip()
        self.base_url = (base_url if base_url is not None else settings.effective_base_url).strip().rstrip("/")
        self.model = (model if model is not None else settings.ai_model).strip()

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        s = text.strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        return s.strip()

    async def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        schema_name: str = "response",
    ) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response_format: Dict[str, Any] = (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": False,
                    "schema": json_schema,
                },
            }
            if json_schema
            else {"type": "json_object"}
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": response_format,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.settings.ai_timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and json_schema is not None:
                # Some model endpoints only support json_object; gracefully retry once
                payload["response_format"] = {"type": "json_object"}
                resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = self._strip_code_fences(data["choices"][0]["message"]["content"])
        usage = data.get("usage") if isinstance(data, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if prompt_tokens <= 0:
            prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        if completion_tokens <= 0:
            completion_tokens = max(1, len(content) // 4)
        usage_box = _provider_usage_ctx.get()
        if usage_box is not None:
            usage_box["latency_ms"] = latency_ms
            usage_box["prompt_tokens"] = prompt_tokens
            usage_box["completion_tokens"] = completion_tokens
        return json.loads(content)

    async def _chat_text(self, system_prompt: str, user_prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.settings.ai_timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage") if isinstance(data, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if prompt_tokens <= 0:
            prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        if completion_tokens <= 0:
            completion_tokens = max(1, len(content) // 4)
        usage_box = _provider_usage_ctx.get()
        if usage_box is not None:
            usage_box["latency_ms"] = latency_ms
            usage_box["prompt_tokens"] = prompt_tokens
            usage_box["completion_tokens"] = completion_tokens
        return content

    @staticmethod
    def _compact_profile_payload(profile: DatasetProfile) -> Dict[str, Any]:
        """Keep raw dataset rows strictly local; send only compact schema, signatures, skewness & top-5 frequencies."""
        compact = profile.model_dump()
        compact.pop("sample_rows", None)
        for col in compact.get("columns", []):
            col.pop("sample_values", None)
            col["top_values"] = col.get("top_values", [])[:5]
        return compact

    async def generate_cleaning_plan(self, profile: DatasetProfile) -> CleaningPlan:
        ops_doc = {k: v["description"] for k, v in OPERATION_REGISTRY.items()}
        system_prompt = (
            "You are a senior AI data engineer planning Pass 1 of a safe, autonomous two-pass tabular cleaning pipeline.\n"
            "CRITICAL RULES:\n"
            "1. Return ONLY valid JSON matching the CleaningPlan schema.\n"
            "2. You may ONLY use operation names from ALLOWED_OPERATIONS.\n"
            "3. Classify EVERY operation into one of these 5 safety_tier values:\n"
            "   - SAFE_AUTOMATIC: non-destructive formatting and standardization (trim_whitespace, standardize_missing_tokens, drop_empty_rows, remove_exact_duplicates, standardize_booleans, cast_numeric, standardize_entities, canonicalize_fuzzy_categories).\n"
            "   - STATISTICAL_CORRECTION: statistically justified transformations (standardize_categories, impute_missing when skewness/missingness supports it).\n"
            "   - CONTEXT_DEPENDENT: transformations requiring domain understanding (standardize_dates, normalize_case, extract_year_range).\n"
            "   - DESTRUCTIVE: potentially removes/overwrites records (delete_rows, cap_outliers, deduplicate_by_id). Avoid unless strictly justified.\n"
            "   - FLAG_ONLY: inspect and report anomalies without modifying data (flag_outliers, flag_near_duplicates, validate_cross_column_rules).\n"
            "4. DOMAIN-AWARE & VERIFICATION RULES:\n"
            "   - Use enriched column context (`semantic_hint`, `pattern_signatures`, `sentinel_placeholders`, top-5 `top_values`):\n"
            "     * Schedule `remove_exact_duplicates` if `quality.duplicate_rows > 0`.\n"
            "     * Schedule `standardize_entities` on `phone`, `country`, or `email` columns.\n"
            "     * Schedule `canonicalize_fuzzy_categories` on low-cardinality categorical/organization columns with spelling variants (never PII, dates, or free text).\n"
            "     * Schedule `normalize_case` (params: {\"style\": \"title\", \"only_uniform_case\": true}, safety_tier: \"CONTEXT_DEPENDENT\") when person-name columns have uniform lowercase/uppercase casing.\n"
            "     * For EVERY non-protected column with `dtype == \"number\"`, `has_mixed_currencies: false`, and (`has_compact_currency: true` or `'stored as text'`/`'currency'` in `anomaly_hints`), schedule `cast_numeric` (`params: {\"allow_compact_currency\": true}`).\n"
            "     * Schedule `flag_outliers`, `flag_multivariate_anomalies` (when >=3 numeric columns & >=50 rows), AND `validate_cross_column_rules` (`safety_tier: \"FLAG_ONLY\"`) to flag anomalies without deleting rows.\n"
            "   - NEVER schedule `standardize_dates` on `has_year_range_pattern: true`; use `extract_year_range`.\n"
            "   - NEVER impute temporal/date columns, PII/contact columns (`email`, `phone`, `url`, `address`), or high-cardinality free text.\n"
            "   - Only schedule `standardize_missing_tokens` on columns with `string_missing_tokens > 0`, `sentinel_placeholders`, or clear `domain_placeholder_candidates`.\n"
            "   - ADAPTIVE IMPUTATION:\n"
            "     * Evaluate non-protected numeric columns with `0.5 <= missing_pct <= 45.0` and `non_null_count >= 25` for `impute_missing` (use `median` when `|skewness| > 1.0`; NEVER >45% missingness or protected IDs).\n"
            "     * Evaluate structured low-missingness (`<= 25%`) categorical or composite-measurement columns (e.g. `Status`, `Department`, `Payment_Method`, `Blood Pressure` '140/90'; never PII/names/free-text/`>30%` missing) for `impute_missing` with `strategy: \"mode\"` (or `strategy: \"group\"` with `agg: \"mode\"` when a clean grouping column exists).\n"
            "5. Leave `suggested_questions` as [] — verification starter chips are generated deterministically post-execution.\n\n"
            f"ALLOWED_OPERATIONS:\n{json.dumps(ops_doc, indent=2)}"
        )
        user_prompt = json.dumps(self._compact_profile_payload(profile), default=str)
        raw = await self._chat_json(
            system_prompt,
            user_prompt,
            json_schema=CleaningPlan.model_json_schema(),
            schema_name="cleaning_plan",
        )
        return CleaningPlan.model_validate(self._normalize_plan_payload(raw, require_operations=True))

    async def generate_reflection_plan(
        self,
        profile: DatasetProfile,
        residual_diagnostics: Dict[str, Any],
        pass1_logs: List[Dict[str, Any]],
    ) -> CleaningPlan:
        ops_doc = {k: v["description"] for k, v in OPERATION_REGISTRY.items()}
        system_prompt = (
            "You are running Pass 2 (Reflection & Repair) after Pass 1 cleaning operations finished.\n"
            "Inspect `residual_diagnostics` and `post_pass1_profile` to emit ONLY targeted follow-up repair operations from ALLOWED_OPERATIONS (or an empty `operations` list if nothing safe can be fixed).\n"
            "Examples: remove newly exposed exact duplicates after trimming/canonicalization, fix residual type/date mismatches, apply `canonicalize_fuzzy_categories` or safe imputation uncovered by Pass 1 casting.\n"
            "Never delete non-exact rows, never fabricate high-missingness columns (>45%), and return valid CleaningPlan JSON.\n\n"
            f"ALLOWED_OPERATIONS:\n{json.dumps(ops_doc, indent=2)}"
        )
        user_payload = {
            "residual_diagnostics": residual_diagnostics,
            "post_pass1_profile": self._compact_profile_payload(profile),
            "pass1_summary": [
                {"operation": l.get("operation"), "column": l.get("affected_column"), "affected": l.get("affected_count"), "status": l.get("status")}
                for l in pass1_logs[:15]
            ],
        }
        raw = await self._chat_json(
            system_prompt,
            json.dumps(user_payload, default=str),
            json_schema=CleaningPlan.model_json_schema(),
            schema_name="reflection_cleaning_plan",
        )
        return CleaningPlan.model_validate(self._normalize_plan_payload(raw, require_operations=True))

    @staticmethod
    def _normalize_plan_payload(raw: Any, require_operations: bool = False) -> Dict[str, Any]:
        """Lightweight safety fallback normalizing minor LLM JSON formatting quirks."""
        if not isinstance(raw, dict):
            raise ValueError("AI response is not a JSON object.")
        if require_operations and not isinstance(raw.get("operations"), list):
            raise ValueError("Missing required CleaningPlan 'operations' list.")
        normalized = dict(raw)
        risk_alias = {"low": "safe", "safe": "safe", "medium": "moderate", "moderate": "moderate", "high": "review_only", "review_only": "review_only"}
        valid_tiers = {"SAFE_AUTOMATIC", "STATISTICAL_CORRECTION", "CONTEXT_DEPENDENT", "DESTRUCTIVE", "FLAG_ONLY"}
        clean_ops: List[Dict[str, Any]] = []
        for item in raw.get("operations") or []:
            if not isinstance(item, dict):
                continue
            op_d = dict(item)
            if isinstance(op_d.get("target_columns"), str):
                op_d["target_columns"] = [op_d["target_columns"]]
            if not str(op_d.get("reason") or "").strip():
                op_d["reason"] = f"Recommended {op_d.get('operation', 'cleaning')} operation"
            tier = str(op_d.get("safety_tier") or "SAFE_AUTOMATIC").strip().upper()
            if tier in valid_tiers:
                op_d["safety_tier"] = tier
            else:
                op_d.pop("safety_tier", None)
            rl = str(op_d.get("risk_level") or "safe").strip().lower()
            op_d["risk_level"] = risk_alias.get(rl, "safe")
            clean_ops.append(op_d)
        if "operations" in normalized:
            normalized["operations"] = clean_ops
        return normalized

    async def parse_stat_query(self, question: str, profile: DatasetProfile) -> StatQueryPlan:
        system_prompt = (
            "Map the user's cleaning-verification, audit, or dataset-readiness question to a StatQueryPlan JSON object.\n"
            "Allowed metrics:\n"
            "- column_audit: questions about what happened to or changed in a specific column (e.g. 'What happened to Salary?', 'Did you change Joining Date?'). Set `column`.\n"
            "- flag_explanation: questions asking why rows/items were flagged or to explain flagged issues/warnings.\n"
            "- provenance_summary: questions asking which values were estimated/imputed vs original/real.\n"
            "- changes_summary: questions asking overall what was cleaned or whether any rows were removed.\n"
            "- cleaning_summary: general cleaning summary or audit report.\n"
            "- readiness_check: questions asking whether the dataset is ready for Excel, Power BI, BI, SQL, ML, or export.\n"
            "- Statistical metrics: mean, median, mode, min, max, std, sum, count, describe, missing_summary, value_counts, correlation, outliers, dataset_summary.\n"
            "CRITICAL RULE: If the user asks about a specific column that does NOT exist in `columns`, set `column` to the requested term — NEVER substitute another column."
        )
        context = {
            "question": question,
            "columns": [{"name": c.name, "dtype": c.dtype, "semantic_hint": c.semantic_hint} for c in profile.columns],
        }
        raw = await self._chat_json(
            system_prompt,
            json.dumps(context),
            json_schema=StatQueryPlan.model_json_schema(),
            schema_name="stat_query_plan",
        )
        return StatQueryPlan.model_validate(raw)

    async def format_stat_answer(
        self, question: str, stats_result: Dict[str, Any], raw_summary: str
    ) -> str:
        system_prompt = (
            "You are The Data Janitor verification assistant helping both non-technical users and data engineers.\n"
            "Sentence 1: give a warm, direct, jargon-free answer to the user's exact question.\n"
            "CRITICAL RULES:\n"
            "1. Use ONLY exact numbers, row numbers, column names, and counts from `stats_result` and `computed_summary` — NEVER invent or modify any figure.\n"
            "2. Keep any follow-up details concise using clean Markdown bullets that clearly separate original observed values, estimated cells, and intentionally preserved items.\n"
            "3. When explaining column edits or category merges, cite ONLY exact `before` → `after` pairs present in `stats_result.actual_value_mappings` and distinct values present in `stats_result.remaining_unique_values`. NEVER claim a merge occurred if it is absent from `actual_value_mappings`.\n"
            "4. If the user asks about a specific token or short code (e.g., 'eng') that appears unchanged in `stats_result.remaining_unique_values` (and not as a `before` value in `actual_value_mappings`), explicitly state that it was preserved untouched rather than merged.\n"
            "5. Never substitute a different column or soften an explicit missing-column error."
        )
        user_prompt = json.dumps(
            {"question": question, "stats_result": stats_result, "computed_summary": raw_summary},
            default=str,
        )
        return await self._chat_text(system_prompt, user_prompt)


class LocalDeterministicEngine:
    """Deterministic profiling, 2-pass planning & readiness QA when AI API is unavailable."""

    @staticmethod
    def generate_cleaning_plan(profile: DatasetProfile) -> CleaningPlan:
        ops: List[PlannedOperation] = []
        protected = [c.name for c in profile.columns if c.is_protected_id]
        col_semantics = {c.name: f"{c.semantic_hint} ({c.dtype})" for c in profile.columns}

        # 1. Structural cleanup
        if profile.quality.empty_rows > 0:
            ops.append(
                PlannedOperation(
                    operation="drop_empty_rows",
                    target_columns=[],
                    reason=f"Detected {profile.quality.empty_rows} completely empty rows.",
                    risk_level="safe",
                )
            )
        if profile.quality.empty_columns > 0:
            empty_cols = [c.name for c in profile.columns if c.dtype == "empty"]
            ops.append(
                PlannedOperation(
                    operation="drop_empty_columns",
                    target_columns=empty_cols,
                    reason="Detected completely empty columns with zero non-null values.",
                    risk_level="safe",
                )
            )
        unnamed_cols = [
            c.name for c in profile.columns if c.name.startswith("Unnamed:") or c.name.lower() in {"index", "row_num"}
        ]
        if unnamed_cols:
            ops.append(
                PlannedOperation(
                    operation="drop_unnamed_index_columns",
                    target_columns=unnamed_cols,
                    reason="Detected potential redundant exported index column.",
                    risk_level="safe",
                )
            )

        # 2. Standardize string missing tokens, sentinels & domain placeholders
        str_missing_cols = [
            c.name for c in profile.columns if c.string_missing_tokens > 0 or len(c.sentinel_placeholders) > 0
        ]
        if str_missing_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_missing_tokens",
                    target_columns=str_missing_cols,
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Detected string missing tokens or numeric/date sentinel placeholders.",
                    risk_level="safe",
                )
            )
        for c in profile.columns:
            if c.domain_placeholder_candidates and not c.is_protected_id:
                raw_tokens = [tok.split(" (")[0] for tok in c.domain_placeholder_candidates]
                ops.append(
                    PlannedOperation(
                        operation="standardize_missing_tokens",
                        target_columns=[c.name],
                        params={"extra_tokens": raw_tokens},
                        safety_tier="CONTEXT_DEPENDENT",
                        reason=f"Detected domain placeholder(s) {raw_tokens} in '{c.name}'.",
                        risk_level="moderate",
                    )
                )

        # 3. Trim whitespace & normalize internal newlines
        ws_cols = [
            c.name
            for c in profile.columns
            if c.has_internal_newlines or any("whitespace" in h.lower() for h in c.anomaly_hints)
        ]
        if ws_cols or profile.quality.whitespace_issues > 0:
            ops.append(
                PlannedOperation(
                    operation="trim_whitespace",
                    target_columns=ws_cols,
                    params={"normalize_newlines": True, "collapse_internal": True},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Detected leading, trailing, internal newline, or extra whitespace.",
                    risk_level="safe",
                )
            )

        # 4. Exact duplicates
        if profile.quality.duplicate_rows > 0:
            ops.append(
                PlannedOperation(
                    operation="remove_exact_duplicates",
                    target_columns=[],
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Detected {profile.quality.duplicate_rows} exact duplicate rows.",
                    risk_level="safe",
                )
            )

        # 5. Type standardization
        num_text_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "number"
            and not c.is_protected_id
            and not c.has_mixed_currencies
            and (
                c.has_compact_currency
                or bool(c.sentinel_placeholders)
                or any("stored as text" in h or "currency" in h for h in c.anomaly_hints)
            )
        ]
        if num_text_cols:
            ops.append(
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=num_text_cols,
                    params={"allow_compact_currency": True},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Convert numeric strings, currency values, and K/M/B magnitudes into numeric types.",
                    risk_level="safe",
                )
            )

        year_range_cols = [c.name for c in profile.columns if c.has_year_range_pattern and not c.is_protected_id]
        if year_range_cols:
            ops.append(
                PlannedOperation(
                    operation="extract_year_range",
                    target_columns=year_range_cols,
                    safety_tier="CONTEXT_DEPENDENT",
                    reason="Normalize release year and open/closed year-span notation without forcing calendar dates.",
                    risk_level="safe",
                )
            )

        date_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "date" and not c.has_year_range_pattern and any("mixed formats" in h for h in c.anomaly_hints)
        ]
        if date_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_dates",
                    target_columns=date_cols,
                    params={"output_format": "YYYY-MM-DD"},
                    reason="Standardize mixed or international date representations to ISO YYYY-MM-DD.",
                    risk_level="safe",
                )
            )

        bool_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "boolean" and any("Inconsistent boolean" in h for h in c.anomaly_hints)
        ]
        if bool_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_booleans",
                    target_columns=bool_cols,
                    reason="Normalize inconsistent boolean tokens (yes/no, Y/N, 1/0) to True/False.",
                    risk_level="safe",
                )
            )

        # 6. Entity & Category standardization (pycountry / phonenumbers / email-validator / cleanco + rapidfuzz)
        entity_cols = [
            c.name
            for c in profile.columns
            if not c.is_protected_id
            and (
                c.semantic_hint in {"phone", "country", "email"}
                or "phone" in c.pattern_signatures
                or "country_code" in c.pattern_signatures
                or "email" in c.pattern_signatures
            )
        ]
        if entity_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_entities",
                    target_columns=entity_cols,
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Validate/standardize country names/codes, email syntax, and phone formats cleanly.",
                    risk_level="safe",
                )
            )

        cat_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "category"
            and c.semantic_hint not in {"identifier", "phone", "email", "url", "address", "date"}
            and any("category groups" in h for h in c.anomaly_hints)
        ]
        if cat_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_categories",
                    target_columns=cat_cols,
                    reason="Unify category casing and formatting variants.",
                    risk_level="safe",
                )
            )

        fuzzy_cat_cols = [
            c.name
            for c in profile.columns
            if not c.is_protected_id
            and not c.has_mixed_currencies
            and not c.has_compact_currency
            and c.semantic_hint not in {"identifier", "phone", "email", "country", "year_range", "person_name", "url", "address", "date", "composite_measurement"}
            and c.dtype in {"category", "text"}
            and 2 <= c.unique_count <= 200
            and c.cardinality_ratio <= 0.65
        ]
        if fuzzy_cat_cols:
            ops.append(
                PlannedOperation(
                    operation="canonicalize_fuzzy_categories",
                    target_columns=fuzzy_cat_cols,
                    params={"threshold": 88.0},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Cluster near-duplicate category/entity labels with high similarity via rapidfuzz.",
                    risk_level="safe",
                )
            )

        name_case_cols = [
            c.name
            for c in profile.columns
            if not c.is_protected_id
            and c.dtype in {"text", "category"}
            and any("uniform lowercase/uppercase" in h for h in c.anomaly_hints)
        ]
        if name_case_cols:
            ops.append(
                PlannedOperation(
                    operation="normalize_case",
                    target_columns=name_case_cols,
                    params={"style": "title", "only_uniform_case": True},
                    safety_tier="CONTEXT_DEPENDENT",
                    reason=f"Normalize uniformly lowercase or uppercase person names in {', '.join(name_case_cols)} to Title Case.",
                    risk_level="safe",
                )
            )

        # 7. Flag outliers, multivariate IsolationForest anomalies & cross-column invariants
        num_cols = [c.name for c in profile.columns if c.dtype == "number" and not c.is_protected_id]
        if num_cols:
            ops.append(
                PlannedOperation(
                    operation="flag_outliers",
                    target_columns=num_cols,
                    safety_tier="FLAG_ONLY",
                    reason="Inspect numeric columns for statistical IQR outliers or impossible negative values without deleting data.",
                    expected_impact="Flags anomalous values for review without altering records",
                    validation_requirements="Verify zero rows deleted",
                    risk_level="review_only",
                )
            )
        if len(num_cols) >= 3 and profile.row_count >= 50:
            ops.append(
                PlannedOperation(
                    operation="flag_multivariate_anomalies",
                    target_columns=num_cols,
                    safety_tier="FLAG_ONLY",
                    reason="Detect row-level multivariate anomalies across numeric features using IsolationForest without modifying records.",
                    risk_level="review_only",
                )
            )
        ops.append(
            PlannedOperation(
                operation="validate_cross_column_rules",
                target_columns=[],
                safety_tier="FLAG_ONLY",
                reason="Verify cross-column chronological date order, min/max bounds, and domain invariants.",
                risk_level="review_only",
            )
        )

        # 8. Adaptive statistical imputation for moderate missingness (0.5%..35%, never dates/PII)
        group_candidates = [
            c.name for c in profile.columns
            if c.dtype == "category"
            and not c.has_mixed_currencies
            and not c.has_compact_currency
            and c.semantic_hint not in {"identifier", "phone", "email", "url", "address", "date", "year_range"}
            and 2 <= c.unique_count <= 30
            and c.missing_pct < 20.0
        ]
        strong_corr_cols = {
            h["col_a"] for h in profile.correlation_hints if abs(h["pearson_r"]) >= 0.4
        } | {
            h["col_b"] for h in profile.correlation_hints if abs(h["pearson_r"]) >= 0.4
        }
        for c in profile.columns:
            if (
                c.is_protected_id
                or c.dtype != "number"
                or c.semantic_hint in {"identifier", "phone", "email", "url", "address", "date"}
            ):
                continue
            if 0.5 <= c.missing_pct <= 35.0 and c.non_null_count >= 25:
                if c.name in strong_corr_cols and len(num_cols) >= 2:
                    ops.append(
                        PlannedOperation(
                            operation="impute_missing",
                            target_columns=[c.name],
                            params={"strategy": "knn", "n_neighbors": 5},
                            safety_tier="STATISTICAL_CORRECTION",
                            reason=f"'{c.name}' has {c.missing_pct}% missingness and correlates with numeric columns; KNN preserves multivariate structure.",
                            risk_level="moderate",
                        )
                    )
                elif group_candidates:
                    ops.append(
                        PlannedOperation(
                            operation="impute_missing",
                            target_columns=[c.name],
                            params={"strategy": "group", "group_by": group_candidates[0], "agg": "median"},
                            safety_tier="STATISTICAL_CORRECTION",
                            reason=f"'{c.name}' has {c.missing_pct}% missingness; group median by '{group_candidates[0]}' avoids flat global distortion.",
                            risk_level="moderate",
                        )
                    )
                else:
                    strat = "median" if (c.skewness is not None and abs(c.skewness) > 1.0) else "mean"
                    ops.append(
                        PlannedOperation(
                            operation="impute_missing",
                            target_columns=[c.name],
                            params={"strategy": strat},
                            safety_tier="STATISTICAL_CORRECTION",
                            reason=f"'{c.name}' ({c.distribution_shape or 'numeric'}) has {c.missing_pct}% missingness; {strat} selected from skewness.",
                            risk_level="moderate",
                        )
                    )

        # 8b. Structured low-missingness (<=25%) categorical & composite-measurement imputation
        for c in profile.columns:
            if not is_structured_categorical_imputable(c):
                continue
            other_groups = [g for g in group_candidates if g != c.name]
            is_composite = (
                c.semantic_hint == "composite_measurement"
                or "composite_measurement" in c.pattern_signatures
            )
            if other_groups and c.non_null_count >= 25 and not is_composite:
                ops.append(
                    PlannedOperation(
                        operation="impute_missing",
                        target_columns=[c.name],
                        params={
                            "strategy": "group",
                            "group_by": other_groups[0],
                            "agg": "mode",
                            "fallback_to_global": True,
                        },
                        safety_tier="STATISTICAL_CORRECTION",
                        reason=f"Structured low-missingness column '{c.name}' ({c.missing_pct}% missing) imputed via group mode by '{other_groups[0]}' with full provenance.",
                        risk_level="moderate",
                    )
                )
            else:
                ops.append(
                    PlannedOperation(
                        operation="impute_missing",
                        target_columns=[c.name],
                        params={"strategy": "mode"},
                        safety_tier="STATISTICAL_CORRECTION",
                        reason=f"Structured low-missingness {'composite measurement' if is_composite else 'categorical'} column '{c.name}' ({c.missing_pct}% missing) imputed safely via mode.",
                        risk_level="moderate",
                    )
                )

        notes = ["Generated by local deterministic rules because live AI API is not configured."]
        for c in profile.columns:
            if c.has_mixed_currencies:
                notes.append(f"Column '{c.name}' mixes multiple currency symbols; preserved as text.")
            if c.has_year_range_pattern:
                notes.append(f"Column '{c.name}' contains release year/range notation (normalized safely via extract_year_range).")
            if c.domain_placeholder_candidates:
                notes.append(f"Column '{c.name}' contains domain placeholder candidates: {', '.join(c.domain_placeholder_candidates[:3])}.")
            if c.sentinel_placeholders:
                notes.append(f"Column '{c.name}' contains sentinel codes {c.sentinel_placeholders} converted to null.")

        summary = (
            f"Local deterministic profile of {profile.row_count:,} rows and {profile.column_count} columns. "
            f"Initial quality score: {profile.quality.data_quality_score}/100 with "
            f"{profile.quality.missing_cells:,} missing cells and {profile.quality.duplicate_rows:,} duplicate rows."
        )
        domain = "Tabular Dataset (Deterministic Analysis)"
        return CleaningPlan(
            domain=domain,
            dataset_summary=summary,
            column_semantics=col_semantics,
            protected_columns=protected,
            operations=ops,
            suggested_questions=build_schema_suggestions(profile, domain),
            notes=notes,
        )

    @staticmethod
    def generate_reflection_plan(
        profile: DatasetProfile,
        residual_diagnostics: Dict[str, Any],
        pass1_logs: List[Dict[str, Any]],
    ) -> CleaningPlan:
        """Pass 2 deterministic repair planner resolving residuals exposed by Pass 1."""
        ops: List[PlannedOperation] = []

        if int(residual_diagnostics.get("newly_exposed_duplicates") or 0) > 0:
            ops.append(
                PlannedOperation(
                    operation="remove_exact_duplicates",
                    target_columns=[],
                    safety_tier="SAFE_AUTOMATIC",
                    reason=(
                        f"Reflection Pass: detected {residual_diagnostics['newly_exposed_duplicates']} "
                        "exact duplicate row(s) revealed after Pass 1 trimming/canonicalization."
                    ),
                    risk_level="safe",
                )
            )

        tok_cols = residual_diagnostics.get("residual_missing_token_cols") or []
        if tok_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_missing_tokens",
                    target_columns=tok_cols,
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Reflection Pass: normalize remaining missing-value tokens revealed after cleanup.",
                    risk_level="safe",
                )
            )

        num_mismatch = residual_diagnostics.get("residual_numeric_cols") or []
        if num_mismatch:
            ops.append(
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=num_mismatch,
                    params={"allow_compact_currency": True},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Reflection Pass: cast newly repairable numeric column(s) after token/whitespace cleanup.",
                    risk_level="safe",
                )
            )

        date_mismatch = residual_diagnostics.get("residual_date_cols") or []
        if date_mismatch:
            ops.append(
                PlannedOperation(
                    operation="standardize_dates",
                    target_columns=date_mismatch,
                    params={"output_format": "YYYY-MM-DD"},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Reflection Pass: parse remaining date strings to ISO YYYY-MM-DD.",
                    risk_level="safe",
                )
            )

        fuzzy_cols = residual_diagnostics.get("residual_fuzzy_cols") or []
        if fuzzy_cols:
            ops.append(
                PlannedOperation(
                    operation="canonicalize_fuzzy_categories",
                    target_columns=fuzzy_cols,
                    params={"threshold": 88.0},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Reflection Pass: unify residual fuzzy variants revealed after whitespace normalization.",
                    risk_level="safe",
                )
            )

        return CleaningPlan(
            domain="Reflection Pass (Deterministic Repair)",
            dataset_summary="Post-Pass 1 reflection repair plan.",
            operations=ops,
        )

    @staticmethod
    def parse_stat_query(question: str, profile: DatasetProfile) -> StatQueryPlan:
        low = question.lower()
        col_names = [c.name for c in profile.columns]
        # A short header (e.g. "id" or "row") can also occur in a quick prompt.
        if re.fullmatch(r"why (?:was|were) \d+ (?:row|item)s? flagged\?", low):
            return StatQueryPlan(metric="flag_explanation")
        for name in col_names:
            if low == f"what changed in {name.lower()}?":
                return StatQueryPlan(metric="column_audit", column=name)
        matched_cols = [
            c
            for c in sorted(col_names, key=len, reverse=True)
            if re.search(r"(?<![a-z0-9_])" + re.escape(c.lower()) + r"(?![a-z0-9_])", low)
        ]
        if not matched_cols:
            matched_cols = [c for c in sorted(col_names, key=len, reverse=True) if c.lower() in low]
        col = matched_cols[0] if matched_cols else None

        if col is None:
            m_target = re.search(
                r"(?:average|mean|median|mode|standard deviation|std|minimum|min|maximum|max|sum|distribution|value counts|count|happened to|changed in|did you change|audit)\s+(?:of\s+|for\s+|to\s+|in\s+)?(?:the\s+|column\s+)?([a-zA-Z0-9_\-]+)",
                low,
            )
            if m_target:
                candidate = m_target.group(1).strip()
                if candidate not in {
                    "this", "that", "the", "all", "dataset", "file", "table", "columns", "column",
                    "values", "rows", "data", "it", "everything", "anything", "cleaning", "my",
                }:
                    col = candidate

        if any(
            kw in low
            for kw in (
                "ready", "readiness", "excel", "power bi", "powerbi", "tableau", "bi,", "bi ",
                "ml", "sql", "ingest", "ingestion", "pandera", "contract",
                "safe to export", "safe to download", "export & use", "export and use",
            )
        ):
            return StatQueryPlan(metric="readiness_check", column=col)

        if "flag" in low or "warning" in low or "review" in low or ("why were" in low and "outlier" not in low):
            return StatQueryPlan(metric="flag_explanation", column=col)

        if any(
            kw in low
            for kw in ("guess", "imput", "estimat", "provenance", "fabricated", "vs real", "vs. real", "vs original", "vs. original", "real vs")
        ):
            return StatQueryPlan(metric="provenance_summary", column=col)

        if col is not None and any(
            kw in low
            for kw in ("happen", "change", "did you", "clean", "modif", "touch", "standardiz", "transform", "audit", "fix", "format", "convert")
        ):
            return StatQueryPlan(metric="column_audit", column=col)

        if ("explain" in low and "change" in low) or "what changed during cleaning" in low or "audit" in low:
            return StatQueryPlan(metric="cleaning_summary", column=col)

        if any(
            kw in low
            for kw in (
                "what did you clean", "what was cleaned", "rows removed", "rows deleted",
                "were any rows", "duplicates removed", "what changed", "what change",
                "how was it cleaned", "summarize cleaning",
            )
        ):
            return StatQueryPlan(metric="changes_summary", column=col)

        if "missing" in low or "null" in low or "empty" in low or "blank" in low:
            return StatQueryPlan(metric="missing_summary", column=col)
        if "correlat" in low:
            return StatQueryPlan(metric="correlation", columns=matched_cols)
        if "outlier" in low or "unusual" in low or "anomal" in low:
            return StatQueryPlan(metric="outliers", column=col)
        if "median" in low:
            return StatQueryPlan(metric="median", column=col)
        if "average" in low or "mean" in low:
            return StatQueryPlan(metric="mean", column=col)
        if "mode" in low:
            return StatQueryPlan(metric="mode", column=col)
        if "frequent" in low or "distribution" in low or "most common" in low or "categories" in low:
            return StatQueryPlan(metric="value_counts", column=col)
        if "standard deviation" in low or "std" in low:
            return StatQueryPlan(metric="std", column=col)
        if "minimum" in low or "min " in low or "lowest" in low:
            return StatQueryPlan(metric="min", column=col)
        if "maximum" in low or "max " in low or "highest" in low:
            return StatQueryPlan(metric="max", column=col)
        if "describe" in low or "statistics" in low:
            return StatQueryPlan(metric="describe", column=col)
        if "how many" in low or "count" in low:
            return StatQueryPlan(metric="count", column=col)
        return StatQueryPlan(metric="dataset_summary")


class AIOrchestrator:
    """Coordinates configured free-tier LLM providers with failover and transparent LocalDeterministicEngine fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.providers: List[OpenAICompatibleProvider] = [
            OpenAICompatibleProvider(
                settings,
                provider_name=cfg["provider"],
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                model=cfg["model"],
            )
            for cfg in settings.provider_configs()
        ]
        # Primary provider alias preserved for single-provider checks and unit mocks
        self.provider: Optional[OpenAICompatibleProvider] = self.providers[0] if self.providers else None

    def _active_providers(self) -> List[OpenAICompatibleProvider]:
        if self.provider is not None and (not self.providers or self.providers[0] is not self.provider):
            return [self.provider] + [p for p in self.providers if p is not self.provider]
        if self.providers:
            return list(self.providers)
        return [self.provider] if self.provider is not None else []

    def _fallback_notice(
        self,
        err: Optional[Exception] = None,
        provider_name: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> str:
        provider = provider_name or self.settings.ai_provider
        model = model_name or self.settings.ai_model
        if err is None and not self._active_providers():
            return f"Local Deterministic Fallback active (no API key configured for {provider})."
        if isinstance(err, httpx.HTTPStatusError):
            code = err.response.status_code
            detail = ""
            try:
                body = err.response.json()
                detail = str((body.get("error") or {}).get("message") or "").strip()
            except Exception:
                detail = ""
            short_detail = f" ({detail[:140]})" if detail else ""
            if code == 429:
                return f"Local Deterministic Fallback active — {provider} ({model}) rate limit exceeded (HTTP 429){short_detail}."
            if code == 401:
                return f"Local Deterministic Fallback active — {provider} authentication failed (HTTP 401)."
            return f"Local Deterministic Fallback active — {provider} ({model}) returned HTTP {code}{short_detail}."
        if isinstance(err, httpx.TimeoutException):
            return f"Local Deterministic Fallback active — {provider} ({model}) request timed out."
        if isinstance(err, httpx.RequestError):
            return f"Local Deterministic Fallback active — network error reaching {provider}."
        first_line = (str(err).strip() or "unknown error").splitlines()[0][:140]
        return f"Local Deterministic Fallback active ({provider} unavailable: {first_line})."

    @staticmethod
    def _record_telemetry(
        provider_name: str,
        outcome: str,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        is_llm_call: bool = True,
    ) -> None:
        bucket = _pipeline_telemetry_ctx.get()
        if bucket is None:
            return
        if is_llm_call:
            bucket["llm_calls_count"] += 1
            bucket["llm_total_latency_ms"] = round(float(bucket["llm_total_latency_ms"]) + float(latency_ms), 2)
            bucket["prompt_tokens"] += int(prompt_tokens)
            bucket["completion_tokens"] += int(completion_tokens)
        tag = f"{provider_name}:{outcome}"
        if tag not in bucket["provider_attempts"]:
            bucket["provider_attempts"].append(tag)

    async def plan_cleaning(self, profile: DatasetProfile) -> Tuple[CleaningPlan, str, str]:
        providers = self._active_providers()
        if providers:
            last_exc: Optional[Exception] = None
            last_prov: Optional[OpenAICompatibleProvider] = None
            failed_names: List[str] = []
            for prov in providers:
                usage_box: Dict[str, Any] = {}
                u_tok = _provider_usage_ctx.set(usage_box)
                call_t0 = time.perf_counter()
                try:
                    plan = await prov.generate_cleaning_plan(profile)
                    call_ms = round((time.perf_counter() - call_t0) * 1000.0, 2)
                    if "prompt_tokens" in usage_box:
                        p_toks = int(usage_box["prompt_tokens"])
                        c_toks = int(usage_box["completion_tokens"])
                        lat_ms = float(usage_box.get("latency_ms") or call_ms)
                    else:
                        compact_str = json.dumps(OpenAICompatibleProvider._compact_profile_payload(profile), default=str)
                        p_toks = max(1, len(compact_str) // 4)
                        c_toks = max(1, len(plan.model_dump_json()) // 4)
                        lat_ms = call_ms
                    self._record_telemetry(prov.name, "success", lat_ms, p_toks, c_toks, is_llm_call=True)
                    plan.suggested_questions = filter_valid_suggestions(
                        plan.suggested_questions, profile, plan.domain
                    )
                    notice = f"AI-planned via {prov.name} ({prov.model})"
                    if failed_names:
                        notice += f" [failover from {', '.join(failed_names)}]"
                    return plan, "ai", notice
                except Exception as exc:
                    call_ms = round((time.perf_counter() - call_t0) * 1000.0, 2)
                    self._record_telemetry(
                        prov.name, _classify_provider_error(exc), call_ms, 0, 0, is_llm_call=True
                    )
                    last_exc = exc
                    last_prov = prov
                    failed_names.append(prov.name)
                finally:
                    _provider_usage_ctx.reset(u_tok)
            self._record_telemetry("local_deterministic", "fallback", is_llm_call=False)
            plan = LocalDeterministicEngine.generate_cleaning_plan(profile)
            return plan, "fallback", self._fallback_notice(
                last_exc,
                provider_name=last_prov.name if last_prov else None,
                model_name=last_prov.model if last_prov else None,
            )
        self._record_telemetry("local_deterministic", "fallback", is_llm_call=False)
        plan = LocalDeterministicEngine.generate_cleaning_plan(profile)
        return plan, "fallback", self._fallback_notice()

    async def plan_reflection_repair(
        self,
        profile: DatasetProfile,
        residual_diagnostics: Dict[str, Any],
        pass1_logs: List[Dict[str, Any]],
        use_ai: bool = True,
    ) -> Tuple[CleaningPlan, str, str]:
        providers = self._active_providers() if use_ai else []
        if providers:
            last_exc: Optional[Exception] = None
            last_prov: Optional[OpenAICompatibleProvider] = None
            for prov in providers:
                usage_box: Dict[str, Any] = {}
                u_tok = _provider_usage_ctx.set(usage_box)
                call_t0 = time.perf_counter()
                try:
                    plan = await prov.generate_reflection_plan(profile, residual_diagnostics, pass1_logs)
                    call_ms = round((time.perf_counter() - call_t0) * 1000.0, 2)
                    if "prompt_tokens" in usage_box:
                        p_toks = int(usage_box["prompt_tokens"])
                        c_toks = int(usage_box["completion_tokens"])
                        lat_ms = float(usage_box.get("latency_ms") or call_ms)
                    else:
                        compact_str = json.dumps(OpenAICompatibleProvider._compact_profile_payload(profile), default=str)
                        p_toks = max(1, len(compact_str) // 4)
                        c_toks = max(1, len(plan.model_dump_json()) // 4)
                        lat_ms = call_ms
                    self._record_telemetry(prov.name, "success", lat_ms, p_toks, c_toks, is_llm_call=True)
                    return plan, "ai", f"AI reflection repair via {prov.name}"
                except Exception as exc:
                    call_ms = round((time.perf_counter() - call_t0) * 1000.0, 2)
                    self._record_telemetry(
                        prov.name, _classify_provider_error(exc), call_ms, 0, 0, is_llm_call=True
                    )
                    last_exc = exc
                    last_prov = prov
                finally:
                    _provider_usage_ctx.reset(u_tok)
            self._record_telemetry("local_deterministic", "fallback", is_llm_call=False)
            plan = LocalDeterministicEngine.generate_reflection_plan(profile, residual_diagnostics, pass1_logs)
            return plan, "fallback", self._fallback_notice(
                last_exc,
                provider_name=last_prov.name if last_prov else None,
                model_name=last_prov.model if last_prov else None,
            )
        if use_ai:
            self._record_telemetry("local_deterministic", "fallback", is_llm_call=False)
        plan = LocalDeterministicEngine.generate_reflection_plan(profile, residual_diagnostics, pass1_logs)
        return plan, "fallback", self._fallback_notice()

    async def plan_stat_query(
        self, question: str, profile: DatasetProfile
    ) -> Tuple[StatQueryPlan, str, str]:
        providers = self._active_providers()
        if providers:
            last_exc: Optional[Exception] = None
            last_prov: Optional[OpenAICompatibleProvider] = None
            for prov in providers:
                try:
                    plan = await prov.parse_stat_query(question, profile)
                    return plan, "ai", f"AI query via {prov.name} ({prov.model})"
                except Exception as exc:
                    last_exc = exc
                    last_prov = prov
            plan = LocalDeterministicEngine.parse_stat_query(question, profile)
            return plan, "fallback", self._fallback_notice(
                last_exc,
                provider_name=last_prov.name if last_prov else None,
                model_name=last_prov.model if last_prov else None,
            )
        plan = LocalDeterministicEngine.parse_stat_query(question, profile)
        return plan, "fallback", self._fallback_notice()

    async def format_answer(
        self, question: str, stats_result: Dict[str, Any], raw_summary: str, mode: str
    ) -> Tuple[str, Optional[str]]:
        """Return the answer and any fallback notice from the formatting request."""
        if mode != "ai" or "error" in stats_result:
            return raw_summary, None
        notice = None
        for prov in self._active_providers():
            try:
                answer = await prov.format_stat_answer(question, stats_result, raw_summary)
                if not answer.strip():
                    raise ValueError("Empty AI response")
                return answer, None
            except Exception as exc:
                notice = self._fallback_notice(exc, prov.name, prov.model)
        return raw_summary, notice or self._fallback_notice()

    async def answer_dataset_question(
        self,
        question: str,
        df_clean: pd.DataFrame,
        df_raw: Optional[pd.DataFrame] = None,
        profile: Optional[DatasetProfile] = None,
        operation_logs: Optional[List[Dict[str, Any]]] = None,
        flagged_issues: Optional[List[Dict[str, Any]]] = None,
        column_dispositions: Optional[List[Dict[str, Any]]] = None,
        verification_proof: Optional[Dict[str, Any]] = None,
        export_summary: Optional[Dict[str, Any]] = None,
        before_quality: Optional[Dict[str, Any]] = None,
        after_quality: Optional[Dict[str, Any]] = None,
        imputed_cells: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> Tuple[StatQueryPlan, Dict[str, Any], str, str, str]:
        """Compute deterministic audit/statistical facts first, then optionally polish conversationally via LLM."""
        eff_profile = profile or profile_dataframe(df_clean, max_sample_rows=3)
        stat_plan, ai_mode, ai_notice = await self.plan_stat_query(question, eff_profile)
        stats_result, _, raw_summary = execute_stat_query(
            df_clean,
            stat_plan,
            operation_logs=operation_logs,
            before_quality=before_quality,
            after_quality=after_quality,
            flagged_issues=flagged_issues,
            verification_proof=verification_proof,
            imputed_cells=imputed_cells,
            df_raw=df_raw,
            column_dispositions=column_dispositions,
            export_summary=export_summary,
        )
        answer, format_notice = await self.format_answer(question, stats_result, raw_summary, ai_mode)
        if format_notice:
            ai_mode, ai_notice = "fallback", format_notice
        return stat_plan, stats_result, answer, ai_mode, ai_notice
