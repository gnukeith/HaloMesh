export type TraceCategory = "coding" | "thinking" | "tool_call" | "chat";

export type SplitName = "train" | "val" | "test";

export interface ToolCallRecord {
  readonly id?: string;
  readonly name: string;
  readonly arguments: string;
}

export interface SamplingRecord {
  readonly temperature: number;
  readonly top_p: number;
  readonly top_k: number;
  readonly seed?: number | null;
}

export interface IngestTrace {
  readonly request_id: string;
  readonly ts_ms: number;
  readonly model: string;
  readonly user_id: number;
  readonly stream: boolean;
  readonly finish_reason: string;
  readonly prompt_tokens: number;
  readonly cached_tokens: number;
  readonly completion_tokens: number;
  readonly reasoning_tokens: number;
  readonly ttft_ms: number;
  readonly decode_tok_s: number;
  readonly producer_decode_tok_s: number | null;
  readonly has_tools_declared: boolean;
  readonly prompt_token_ids?: readonly number[];
  readonly completion_token_ids?: readonly number[];
  readonly prompt_preview: string;
  readonly reasoning_content: string;
  readonly content: string;
  readonly tool_calls: readonly ToolCallRecord[];
  readonly messages?: readonly unknown[];
  readonly tools?: readonly unknown[];
  readonly sampling?: SamplingRecord;
}

export interface CategoryQuota {
  readonly category: TraceCategory;
  readonly label: string;
  readonly target_share: number;
  readonly target_tokens: number;
  readonly trajectories: number;
  readonly supervised_tokens: number;
  readonly prompt_tokens: number;
  readonly actual_share: number;
  readonly delta_share: number;
}

export interface MilestoneStatus {
  readonly id: "adapt_5m" | "full_20m" | "stretch_50m";
  readonly label: string;
  readonly description: string;
  readonly target_tokens: number;
  readonly target_trajectories: number;
  readonly reached: boolean;
  readonly pct: number;
}

export interface RecentTraceSummary {
  readonly id: number;
  readonly request_id: string;
  readonly ts_ms: number;
  readonly model: string;
  readonly user_id: number;
  readonly category: TraceCategory;
  readonly split: SplitName;
  readonly finish_reason: string;
  readonly prompt_tokens: number;
  readonly cached_tokens: number;
  readonly completion_tokens: number;
  readonly reasoning_tokens: number;
  readonly tool_call_count: number;
  readonly has_exact_ids: boolean;
  readonly is_long_context: boolean;
  readonly ttft_ms: number;
  readonly decode_tok_s: number;
  readonly producer_decode_tok_s: number | null;
  readonly prompt_preview: string;
  readonly reasoning_preview: string;
  readonly content_preview: string;
  readonly tool_names: readonly string[];
}

export interface HourlyPoint {
  readonly hour_ms: number;
  readonly supervised_tokens: number;
  readonly trajectories: number;
}

export interface ReadinessCheck {
  readonly id: string;
  readonly label: string;
  readonly detail: string;
  readonly passed: boolean;
}

export interface BucketStats {
  readonly generated_at_ms: number;
  readonly bucket_dir: string;
  readonly primary_target_tokens: number;
  readonly primary_target_trajectories: number;
  readonly totals: {
    readonly trajectories: number;
    readonly duplicates_skipped: number;
    readonly supervised_tokens: number;
    readonly prompt_tokens: number;
    readonly cached_tokens: number;
    readonly total_tokens: number;
    readonly thinking_tokens: number;
    readonly tool_trace_tokens: number;
    readonly direct_content_tokens: number;
    readonly tool_calls_total: number;
    readonly long_context_trajectories: number;
    readonly long_context_share: number;
    readonly exact_id_trajectories: number;
    readonly exact_id_share: number;
    readonly timing_window: {
      readonly limit: number;
      readonly rows: number;
      readonly selection: "latest_unique_first_occurrences";
    };
    readonly median_ttft_ms: number;
    readonly median_decode_tok_s: number;
    readonly median_producer_decode_tok_s: number | null;
    readonly producer_decode_samples: number;
    readonly last_ingest_ms: number | null;
  };
  readonly splits: {
    readonly train: { readonly trajectories: number; readonly supervised_tokens: number };
    readonly val: { readonly trajectories: number; readonly supervised_tokens: number };
    readonly test: { readonly trajectories: number; readonly supervised_tokens: number };
  };
  readonly storage: {
    readonly shard_files: number;
    readonly jsonl_bytes: number;
    readonly sqlite_bytes: number;
    readonly disk_free_bytes: number;
    readonly disk_total_bytes: number;
  };
  readonly rates: {
    readonly tokens_per_hour_24h: number;
    readonly trajectories_per_hour_24h: number;
    readonly eta_hours_to_full_20m: number | null;
  };
  readonly milestones: readonly MilestoneStatus[];
  readonly categories: readonly CategoryQuota[];
  readonly readiness: readonly ReadinessCheck[];
  readonly ready_to_train: boolean;
  readonly hourly_series: readonly HourlyPoint[];
  readonly recent_traces: readonly RecentTraceSummary[];
}

export interface IngestResult {
  readonly accepted: boolean;
  readonly duplicate: boolean;
  readonly request_id: string;
  readonly category: TraceCategory;
  readonly split: SplitName;
  readonly supervised_tokens: number;
}
