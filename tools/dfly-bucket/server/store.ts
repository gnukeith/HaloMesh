import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  statfsSync,
  statSync,
} from "node:fs";
import { join } from "node:path";
import type {
  BucketStats,
  CategoryQuota,
  HourlyPoint,
  IngestResult,
  IngestTrace,
  MilestoneStatus,
  ReadinessCheck,
  RecentTraceSummary,
  SamplingRecord,
  SplitName,
  ToolCallRecord,
  TraceCategory,
} from "../shared/types";

export const DFLY2_TARGETS = {
  adaptTokens: 5_000_000,
  adaptTrajectories: 1_000,
  fullTokens: 20_000_000,
  fullTrajectories: 4_000,
  stretchTokens: 50_000_000,
  stretchTrajectories: 8_000,
  longContextMinPromptTokens: 8_192,
  longContextTargetShare: 0.25,
  categoryShares: {
    coding: 0.3,
    thinking: 0.25,
    tool_call: 0.25,
    chat: 0.2,
  },
} as const;

const CATEGORY_LABELS: Record<TraceCategory, string> = {
  coding: "Coding & multi-file edits",
  thinking: "High-effort thinking",
  tool_call: "Tool-call / DSML loops",
  chat: "Multi-turn chat",
};

const CODING_TOOL_RE =
  /(edit|write|patch|read_file|bash|shell|exec|grep|search|diff|git|cargo|cmake|test|compile|run_command|file)/i;
const CODE_SIGNAL_RE =
  /(```|fn\s+\w+\(|impl\s+\w+|pub\s+fn|class\s+\w+|def\s+\w+\(|#include\s*<|import\s+\{|SELECT\s+.+FROM|diff --git|\.(rs|ts|tsx|svelte|py|cpp|hpp|hip|c|h|go|sh)\b)/i;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asNonNegInt(value: unknown, fallback = 0): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    return fallback;
  }
  return Math.floor(value);
}

function asNonNegFloat(value: unknown, fallback = 0): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    return fallback;
  }
  return value;
}

function asString(value: unknown, maxLen: number): string {
  if (typeof value !== "string") return "";
  return value.length > maxLen ? value.slice(0, maxLen) : value;
}

function asTokenIdArray(value: unknown): number[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const out: number[] = [];
  for (const item of value) {
    if (typeof item !== "number" || !Number.isInteger(item) || item < 0) {
      return undefined;
    }
    out.push(item);
  }
  return out;
}

export function parseIngestTrace(raw: unknown): { ok: true; trace: IngestTrace } | { ok: false; error: string } {
  if (!isRecord(raw)) {
    return { ok: false, error: "payload must be a JSON object" };
  }
  const requestId = asString(raw.request_id, 128).trim();
  if (requestId.length === 0) {
    return { ok: false, error: "request_id is required" };
  }
  const model = asString(raw.model, 160).trim();
  if (model.length === 0) {
    return { ok: false, error: "model is required" };
  }
  const completionTokens = asNonNegInt(raw.completion_tokens, -1);
  const promptTokens = asNonNegInt(raw.prompt_tokens, -1);
  if (completionTokens < 0 || promptTokens < 0) {
    return { ok: false, error: "prompt_tokens and completion_tokens must be non-negative integers" };
  }

  const toolCalls: ToolCallRecord[] = [];
  if (Array.isArray(raw.tool_calls)) {
    for (const tc of raw.tool_calls) {
      if (!isRecord(tc)) continue;
      const name = asString(tc.name, 128).trim();
      if (!name) continue;
      const id = typeof tc.id === "string" ? tc.id.slice(0, 128) : undefined;
      const args = typeof tc.arguments === "string" ? tc.arguments.slice(0, 262_144) : "";
      toolCalls.push(id !== undefined ? { id, name, arguments: args } : { name, arguments: args });
    }
  }

  let sampling: SamplingRecord | undefined;
  if (isRecord(raw.sampling)) {
    const seed =
      typeof raw.sampling.seed === "number" && Number.isInteger(raw.sampling.seed)
        ? raw.sampling.seed
        : null;
    sampling = {
      temperature: asNonNegFloat(raw.sampling.temperature, 1.0),
      top_p: asNonNegFloat(raw.sampling.top_p, 1.0),
      top_k: asNonNegInt(raw.sampling.top_k, 0),
      seed,
    };
  }

  const promptTokenIds = asTokenIdArray(raw.prompt_token_ids);
  const completionTokenIds = asTokenIdArray(raw.completion_token_ids);
  const reasoningContent = asString(raw.reasoning_content, 1_048_576);
  const content = asString(raw.content, 1_048_576);
  const promptPreview = asString(raw.prompt_preview, 4096);
  const tsMs = asNonNegInt(raw.ts_ms, Date.now());
  const cachedTokens = Math.min(asNonNegInt(raw.cached_tokens, 0), promptTokens);
  const reasoningTokens = Math.min(asNonNegInt(raw.reasoning_tokens, 0), completionTokens);

  const trace: IngestTrace = {
    request_id: requestId,
    ts_ms: tsMs > 0 ? tsMs : Date.now(),
    model,
    user_id: asNonNegInt(raw.user_id, 0),
    stream: raw.stream === true,
    finish_reason: asString(raw.finish_reason, 32) || "stop",
    prompt_tokens: promptTokens,
    cached_tokens: cachedTokens,
    completion_tokens: completionTokens,
    reasoning_tokens: reasoningTokens,
    ttft_ms: asNonNegInt(raw.ttft_ms, 0),
    decode_tok_s: asNonNegFloat(raw.decode_tok_s, 0),
    has_tools_declared: raw.has_tools_declared === true || (Array.isArray(raw.tools) && raw.tools.length > 0),
    ...(promptTokenIds !== undefined ? { prompt_token_ids: promptTokenIds } : {}),
    ...(completionTokenIds !== undefined ? { completion_token_ids: completionTokenIds } : {}),
    prompt_preview: promptPreview,
    reasoning_content: reasoningContent,
    content,
    tool_calls: toolCalls,
    ...(Array.isArray(raw.messages) ? { messages: raw.messages } : {}),
    ...(Array.isArray(raw.tools) ? { tools: raw.tools } : {}),
    ...(sampling !== undefined ? { sampling } : {}),
  };
  return { ok: true, trace };
}

export function classifyTrace(trace: IngestTrace): TraceCategory {
  if (trace.tool_calls.length > 0) {
    const hasCodingTool = trace.tool_calls.some((tc) => CODING_TOOL_RE.test(tc.name));
    if (hasCodingTool && (CODE_SIGNAL_RE.test(trace.content) || CODE_SIGNAL_RE.test(trace.reasoning_content))) {
      return "coding";
    }
    return "tool_call";
  }
  if (
    CODE_SIGNAL_RE.test(trace.content) ||
    CODE_SIGNAL_RE.test(trace.prompt_preview) ||
    (trace.has_tools_declared && CODE_SIGNAL_RE.test(trace.reasoning_content))
  ) {
    return "coding";
  }
  if (trace.reasoning_tokens >= 96 || trace.reasoning_content.length >= 384) {
    return "thinking";
  }
  return "chat";
}

export function computeDedupHash(trace: IngestTrace): string {
  const h = createHash("sha256");
  h.update(trace.model);
  h.update("\0");
  if (trace.prompt_token_ids && trace.prompt_token_ids.length > 0) {
    h.update("pids:");
    h.update(trace.prompt_token_ids.join(","));
  } else {
    h.update("pp:");
    h.update(trace.prompt_preview);
  }
  h.update("\0");
  if (trace.completion_token_ids && trace.completion_token_ids.length > 0) {
    h.update("cids:");
    h.update(trace.completion_token_ids.join(","));
  } else {
    h.update("rc:");
    h.update(trace.reasoning_content);
    h.update("\0");
    h.update(trace.content);
    for (const tc of trace.tool_calls) {
      h.update("\0");
      h.update(tc.name);
      h.update(":");
      h.update(tc.arguments);
    }
  }
  return h.digest("hex");
}

/** Deterministic 80/10/10 split keyed by prompt prefix anchor so multi-turn
 *  sessions never leak across train/val/test. */
export function assignSplit(trace: IngestTrace): SplitName {
  const h = createHash("sha256");
  h.update(String(trace.user_id));
  h.update(":");
  if (trace.prompt_token_ids && trace.prompt_token_ids.length > 0) {
    // Anchor on the first 256 prompt tokens (system + session header)
    h.update(trace.prompt_token_ids.slice(0, 256).join(","));
  } else {
    h.update(trace.prompt_preview.slice(0, 256));
  }
  const digest = h.digest();
  const bucket = ((digest[0] ?? 0) * 256 + (digest[1] ?? 0)) % 100;
  if (bucket < 80) return "train";
  if (bucket < 90) return "val";
  return "test";
}

function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid] ?? 0;
  }
  return ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2;
}

function shardDateName(tsMs: number): string {
  const d = new Date(tsMs);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}.jsonl`;
}

interface LifetimeCategoryTotals {
  trajectories: number;
  supervised_tokens: number;
  prompt_tokens: number;
}

interface LifetimeSplitTotals {
  trajectories: number;
  supervised_tokens: number;
}

interface LifetimeCache {
  dataVersion: number;
  hasTriggers: boolean;
  agg: {
    trajectories: number;
    supervised_tokens: number;
    prompt_tokens: number;
    cached_tokens: number;
    thinking_tokens: number;
    tool_trace_tokens: number;
    tool_calls_total: number;
    long_context_trajectories: number;
    exact_id_trajectories: number;
    last_ingest_ms: number | null;
  };
  categories: Record<TraceCategory, LifetimeCategoryTotals>;
  splits: Record<SplitName, LifetimeSplitTotals>;
}

export class TraceBucketStore {
  readonly bucketDir: string;
  readonly tracesDir: string;
  readonly dbPath: string;
  private readonly db: Database;
  private readonly readStatsTx: (recentLimit: number) => BucketStats;
  private lifetime: LifetimeCache | undefined;

  constructor(bucketDir: string) {
    this.bucketDir = bucketDir;
    this.tracesDir = join(bucketDir, "traces");
    this.dbPath = join(bucketDir, "bucket.sqlite");
    mkdirSync(this.tracesDir, { recursive: true, mode: 0o700 });
    this.db = new Database(this.dbPath, { create: true });
    this.db.exec("PRAGMA journal_mode = WAL;");
    this.db.exec("PRAGMA synchronous = NORMAL;");
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        request_id TEXT NOT NULL,
        dedup_sha256 TEXT NOT NULL UNIQUE,
        ts_ms INTEGER NOT NULL,
        model TEXT NOT NULL,
        user_id INTEGER NOT NULL,
        category TEXT NOT NULL,
        split TEXT NOT NULL,
        finish_reason TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL,
        cached_tokens INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL,
        reasoning_tokens INTEGER NOT NULL,
        tool_call_count INTEGER NOT NULL,
        has_exact_ids INTEGER NOT NULL,
        is_long_context INTEGER NOT NULL,
        ttft_ms INTEGER NOT NULL,
        decode_tok_s REAL NOT NULL,
        prompt_preview TEXT NOT NULL,
        reasoning_preview TEXT NOT NULL,
        content_preview TEXT NOT NULL,
        tool_names_json TEXT NOT NULL,
        shard_file TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(ts_ms DESC);
      CREATE INDEX IF NOT EXISTS idx_traces_cat ON traces(category);
      CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value INTEGER NOT NULL
      );
      INSERT OR IGNORE INTO meta(key, value) VALUES ('duplicates_skipped', 0);
    `);
    this.readStatsTx = this.db.transaction((recentLimit: number) => this.readStats(recentLimit));
  }

  close(): void {
    this.db.close();
  }

  ingest(trace: IngestTrace): IngestResult {
    const category = classifyTrace(trace);
    const split = assignSplit(trace);
    const dedupSha = computeDedupHash(trace);
    const shardName = shardDateName(trace.ts_ms);
    const hasExactIds =
      Boolean(trace.prompt_token_ids && trace.prompt_token_ids.length > 0) &&
      Boolean(trace.completion_token_ids && trace.completion_token_ids.length > 0);
    const isLongContext = trace.prompt_tokens >= DFLY2_TARGETS.longContextMinPromptTokens;
    const toolNames = trace.tool_calls.map((t) => t.name);

    const existing = this.db
      .query<{ id: number }, [string]>("SELECT id FROM traces WHERE dedup_sha256 = ?")
      .get(dedupSha);
    // A trigger can rewrite or suppress a row, or keep a write even if it raises FAIL.
    if (this.lifetime?.hasTriggers) this.lifetime = undefined;
    if (existing) {
      this.db.exec("UPDATE meta SET value = value + 1 WHERE key = 'duplicates_skipped'");
      return {
        accepted: true,
        duplicate: true,
        request_id: trace.request_id,
        category,
        split,
        supervised_tokens: 0,
      };
    }

    const recordForDisk = {
      schema_version: 1,
      dedup_sha256: dedupSha,
      category,
      split,
      is_long_context: isLongContext,
      ...trace,
    };
    const shardPath = join(this.tracesDir, shardName);
    appendFileSync(shardPath, `${JSON.stringify(recordForDisk)}\n`, {
      encoding: "utf8",
      mode: 0o600,
    });

    const { changes } = this.db
      .query(
        `INSERT INTO traces (
          request_id, dedup_sha256, ts_ms, model, user_id, category, split,
          finish_reason, prompt_tokens, cached_tokens, completion_tokens,
          reasoning_tokens, tool_call_count, has_exact_ids, is_long_context,
          ttft_ms, decode_tok_s, prompt_preview, reasoning_preview,
          content_preview, tool_names_json, shard_file
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        trace.request_id,
        dedupSha,
        trace.ts_ms,
        trace.model,
        trace.user_id,
        category,
        split,
        trace.finish_reason,
        trace.prompt_tokens,
        trace.cached_tokens,
        trace.completion_tokens,
        trace.reasoning_tokens,
        trace.tool_calls.length,
        hasExactIds ? 1 : 0,
        isLongContext ? 1 : 0,
        trace.ttft_ms,
        trace.decode_tok_s,
        trace.prompt_preview.slice(0, 400),
        trace.reasoning_content.slice(0, 600),
        trace.content.slice(0, 600),
        JSON.stringify(toolNames),
        shardName,
      );

    const lifetime = this.lifetime;
    if (lifetime && changes === 1) {
      // Externally written rows can seed subtotals that JS addition cannot round exactly.
      if (!this.hasSafeCounters(lifetime)) {
        this.lifetime = undefined;
      } else {
        const { agg, categories, splits } = lifetime;
        const cat = categories[category];
        const group = splits[split];
        agg.trajectories++;
        agg.supervised_tokens += trace.completion_tokens;
        agg.prompt_tokens += trace.prompt_tokens;
        agg.cached_tokens += trace.cached_tokens;
        agg.thinking_tokens += trace.reasoning_tokens;
        agg.tool_calls_total += toolNames.length;
        if (toolNames.length > 0) agg.tool_trace_tokens += trace.completion_tokens;
        if (isLongContext) agg.long_context_trajectories++;
        if (hasExactIds) agg.exact_id_trajectories++;
        agg.last_ingest_ms = Math.max(agg.last_ingest_ms ?? trace.ts_ms, trace.ts_ms);
        cat.trajectories++;
        cat.supervised_tokens += trace.completion_tokens;
        cat.prompt_tokens += trace.prompt_tokens;
        group.trajectories++;
        group.supervised_tokens += trace.completion_tokens;
        // SQLite sums integers exactly beyond the range of JS addition.
        if (!this.hasSafeCounters(lifetime)) this.lifetime = undefined;
      }
    }

    return {
      accepted: true,
      duplicate: false,
      request_id: trace.request_id,
      category,
      split,
      supervised_tokens: trace.completion_tokens,
    };
  }

  private hasSafeCounters(lifetime: LifetimeCache): boolean {
    const { agg, categories, splits } = lifetime;
    return (
      Object.values(agg).every((v) => v === null || Number.isSafeInteger(v)) &&
      Object.values(categories).every(
        (c) =>
          Number.isSafeInteger(c.trajectories) &&
          Number.isSafeInteger(c.supervised_tokens) &&
          Number.isSafeInteger(c.prompt_tokens),
      ) &&
      Object.values(splits).every(
        (s) => Number.isSafeInteger(s.trajectories) && Number.isSafeInteger(s.supervised_tokens),
      )
    );
  }

  private loadLifetime(dataVersion: number): LifetimeCache {
    const agg = this.db
      .query<LifetimeCache["agg"], []>(
        `SELECT
          COUNT(*) AS trajectories,
          COALESCE(SUM(completion_tokens), 0) AS supervised_tokens,
          COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
          COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
          COALESCE(SUM(reasoning_tokens), 0) AS thinking_tokens,
          COALESCE(SUM(CASE WHEN tool_call_count > 0 THEN completion_tokens ELSE 0 END), 0) AS tool_trace_tokens,
          COALESCE(SUM(tool_call_count), 0) AS tool_calls_total,
          COALESCE(SUM(is_long_context), 0) AS long_context_trajectories,
          COALESCE(SUM(has_exact_ids), 0) AS exact_id_trajectories,
          MAX(ts_ms) AS last_ingest_ms
        FROM traces`,
      )
      .get();

    if (!agg) throw new Error("Missing trace totals");
    // The category index lacks token counts, so walking it revisits the table for every row.
    const catRows = this.db
      .query<LifetimeCategoryTotals & { category: string }, []>(
        `SELECT category, COUNT(*) AS trajectories,
          COALESCE(SUM(completion_tokens), 0) AS supervised_tokens,
          COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens
         FROM traces NOT INDEXED GROUP BY category`,
      )
      .all();
    const splitRows = this.db
      .query<LifetimeSplitTotals & { split: string }, []>(
        `SELECT split, COUNT(*) AS trajectories,
          COALESCE(SUM(completion_tokens), 0) AS supervised_tokens
         FROM traces GROUP BY split`,
      )
      .all();
    const getCategory = (category: TraceCategory) =>
      catRows.find((r) => r.category === category) ?? {
        trajectories: 0,
        supervised_tokens: 0,
        prompt_tokens: 0,
      };
    const getSplit = (split: SplitName) => {
      const row = splitRows.find((r) => r.split === split);
      return { trajectories: row?.trajectories ?? 0, supervised_tokens: row?.supervised_tokens ?? 0 };
    };
    return {
      dataVersion,
      hasTriggers: this.db
        .query("SELECT 1 FROM sqlite_schema WHERE type = 'trigger' LIMIT 1")
        .get() !== null,
      agg,
      categories: {
        coding: getCategory("coding"),
        thinking: getCategory("thinking"),
        tool_call: getCategory("tool_call"),
        chat: getCategory("chat"),
      },
      splits: { train: getSplit("train"), val: getSplit("val"), test: getSplit("test") },
    };
  }

  getStats(recentLimit = 40): BucketStats {
    // Pin the version check and all queries to one SQLite snapshot.
    return this.readStatsTx(recentLimit);
  }

  private readStats(recentLimit: number): BucketStats {
    const now = Date.now();
    // Only commits by other connections change this connection's data_version.
    const version = this.db.query<{ data_version: number }, []>("PRAGMA data_version").get();
    if (!version) throw new Error("Missing SQLite data version");
    if (this.lifetime?.dataVersion !== version.data_version) {
      this.lifetime = this.loadLifetime(version.data_version);
    }
    const { agg, categories: categoryCounts, splits } = this.lifetime;
    const dupRow = this.db
      .query<{ value: number }, []>("SELECT value FROM meta WHERE key = 'duplicates_skipped'")
      .get();

    const trajectories = agg.trajectories;
    const supervisedTokens = agg.supervised_tokens;
    const promptTokens = agg.prompt_tokens;
    const cachedTokens = agg.cached_tokens;
    const thinkingTokens = agg.thinking_tokens;
    const toolTraceTokens = agg.tool_trace_tokens;
    const directContentTokens = Math.max(0, supervisedTokens - thinkingTokens);
    const longContextTrajectories = agg.long_context_trajectories;
    const exactIdTrajectories = agg.exact_id_trajectories;
    const longContextShare = trajectories > 0 ? longContextTrajectories / trajectories : 0;
    const exactIdShare = trajectories > 0 ? exactIdTrajectories / trajectories : 0;

    const perfRows = this.db
      .query<{ ttft_ms: number; decode_tok_s: number }, []>(
        "SELECT ttft_ms, decode_tok_s FROM traces ORDER BY id DESC LIMIT 200",
      )
      .all();
    const medianTtft = median(perfRows.map((r) => r.ttft_ms).filter((v) => v > 0));
    const medianTps = median(perfRows.map((r) => r.decode_tok_s).filter((v) => v > 0));

    const categories: CategoryQuota[] = (["coding", "thinking", "tool_call", "chat"] as const).map(
      (cat) => {
        const row = categoryCounts[cat];
        const targetShare = DFLY2_TARGETS.categoryShares[cat];
        const sup = row.supervised_tokens;
        const actualShare = supervisedTokens > 0 ? sup / supervisedTokens : 0;
        return {
          category: cat,
          label: CATEGORY_LABELS[cat],
          target_share: targetShare,
          target_tokens: Math.round(DFLY2_TARGETS.fullTokens * targetShare),
          trajectories: row.trajectories,
          supervised_tokens: sup,
          prompt_tokens: row.prompt_tokens,
          actual_share: actualShare,
          delta_share: actualShare - targetShare,
        };
      },
    );

    const cutoff24h = now - 24 * 3_600_000;
    const window24h = this.db
      .query<{ trajectories: number; tokens: number; first_ts: number | null }, [number]>(
        `SELECT COUNT(*) AS trajectories, COALESCE(SUM(completion_tokens), 0) AS tokens,
          MIN(ts_ms) AS first_ts FROM traces WHERE ts_ms >= ?`,
      )
      .get(cutoff24h);
    const elapsedHours =
      window24h && window24h.first_ts !== null && window24h.trajectories > 0
        ? Math.max((now - window24h.first_ts) / 3_600_000, 1 / 60)
        : 0;
    const tokensPerHour24h = elapsedHours > 0 ? (window24h?.tokens ?? 0) / elapsedHours : 0;
    const trajPerHour24h = elapsedHours > 0 ? (window24h?.trajectories ?? 0) / elapsedHours : 0;
    const remainingToFull = Math.max(0, DFLY2_TARGETS.fullTokens - supervisedTokens);
    const etaHours =
      remainingToFull === 0
        ? 0
        : tokensPerHour24h > 0
          ? remainingToFull / tokensPerHour24h
          : null;

    const hourBucketMs = 3_600_000;
    const currentHourStart = Math.floor(now / hourBucketMs) * hourBucketMs;
    const firstHourStart = currentHourStart - 23 * hourBucketMs;
    const hourRows = this.db
      .query<{ hour_ms: number; supervised_tokens: number; trajectories: number }, [number]>(
        `SELECT (ts_ms / 3600000) * 3600000 AS hour_ms,
          COALESCE(SUM(completion_tokens), 0) AS supervised_tokens,
          COUNT(*) AS trajectories
         FROM traces WHERE ts_ms >= ?
         GROUP BY hour_ms ORDER BY hour_ms ASC`,
      )
      .all(firstHourStart);
    const hourMap = new Map(hourRows.map((r) => [r.hour_ms, r]));
    const hourlySeries: HourlyPoint[] = [];
    for (let i = 0; i < 24; i++) {
      const hMs = firstHourStart + i * hourBucketMs;
      const r = hourMap.get(hMs);
      hourlySeries.push({
        hour_ms: hMs,
        supervised_tokens: r?.supervised_tokens ?? 0,
        trajectories: r?.trajectories ?? 0,
      });
    }

    const milestones: MilestoneStatus[] = [
      {
        id: "adapt_5m",
        label: "5M LoRA adapt",
        description: "Minimum real traces to verify acceptance gain over DSpark on Spellbreak weights.",
        target_tokens: DFLY2_TARGETS.adaptTokens,
        target_trajectories: DFLY2_TARGETS.adaptTrajectories,
        reached:
          supervisedTokens >= DFLY2_TARGETS.adaptTokens &&
          trajectories >= DFLY2_TARGETS.adaptTrajectories,
        pct: Math.min(100, (supervisedTokens / DFLY2_TARGETS.adaptTokens) * 100),
      },
      {
        id: "full_20m",
        label: "20M full DFly2",
        description: "A1 §3.1 full 3-epoch corpus (4,000 trajectories, 80/10/10 sealed split).",
        target_tokens: DFLY2_TARGETS.fullTokens,
        target_trajectories: DFLY2_TARGETS.fullTrajectories,
        reached:
          supervisedTokens >= DFLY2_TARGETS.fullTokens &&
          trajectories >= DFLY2_TARGETS.fullTrajectories,
        pct: Math.min(100, (supervisedTokens / DFLY2_TARGETS.fullTokens) * 100),
      },
      {
        id: "stretch_50m",
        label: "50M max speed",
        description: "Deep multi-repo coding, long-thinking, and tool-loop saturation for peak tau.",
        target_tokens: DFLY2_TARGETS.stretchTokens,
        target_trajectories: DFLY2_TARGETS.stretchTrajectories,
        reached:
          supervisedTokens >= DFLY2_TARGETS.stretchTokens &&
          trajectories >= DFLY2_TARGETS.stretchTrajectories,
        pct: Math.min(100, (supervisedTokens / DFLY2_TARGETS.stretchTokens) * 100),
      },
    ];

    const balancedBuckets = categories.every(
      (c) => c.supervised_tokens >= c.target_tokens * 0.6,
    );
    const readiness: ReadinessCheck[] = [
      {
        id: "tokens_20m",
        label: "20M supervised output tokens",
        detail: `${supervisedTokens.toLocaleString("en-US")} / ${DFLY2_TARGETS.fullTokens.toLocaleString("en-US")} tokens`,
        passed: supervisedTokens >= DFLY2_TARGETS.fullTokens,
      },
      {
        id: "traj_4k",
        label: "4,000 unique trajectories",
        detail: `${trajectories.toLocaleString("en-US")} / ${DFLY2_TARGETS.fullTrajectories.toLocaleString("en-US")} trajectories`,
        passed: trajectories >= DFLY2_TARGETS.fullTrajectories,
      },
      {
        id: "exact_ids",
        label: "Exact token IDs (>= 95% coverage)",
        detail: `${(exactIdShare * 100).toFixed(1)}% carry lossless prompt + completion IDs for DF2TRC2 replay`,
        passed: trajectories > 0 && exactIdShare >= 0.95,
      },
      {
        id: "long_ctx",
        label: "Long-context 8K+ share (>= 20%)",
        detail: `${(longContextShare * 100).toFixed(1)}% of trajectories have >= 8,192 prompt tokens (target 25%)`,
        passed: trajectories > 0 && longContextShare >= 0.2,
      },
      {
        id: "mix_balance",
        label: "All 4 A1 §3.1 buckets populated (>= 60% of quota)",
        detail: "Coding 30%, Thinking 25%, Tool calls 25%, Chat 20%",
        passed: balancedBuckets,
      },
    ];

    const recentRows = this.db
      .query<
        {
          id: number;
          request_id: string;
          ts_ms: number;
          model: string;
          user_id: number;
          category: string;
          split: string;
          finish_reason: string;
          prompt_tokens: number;
          cached_tokens: number;
          completion_tokens: number;
          reasoning_tokens: number;
          tool_call_count: number;
          has_exact_ids: number;
          is_long_context: number;
          ttft_ms: number;
          decode_tok_s: number;
          prompt_preview: string;
          reasoning_preview: string;
          content_preview: string;
          tool_names_json: string;
        },
        [number]
      >(
        `SELECT id, request_id, ts_ms, model, user_id, category, split, finish_reason,
          prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens,
          tool_call_count, has_exact_ids, is_long_context, ttft_ms, decode_tok_s,
          prompt_preview, reasoning_preview, content_preview, tool_names_json
         FROM traces ORDER BY id DESC LIMIT ?`,
      )
      .all(Math.max(1, Math.min(recentLimit, 200)));

    const recentTraces: RecentTraceSummary[] = recentRows.map((r) => {
      let toolNames: string[] = [];
      try {
        const parsed: unknown = JSON.parse(r.tool_names_json);
        if (Array.isArray(parsed)) {
          toolNames = parsed.filter((x): x is string => typeof x === "string");
        }
      } catch {
        toolNames = [];
      }
      const cat: TraceCategory =
        r.category === "coding" ||
        r.category === "thinking" ||
        r.category === "tool_call" ||
        r.category === "chat"
          ? r.category
          : "chat";
      const sp: SplitName = r.split === "train" || r.split === "val" || r.split === "test" ? r.split : "train";
      return {
        id: r.id,
        request_id: r.request_id,
        ts_ms: r.ts_ms,
        model: r.model,
        user_id: r.user_id,
        category: cat,
        split: sp,
        finish_reason: r.finish_reason,
        prompt_tokens: r.prompt_tokens,
        cached_tokens: r.cached_tokens,
        completion_tokens: r.completion_tokens,
        reasoning_tokens: r.reasoning_tokens,
        tool_call_count: r.tool_call_count,
        has_exact_ids: r.has_exact_ids === 1,
        is_long_context: r.is_long_context === 1,
        ttft_ms: r.ttft_ms,
        decode_tok_s: r.decode_tok_s,
        prompt_preview: r.prompt_preview,
        reasoning_preview: r.reasoning_preview,
        content_preview: r.content_preview,
        tool_names: toolNames,
      };
    });

    let shardFiles = 0;
    let jsonlBytes = 0;
    if (existsSync(this.tracesDir)) {
      for (const entry of readdirSync(this.tracesDir)) {
        if (!entry.endsWith(".jsonl")) continue;
        shardFiles += 1;
        jsonlBytes += statSync(join(this.tracesDir, entry)).size;
      }
    }
    const sqliteBytes = existsSync(this.dbPath) ? statSync(this.dbPath).size : 0;
    let diskFreeBytes = 0;
    let diskTotalBytes = 0;
    try {
      const fs = statfsSync(this.bucketDir);
      diskFreeBytes = Number(fs.bavail) * Number(fs.bsize);
      diskTotalBytes = Number(fs.blocks) * Number(fs.bsize);
    } catch {
      diskFreeBytes = 0;
      diskTotalBytes = 0;
    }

    return {
      generated_at_ms: now,
      bucket_dir: this.bucketDir,
      primary_target_tokens: DFLY2_TARGETS.fullTokens,
      primary_target_trajectories: DFLY2_TARGETS.fullTrajectories,
      totals: {
        trajectories,
        duplicates_skipped: dupRow?.value ?? 0,
        supervised_tokens: supervisedTokens,
        prompt_tokens: promptTokens,
        cached_tokens: cachedTokens,
        total_tokens: promptTokens + supervisedTokens,
        thinking_tokens: thinkingTokens,
        tool_trace_tokens: toolTraceTokens,
        direct_content_tokens: directContentTokens,
        tool_calls_total: agg.tool_calls_total,
        long_context_trajectories: longContextTrajectories,
        long_context_share: longContextShare,
        exact_id_trajectories: exactIdTrajectories,
        exact_id_share: exactIdShare,
        median_ttft_ms: Math.round(medianTtft),
        median_decode_tok_s: Math.round(medianTps * 100) / 100,
        last_ingest_ms: agg.last_ingest_ms,
      },
      splits: {
        train: { ...splits.train },
        val: { ...splits.val },
        test: { ...splits.test },
      },
      storage: {
        shard_files: shardFiles,
        jsonl_bytes: jsonlBytes,
        sqlite_bytes: sqliteBytes,
        disk_free_bytes: diskFreeBytes,
        disk_total_bytes: diskTotalBytes,
      },
      rates: {
        tokens_per_hour_24h: Math.round(tokensPerHour24h),
        trajectories_per_hour_24h: Math.round(trajPerHour24h * 10) / 10,
        eta_hours_to_full_20m: etaHours !== null ? Math.round(etaHours * 10) / 10 : null,
      },
      milestones,
      categories,
      readiness,
      ready_to_train: readiness.every((r) => r.passed),
      hourly_series: hourlySeries,
      recent_traces: recentTraces,
    };
  }

  buildExportManifest(): Record<string, unknown> {
    const stats = this.getStats(0);
    const shards = existsSync(this.tracesDir)
      ? readdirSync(this.tracesDir)
          .filter((f) => f.endsWith(".jsonl"))
          .sort()
          .map((name) => ({
            file: `traces/${name}`,
            bytes: statSync(join(this.tracesDir, name)).size,
          }))
      : [];
    return {
      schema: "halomesh-dfly2-bucket-manifest-v1",
      generated_at_iso: new Date(stats.generated_at_ms).toISOString(),
      bucket_dir: this.bucketDir,
      ready_to_train: stats.ready_to_train,
      totals: stats.totals,
      splits: stats.splits,
      categories: stats.categories,
      shards,
    };
  }
}
