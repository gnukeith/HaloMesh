import { Database, SQLiteError } from "bun:sqlite";
import { afterEach, describe, expect, setSystemTime, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { IngestTrace } from "../shared/types";
import {
  assignSplit,
  classifyTrace,
  parseIngestTrace,
  TraceBucketStore,
} from "./store";

const tempDirs: string[] = [];

afterEach(() => {
  setSystemTime();
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

function makeTempStore(): TraceBucketStore {
  const dir = mkdtempSync(join(tmpdir(), "dfly-bucket-test-"));
  tempDirs.push(dir);
  return new TraceBucketStore(dir);
}

function trace(id: string, fields: Partial<IngestTrace> = {}): IngestTrace {
  const parsed = parseIngestTrace({
    request_id: id,
    model: "test",
    prompt_tokens: 10,
    completion_tokens: 5,
    content: id,
    ...fields,
  });
  if (!parsed.ok) throw new Error(parsed.error);
  return parsed.trace;
}

function insertExternalRow(
  dbPath: string,
  row: {
    requestId: string;
    category: string;
    split: string;
    promptTokens?: number | string;
    completionTokens?: number | string;
  },
): void {
  const db = new Database(dbPath);
  try {
    db.query(
      `INSERT INTO traces (
        request_id, dedup_sha256, ts_ms, model, user_id, category, split,
        finish_reason, prompt_tokens, cached_tokens, completion_tokens,
        reasoning_tokens, tool_call_count, has_exact_ids, is_long_context,
        ttft_ms, decode_tok_s, prompt_preview, reasoning_preview,
        content_preview, tool_names_json, shard_file
      ) VALUES (?, ?, 1000, 'test', 0, ?, ?, 'stop', ?, 0, ?, 0, 0, 0, 0, 100, 10, '', '', '', '[]', 'external.jsonl')`,
    ).run(
      row.requestId,
      `${row.requestId}-sha`,
      row.category,
      row.split,
      row.promptTokens ?? 0,
      row.completionTokens ?? 0,
    );
  } finally {
    db.close();
  }
}

describe("TraceBucketStore", () => {
  test("classifies coding, thinking, tool_call, and chat traces", () => {
    const coding = parseIngestTrace({
      request_id: "r1",
      model: "deepseek-v4.1-flash-1214",
      prompt_tokens: 9000,
      completion_tokens: 400,
      content: "```rust\npub fn add(a: u32, b: u32) -> u32 { a + b }\n```",
    });
    expect(coding.ok).toBe(true);
    if (coding.ok) expect(classifyTrace(coding.trace)).toBe("coding");

    const tool = parseIngestTrace({
      request_id: "r2",
      model: "deepseek-v4.1-flash-1214",
      prompt_tokens: 2048,
      completion_tokens: 180,
      tool_calls: [{ name: "web_search", arguments: '{"q":"rocm"}' }],
    });
    expect(tool.ok).toBe(true);
    if (tool.ok) expect(classifyTrace(tool.trace)).toBe("tool_call");

    const thinking = parseIngestTrace({
      request_id: "r3",
      model: "deepseek-v4.1-flash-1214",
      prompt_tokens: 1024,
      completion_tokens: 600,
      reasoning_tokens: 420,
      reasoning_content: "Let me work through the derivation step by step.",
      content: "The bound is 128.",
    });
    expect(thinking.ok).toBe(true);
    if (thinking.ok) expect(classifyTrace(thinking.trace)).toBe("thinking");

    const chat = parseIngestTrace({
      request_id: "r4",
      model: "deepseek-v4.1-flash-1214",
      prompt_tokens: 512,
      completion_tokens: 48,
      content: "Sure, we can schedule that for tomorrow morning.",
    });
    expect(chat.ok).toBe(true);
    if (chat.ok) expect(classifyTrace(chat.trace)).toBe("chat");
  });

  test("deduplicates identical traces and tracks stats accurately", () => {
    const store = makeTempStore();
    const raw = {
      request_id: "req-1",
      ts_ms: Date.now(),
      model: "deepseek-v4.1-flash-1214",
      user_id: 3,
      stream: true,
      finish_reason: "tool_calls",
      prompt_tokens: 10_000,
      cached_tokens: 8_192,
      completion_tokens: 512,
      reasoning_tokens: 220,
      ttft_ms: 420,
      decode_tok_s: 38.4,
      prompt_token_ids: [1, 2, 3, 4],
      completion_token_ids: [10, 11, 12],
      prompt_preview: "Refactor the scheduler",
      reasoning_content: "Inspecting the queue bounds first.",
      content: "",
      tool_calls: [{ name: "read_file", arguments: '{"path":"src/ffi.rs"}' }],
    };
    const parsed = parseIngestTrace(raw);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const first = store.ingest(parsed.trace);
    expect(first.duplicate).toBe(false);
    expect(first.supervised_tokens).toBe(512);

    const second = store.ingest(parsed.trace);
    expect(second.duplicate).toBe(true);
    expect(second.supervised_tokens).toBe(0);

    const stats = store.getStats();
    expect(stats.totals.trajectories).toBe(1);
    expect(stats.totals.duplicates_skipped).toBe(1);
    expect(stats.totals.supervised_tokens).toBe(512);
    expect(stats.totals.thinking_tokens).toBe(220);
    expect(stats.totals.long_context_trajectories).toBe(1);
    expect(stats.totals.exact_id_trajectories).toBe(1);
    expect(stats.storage.shard_files).toBe(1);
    store.close();
  });

  test("counts only new traces across live reads, backdated inserts and restart", () => {
    const now = Date.UTC(2026, 0, 2, 12);
    setSystemTime(now);
    const store = makeTempStore();
    const empty = store.getStats();
    expect(empty.totals.trajectories).toBe(0);
    expect(empty.totals.last_ingest_ms).toBeNull();
    const first = trace("first", { ttft_ms: 10, decode_tok_s: 40 });
    store.ingest(first);
    const snapshot = store.getStats();
    const older = trace("older", {
      ts_ms: now - 86_400_000,
      prompt_tokens: 8192,
      cached_tokens: 500,
      completion_tokens: 120,
      reasoning_tokens: 100,
      prompt_token_ids: [1, 2],
      completion_token_ids: [3],
      tool_calls: [{ name: "lookup", arguments: "{}" }],
      ttft_ms: 30,
      decode_tok_s: 23,
    });
    store.ingest(older);
    expect(store.ingest(first).duplicate).toBe(true);
    const stats = store.getStats(0);
    expect(stats.recent_traces.map((t) => t.request_id)).toEqual(["older"]);
    expect(stats.totals).toMatchObject({
      trajectories: 2,
      duplicates_skipped: 1,
      last_ingest_ms: now,
      supervised_tokens: 125,
      prompt_tokens: 8202,
      cached_tokens: 500,
      thinking_tokens: 100,
      tool_trace_tokens: 120,
      tool_calls_total: 1,
      long_context_trajectories: 1,
      exact_id_trajectories: 1,
      median_ttft_ms: 20,
      median_decode_tok_s: 31.5,
    });
    expect(stats.categories.map((c) => c.supervised_tokens)).toEqual([0, 0, 120, 5]);
    expect(stats.splits.val).toEqual({ trajectories: 1, supervised_tokens: 120 });
    expect(snapshot.splits.val.trajectories).toBe(0);
    expect(snapshot.totals.trajectories).toBe(1);
    const manifest = store.buildExportManifest();
    store.close();
    const reopened = new TraceBucketStore(store.bucketDir);
    expect(reopened.buildExportManifest()).toEqual(manifest);
    reopened.close();
  });

  test("sees commits from other writers, including edits without a row count change", () => {
    const store = makeTempStore();
    const other = new TraceBucketStore(store.bucketDir);
    const first = trace("first");
    store.ingest(first);
    expect(store.getStats().totals.trajectories).toBe(1);
    other.ingest(trace("external"));
    other.ingest(first);
    store.ingest(trace("local"));
    const stats = store.getStats();
    expect(stats.totals.trajectories).toBe(3);
    expect(stats.totals.duplicates_skipped).toBe(1);
    expect(other.getStats().totals).toEqual(stats.totals);
    other.close();

    const writer = new Database(store.dbPath);
    writer.exec("UPDATE traces SET completion_tokens = 7, category = 'coding', split = 'test'");
    const edited = store.getStats();
    expect(edited.totals.supervised_tokens).toBe(21);
    expect(edited.categories.map((c) => c.trajectories)).toEqual([3, 0, 0, 0]);
    expect(edited.splits.test).toEqual({ trajectories: 3, supervised_tokens: 21 });
    writer.exec("DELETE FROM traces");
    expect(store.getStats().totals.last_ingest_ms).toBeNull();
    writer.close();
    store.close();
  });

  test("tracks committed rows and live shard sizes when triggers interrupt inserts", () => {
    const store = makeTempStore();
    const db = new Database(store.dbPath);
    db.exec("CREATE TRIGGER reject BEFORE INSERT ON traces BEGIN SELECT RAISE(ABORT, 'reject'); END");
    const before = store.getStats();
    expect(() => store.ingest(trace("rejected"))).toThrow(SQLiteError);
    const after = store.getStats();
    expect(after.totals).toEqual(before.totals);
    expect(after.storage.jsonl_bytes).toBeGreaterThan(before.storage.jsonl_bytes);

    // FAIL, unlike ABORT, keeps changes made before the trigger raised the error.
    db.exec(`
      DROP TRIGGER reject;
      CREATE TRIGGER fail AFTER INSERT ON traces BEGIN SELECT RAISE(FAIL, 'failed'); END;
    `);
    expect(store.getStats().totals.trajectories).toBe(0);
    expect(() => store.ingest(trace("committed"))).toThrow(SQLiteError);
    const kept = store.getStats();
    expect(kept.recent_traces.map((t) => t.request_id)).toEqual(["committed"]);
    expect(kept.totals.trajectories).toBe(1);
    db.exec(`
      DROP TRIGGER fail;
      CREATE TRIGGER redirect BEFORE INSERT ON traces BEGIN
        UPDATE traces SET completion_tokens = 17;
        SELECT RAISE(IGNORE);
      END;
    `);
    expect(store.getStats().totals.supervised_tokens).toBe(5);
    store.ingest(trace("ignored"));
    expect(store.getStats().totals.supervised_tokens).toBe(17);
    db.close();
    store.close();
  });

  test("preserves SQLite sums past the safe integer range", () => {
    const store = makeTempStore();
    store.ingest(trace("large", { prompt_tokens: Number.MAX_SAFE_INTEGER }));
    expect(store.getStats().totals.prompt_tokens).toBe(Number.MAX_SAFE_INTEGER);
    store.ingest(trace("two", { prompt_tokens: 2 }));
    store.ingest(trace("one", { prompt_tokens: 1 }));
    expect(store.getStats().totals.prompt_tokens).toBe(Number.MAX_SAFE_INTEGER + 3);
    store.close();
  });

  test("keeps cached category subtotals exact past the safe integer range", () => {
    const store = makeTempStore();
    store.ingest(trace("chat-1", { prompt_tokens: Number.MAX_SAFE_INTEGER, content: "plain chat" }));
    insertExternalRow(store.dbPath, {
      requestId: "offset",
      category: "coding",
      split: "train",
      promptTokens: -100,
      completionTokens: 5,
    });
    store.getStats();
    store.ingest(trace("chat-2", { prompt_tokens: 2, content: "plain chat two" }));
    store.ingest(trace("chat-3", { prompt_tokens: 1, content: "plain chat one" }));
    const stats = store.getStats();
    expect(stats.categories.find((c) => c.category === "chat")?.prompt_tokens).toBe(
      9_007_199_254_740_994,
    );
    store.close();
  });

  test("keeps cached split subtotals exact past the safe integer range", () => {
    const store = makeTempStore();
    const seeded = store.ingest(trace("split-1", { completion_tokens: 5, content: "plain chat" }));
    const otherSplit = (["train", "val", "test"] as const).find((s) => s !== seeded.split);
    if (!otherSplit) throw new Error("missing split");
    insertExternalRow(store.dbPath, {
      requestId: "split-big",
      category: seeded.category,
      split: seeded.split,
      completionTokens: Number.MAX_SAFE_INTEGER - 5,
    });
    insertExternalRow(store.dbPath, {
      requestId: "split-offset",
      category: seeded.category,
      split: otherSplit,
      completionTokens: -100,
    });
    store.getStats();
    store.ingest(trace("split-2", { completion_tokens: 2, content: "plain chat two" }));
    store.ingest(trace("split-3", { completion_tokens: 1, content: "plain chat one" }));
    const stats = store.getStats();
    expect(stats.splits[seeded.split].supervised_tokens).toBe(9_007_199_254_740_994);
    expect(stats.totals.supervised_tokens).toBe(9_007_199_254_740_894);
    store.close();
  });

  test("does not increment an unsafe cached seed from externally written rows", () => {
    const store = makeTempStore();
    insertExternalRow(store.dbPath, {
      requestId: "negative-seed",
      category: "chat",
      split: "train",
      // String binding keeps the exact int64 beyond Number's safe range.
      promptTokens: "-9007199254740993",
    });
    store.getStats();
    store.ingest(trace("seed-update", { prompt_tokens: 2, completion_tokens: 0, content: "plain chat" }));
    const stats = store.getStats();
    expect(stats.categories.find((c) => c.category === "chat")?.prompt_tokens).toBe(
      -9_007_199_254_740_991,
    );
    expect(stats.totals.prompt_tokens).toBe(-9_007_199_254_740_991);
    store.close();
  });

  test("keeps cached category subtotals exact with externally written fractional and large rows", () => {
    const store = makeTempStore();
    insertExternalRow(store.dbPath, {
      requestId: "mixed-1",
      category: "chat",
      split: "train",
      completionTokens: 10_000_000_000_000_000,
    });
    insertExternalRow(store.dbPath, {
      requestId: "mixed-2",
      category: "chat",
      split: "train",
      completionTokens: 1.5,
    });
    insertExternalRow(store.dbPath, {
      requestId: "mixed-3",
      category: "coding",
      split: "train",
      completionTokens: -10_000_000_000_000_002,
    });
    insertExternalRow(store.dbPath, {
      requestId: "mixed-4",
      category: "coding",
      split: "train",
      completionTokens: 0.5,
    });
    expect(store.getStats().totals.supervised_tokens).toBe(0);
    store.ingest(trace("mixed-update", { completion_tokens: 1, content: "plain chat" }));
    const stats = store.getStats();
    expect(stats.totals.supervised_tokens).toBe(1);
    expect(stats.categories.find((c) => c.category === "chat")?.supervised_tokens).toBe(
      10_000_000_000_000_002,
    );
    store.close();
  });

  test("advances the hourly series and inclusive 24h window without writes", () => {
    const hour = 3_600_000;
    const now = Date.UTC(2026, 0, 2, 12);
    setSystemTime(now);
    const store = makeTempStore();
    store.ingest(trace("cutoff", { ts_ms: now - 24 * hour, completion_tokens: 240 }));
    store.ingest(trace("earliest hour", { ts_ms: now - 23 * hour, completion_tokens: 48 }));
    store.ingest(trace("latest", { completion_tokens: 24 }));
    const before = store.getStats();
    expect(before.rates.tokens_per_hour_24h).toBe(13);
    expect(before.hourly_series[0]?.supervised_tokens).toBe(48);
    setSystemTime(now + hour);
    const after = store.getStats();
    expect(after.generated_at_ms).toBe(now + hour);
    expect(after.rates.tokens_per_hour_24h).toBe(3);
    expect(after.hourly_series[0]?.supervised_tokens).toBe(0);
    expect(after.hourly_series.at(-2)?.supervised_tokens).toBe(24);
    setSystemTime(now + hour + 1);
    expect(store.getStats().rates.tokens_per_hour_24h).toBe(24);
    store.close();
  });

  test("uses the last 200 rows for medians independently of the recent limit", () => {
    const store = makeTempStore();
    for (let i = 1; i <= 201; i++) {
      store.ingest(trace(String(i), { ttft_ms: i, decode_tok_s: i / 2 }));
    }
    expect(store.getStats(500).recent_traces).toHaveLength(200);
    const stats = store.getStats(-1);
    expect(stats.recent_traces.map((t) => t.request_id)).toEqual(["201"]);
    expect(stats.totals.median_ttft_ms).toBe(102);
    expect(stats.totals.median_decode_tok_s).toBe(50.75);
    store.close();
  });

  test("keeps multi-turn prompts with the same prefix in the same split", () => {
    const a = parseIngestTrace({
      request_id: "a",
      model: "m",
      user_id: 3,
      prompt_tokens: 300,
      completion_tokens: 20,
      prompt_token_ids: Array.from({ length: 300 }, (_, i) => i + 1),
      completion_token_ids: [9, 8],
    });
    const b = parseIngestTrace({
      request_id: "b",
      model: "m",
      user_id: 3,
      prompt_tokens: 320,
      completion_tokens: 25,
      prompt_token_ids: [...Array.from({ length: 300 }, (_, i) => i + 1), 999, 1000],
      completion_token_ids: [7, 6],
    });
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) {
      expect(assignSplit(a.trace)).toBe(assignSplit(b.trace));
    }
  });

  test("rejects malformed payloads cleanly", () => {
    expect(parseIngestTrace(null).ok).toBe(false);
    expect(parseIngestTrace({ model: "m" }).ok).toBe(false);
    expect(parseIngestTrace({ request_id: "x", model: "m", prompt_tokens: -1, completion_tokens: 1 }).ok).toBe(
      false,
    );
  });
});
