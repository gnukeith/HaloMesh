import { afterEach, describe, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  assignSplit,
  classifyTrace,
  parseIngestTrace,
  TraceBucketStore,
} from "./store";

const tempDirs: string[] = [];

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

function makeTempStore(): TraceBucketStore {
  const dir = mkdtempSync(join(tmpdir(), "dfly-bucket-test-"));
  tempDirs.push(dir);
  return new TraceBucketStore(dir);
}

describe("TraceBucketStore", () => {
  test("concurrent startup waits for a writer and migrates a legacy schema only once", async () => {
    const original = makeTempStore();
    original.close();
    const db = new Database(original.dbPath);
    db.exec("ALTER TABLE traces DROP COLUMN producer_decode_tok_s; BEGIN IMMEDIATE");
    const open = () => Bun.spawn({
      cmd: [process.execPath, "-e", `
        import { TraceBucketStore } from "./store";
        console.log("ready");
        new TraceBucketStore(process.env.TEST_BUCKET).close();
      `],
      cwd: import.meta.dir,
      env: { TEST_BUCKET: original.bucketDir },
      stdout: "pipe", stderr: "pipe",
    });
    const workers = [open(), open()];
    try {
      for (const worker of workers) {
        const { value } = await worker.stdout.getReader().read();
        expect(new TextDecoder().decode(value).trim()).toBe("ready");
      }
      // Hold past the first SQLite wait so the bounded startup retry is exercised.
      await Bun.sleep(160);
    } finally {
      db.exec("ROLLBACK");
      db.close();
    }
    for (const worker of workers) {
      expect(await worker.exited, await new Response(worker.stderr).text()).toBe(0);
    }
    const reopened = new TraceBucketStore(original.bucketDir);
    expect(reopened.getStats().totals.median_producer_decode_tok_s).toBeNull();
    reopened.close();
  });

  test("timing coverage describes only the latest 200 retained first occurrences", () => {
    const store = makeTempStore();
    const ingest = (i: number, rate: number | null) => {
      const parsed = parseIngestTrace({
        model: "fixture", request_id: String(i), content: String(i),
        prompt_tokens: 4, completion_tokens: 3, producer_decode_tok_s: rate,
      });
      if (!parsed.ok) throw new Error(parsed.error);
      return store.ingest(parsed.trace);
    };
    ingest(0, 3);
    for (let i = 1; i < 200; i++) ingest(i, null);
    expect(store.getStats(0).totals.producer_decode_samples).toBe(1);
    ingest(200, null);
    expect(ingest(200, 7).duplicate).toBe(true);
    const stats = store.getStats(1);
    expect(stats.totals.trajectories).toBe(201);
    expect(stats.recent_traces[0]?.producer_decode_tok_s).toBeNull();
    expect(stats.totals.producer_decode_samples).toBe(0);
    expect(stats.totals.median_producer_decode_tok_s).toBeNull();
    expect(stats.totals.timing_window).toEqual({
      limit: 200, rows: 200, selection: "latest_unique_first_occurrences",
    });
    expect(store.buildExportManifest().totals).toEqual(stats.totals);
    store.close();
  });

  test("keeps producer timing separate from request rate across a legacy store upgrade", () => {
    const old = makeTempStore();
    const base = { model: "fixture", prompt_tokens: 9, completion_tokens: 3, decode_tok_s: 2 };
    const first = parseIngestTrace({ ...base, request_id: "old", content: "older" });
    if (!first.ok) throw new Error(first.error);
    old.ingest(first.trace);
    old.close();
    const db = new Database(old.dbPath);
    if (db.query("SELECT name FROM pragma_table_info('traces') WHERE name='producer_decode_tok_s'").get()) {
      db.exec("ALTER TABLE traces DROP COLUMN producer_decode_tok_s");
    }
    db.close();

    const store = new TraceBucketStore(old.bucketDir);
    expect(store.getStats().totals.median_producer_decode_tok_s).toBeNull();
    for (const [i, rate] of [null, 0, 15.125, 32.5].entries()) {
      const parsed = parseIngestTrace({
        ...base, request_id: `new-${i}`, content: `reply-${i}`, producer_decode_tok_s: rate,
      });
      if (!parsed.ok) throw new Error(parsed.error);
      expect(store.ingest(parsed.trace).duplicate).toBe(false);
      expect(store.ingest({ ...parsed.trace, producer_decode_tok_s: 12 }).duplicate).toBe(true);
    }
    store.close();
    const reopened = new TraceBucketStore(old.bucketDir);
    const stats = reopened.getStats();
    expect(stats.recent_traces.map((r) => r.producer_decode_tok_s)).toEqual([32.5, 15.125, 0, null, null]);
    expect(stats.totals.median_decode_tok_s).toBe(2);
    expect(stats.totals.median_producer_decode_tok_s).toBe(15.125);
    expect(stats.totals.producer_decode_samples).toBe(3);
    const records = readdirSync(old.tracesDir).flatMap((f) =>
      readFileSync(join(old.tracesDir, f), "utf8").trim().split("\n"));
    expect(records).toHaveLength(5);
    expect(records.some((line) => line.includes('"producer_decode_tok_s":15.125'))).toBe(true);
    reopened.close();
  });

  test("rejects malformed or impossible producer measurements", () => {
    const raw = { model: "fixture", request_id: "test", prompt_tokens: 1, completion_tokens: 2 };
    for (const value of ["12", true, -1, NaN, Infinity, {}, []]) {
      expect(parseIngestTrace({ ...raw, producer_decode_tok_s: value }).ok).toBe(false);
    }
    for (const n of [0, 1, 2.5]) {
      expect(parseIngestTrace({ ...raw, completion_tokens: n, producer_decode_tok_s: 5 }).ok).toBe(false);
    }
    expect(parseIngestTrace({ ...raw, completion_tokens: 1, producer_decode_tok_s: null }).ok).toBe(true);
  });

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
