import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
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

  test("keys message-based splits past the static harness prefix and keeps multi-turn sessions grouped", () => {
    const systemPrompt = "You are a coding harness. ".repeat(120);
    const tools = [
      {
        type: "function",
        function: {
          name: "write_file",
          parameters: {
            type: "object",
            properties: {
              path: { type: "string" },
              content: { type: "string" },
            },
          },
        },
      },
    ];
    const staticPrefixTokens = Array.from({ length: 300 }, (_, i) => i + 1);
    const parseTrace = (payload: Record<string, unknown>) => {
      const parsed = parseIngestTrace(payload);
      if (!parsed.ok) throw new Error(parsed.error);
      return parsed.trace;
    };
    const firstTask = "Refactor the scheduler queue in src/scheduler.rs";
    const turnOne = parseTrace({
      request_id: "conv-1-turn-1",
      model: "deepseek-v4.1-flash-1214",
      user_id: 17,
      prompt_tokens: 400,
      completion_tokens: 32,
      prompt_token_ids: staticPrefixTokens,
      completion_token_ids: [9001],
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: firstTask },
      ],
      tools,
    });
    const turnTwo = parseTrace({
      request_id: "conv-1-turn-2",
      model: "deepseek-v4.1-flash-1214",
      user_id: 17,
      prompt_tokens: 480,
      completion_tokens: 48,
      prompt_token_ids: [...staticPrefixTokens, 7001, 7002],
      completion_token_ids: [9002],
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: firstTask },
        { role: "assistant", content: "First pass done." },
        { role: "user", content: "Add a regression test now." },
      ],
      tools,
    });
    const blockTurn = parseTrace({
      request_id: "conv-1-block-turn",
      model: "deepseek-v4.1-flash-1214",
      user_id: 17,
      prompt_tokens: 420,
      completion_tokens: 24,
      prompt_token_ids: staticPrefixTokens,
      completion_token_ids: [9003],
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: [{ type: "text", text: firstTask }] },
      ],
      tools,
    });
    expect(assignSplit(turnOne)).toBe(assignSplit(turnTwo));
    expect(assignSplit(blockTurn)).toBe(assignSplit(turnOne));

    const counts: Record<"train" | "val" | "test", number> = { train: 0, val: 0, test: 0 };
    const total = 500;
    for (let index = 0; index < total; index++) {
      const trace = parseTrace({
        request_id: `task-${index}`,
        model: "deepseek-v4.1-flash-1214",
        user_id: 17,
        prompt_tokens: 600,
        completion_tokens: 96,
        prompt_token_ids: staticPrefixTokens,
        completion_token_ids: [1000 + index],
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: `Task ${index}: update module_${index}.ts and add focused tests.` },
        ],
        tools,
      });
      counts[assignSplit(trace)] += 1;
    }
    expect(counts.train).toBeGreaterThan(0);
    expect(counts.val).toBeGreaterThan(0);
    expect(counts.test).toBeGreaterThan(0);
    expect(counts.train / total).toBeGreaterThan(0.7);
    expect(counts.train / total).toBeLessThan(0.9);
    expect(counts.val / total).toBeGreaterThan(0.04);
    expect(counts.val / total).toBeLessThan(0.16);
    expect(counts.test / total).toBeGreaterThan(0.04);
    expect(counts.test / total).toBeLessThan(0.16);
  });

  test("falls back to content_blocks when message content is absent or empty", () => {
    const systemPrompt = "You are a coding harness. ".repeat(120);
    const task = "Update tools/dfly-bucket/server/store.ts split grouping";
    const parseTrace = (payload: Record<string, unknown>) => {
      const parsed = parseIngestTrace(payload);
      if (!parsed.ok) throw new Error(parsed.error);
      return parsed.trace;
    };
    const base = {
      model: "deepseek-v4.1-flash-1214",
      user_id: 21,
      prompt_tokens: 400,
      completion_tokens: 40,
      prompt_token_ids: Array.from({ length: 300 }, (_, i) => i + 1),
    };
    const plain = parseTrace({
      ...base,
      request_id: "content-plain",
      completion_token_ids: [1],
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: task },
      ],
    });
    const blocksOnly = parseTrace({
      ...base,
      request_id: "content-blocks-only",
      completion_token_ids: [2],
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content_blocks: [{ type: "text", text: task }] },
      ],
    });
    const emptyWithBlocks = parseTrace({
      ...base,
      request_id: "content-empty-blocks",
      completion_token_ids: [3],
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: "", content_blocks: [{ type: "text", text: task }] },
      ],
    });
    expect(assignSplit(blocksOnly)).toBe(assignSplit(plain));
    expect(assignSplit(emptyWithBlocks)).toBe(assignSplit(plain));
  });

  test("rejects malformed payloads cleanly", () => {
    expect(parseIngestTrace(null).ok).toBe(false);
    expect(parseIngestTrace({ model: "m" }).ok).toBe(false);
    expect(parseIngestTrace({ request_id: "x", model: "m", prompt_tokens: -1, completion_tokens: 1 }).ok).toBe(
      false,
    );
  });
});
