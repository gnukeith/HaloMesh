import { timingSafeEqual } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { extname, join, resolve } from "node:path";
import { parseIngestTrace, TraceBucketStore } from "./store";

const MAX_INGEST_BYTES = 16 * 1024 * 1024;
const PORT = Number.parseInt(process.env.DFLY_BUCKET_PORT ?? "8787", 10);
const HOST = process.env.DFLY_BUCKET_HOST ?? "0.0.0.0";
const BUCKET_DIR =
  process.env.DFLY_BUCKET_DIR ?? join(homedir(), ".local", "share", "halomesh-dfly-bucket");
const DIST_DIR = resolve(import.meta.dir, "..", "dist");

function loadIngestToken(): string {
  const fromEnv = (process.env.DFLY_BUCKET_TOKEN ?? "").trim();
  if (fromEnv.length > 0) return fromEnv;
  const tokenFile = join(BUCKET_DIR, "ingest.token");
  if (existsSync(tokenFile)) {
    return readFileSync(tokenFile, "utf8").trim();
  }
  return "";
}

function constantTimeBearerMatch(authHeader: string | null, expectedToken: string): boolean {
  if (!expectedToken) return true;
  if (!authHeader || !authHeader.startsWith("Bearer ")) return false;
  const supplied = authHeader.slice(7).trim();
  const a = Buffer.from(supplied, "utf8");
  const b = Buffer.from(expectedToken, "utf8");
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
}

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".json": "application/json; charset=utf-8",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
};

const store = new TraceBucketStore(BUCKET_DIR);
const ingestToken = loadIngestToken();
const sseClients = new Set<ReadableStreamDefaultController<Uint8Array>>();
const encoder = new TextEncoder();
const STATS_BROADCAST_COALESCE_MS = 250;
let statsBroadcastTimer: ReturnType<typeof setTimeout> | null = null;

function broadcastStats(): void {
  if (sseClients.size === 0) return;
  const payload = encoder.encode(`event: stats\ndata: ${JSON.stringify(store.getStats())}\n\n`);
  for (const client of sseClients) {
    try {
      client.enqueue(payload);
    } catch {
      sseClients.delete(client);
    }
  }
}

// Ingest can arrive far faster than dashboards need updates; coalesce bursts
// into at most one stats query/broadcast per window instead of running the
// SQLite aggregates and statfs per trace.
function scheduleStatsBroadcast(): void {
  if (sseClients.size === 0 || statsBroadcastTimer !== null) return;
  statsBroadcastTimer = setTimeout(() => {
    statsBroadcastTimer = null;
    broadcastStats();
  }, STATS_BROADCAST_COALESCE_MS);
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

function serveStatic(pathname: string): Response {
  const safePath = pathname === "/" ? "/index.html" : pathname;
  const resolved = resolve(DIST_DIR, `.${safePath}`);
  if (!resolved.startsWith(DIST_DIR)) {
    return new Response("Forbidden", { status: 403 });
  }
  if (existsSync(resolved)) {
    const ext = extname(resolved);
    return new Response(Bun.file(resolved), {
      headers: {
        "Content-Type": MIME[ext] ?? "application/octet-stream",
        "Cache-Control": ext === ".html" ? "no-cache" : "public, max-age=31536000, immutable",
      },
    });
  }
  const indexHtml = join(DIST_DIR, "index.html");
  if (existsSync(indexHtml)) {
    return new Response(Bun.file(indexHtml), {
      headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-cache" },
    });
  }
  return jsonResponse({ error: "frontend bundle not built; run bun run build" }, 503);
}

const server = Bun.serve({
  hostname: HOST,
  port: PORT,
  idleTimeout: 120,
  async fetch(req) {
    const url = new URL(req.url);

    if (req.method === "GET" && url.pathname === "/api/health") {
      return jsonResponse({ status: "ok", bucket_dir: BUCKET_DIR, auth_required: ingestToken.length > 0 });
    }

    if (req.method === "GET" && url.pathname === "/api/stats") {
      const limitParam = Number.parseInt(url.searchParams.get("limit") ?? "40", 10);
      const limit = Number.isFinite(limitParam) ? limitParam : 40;
      return jsonResponse(store.getStats(limit));
    }

    if (req.method === "GET" && url.pathname === "/api/export") {
      return new Response(JSON.stringify(store.buildExportManifest(), null, 2), {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Content-Disposition": 'attachment; filename="dfly2-bucket-manifest.json"',
          "Cache-Control": "no-store",
        },
      });
    }

    if (req.method === "GET" && url.pathname === "/api/stream") {
      let controllerRef: ReadableStreamDefaultController<Uint8Array> | null = null;
      let heartbeat: ReturnType<typeof setInterval> | null = null;
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controllerRef = controller;
          sseClients.add(controller);
          controller.enqueue(
            encoder.encode(`event: stats\ndata: ${JSON.stringify(store.getStats())}\n\n`),
          );
          heartbeat = setInterval(() => {
            try {
              controller.enqueue(encoder.encode(": keepalive\n\n"));
            } catch {
              if (heartbeat) clearInterval(heartbeat);
              sseClients.delete(controller);
            }
          }, 15_000);
        },
        cancel() {
          if (heartbeat) clearInterval(heartbeat);
          if (controllerRef) sseClients.delete(controllerRef);
        },
      });
      return new Response(stream, {
        headers: {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache",
          Connection: "keep-alive",
        },
      });
    }

    if (req.method === "POST" && url.pathname === "/api/ingest") {
      if (!constantTimeBearerMatch(req.headers.get("authorization"), ingestToken)) {
        return jsonResponse({ error: "unauthorized" }, 401);
      }
      const cl = Number.parseInt(req.headers.get("content-length") ?? "0", 10);
      if (Number.isFinite(cl) && cl > MAX_INGEST_BYTES) {
        return jsonResponse({ error: "payload exceeds 16 MiB limit" }, 413);
      }
      const buf = await req.arrayBuffer();
      if (buf.byteLength > MAX_INGEST_BYTES) {
        return jsonResponse({ error: "payload exceeds 16 MiB limit" }, 413);
      }
      let parsedJson: unknown;
      try {
        parsedJson = JSON.parse(new TextDecoder().decode(buf));
      } catch {
        return jsonResponse({ error: "invalid JSON body" }, 400);
      }
      const parsed = parseIngestTrace(parsedJson);
      if (!parsed.ok) {
        return jsonResponse({ error: parsed.error }, 400);
      }
      const result = store.ingest(parsed.trace);
      scheduleStatsBroadcast();
      return jsonResponse(result, result.duplicate ? 200 : 201);
    }

    if (req.method === "GET" || req.method === "HEAD") {
      return serveStatic(url.pathname);
    }

    return jsonResponse({ error: "not found" }, 404);
  },
});

function shutdown(): void {
  if (statsBroadcastTimer !== null) {
    clearTimeout(statsBroadcastTimer);
    statsBroadcastTimer = null;
  }
  server.stop();
  store.close();
  process.exit(0);
}
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

process.stdout.write(
  `halomesh-dfly-bucket listening on http://${server.hostname}:${server.port} (dir=${BUCKET_DIR}, auth=${ingestToken.length > 0 ? "bearer" : "open"})\n`,
);
