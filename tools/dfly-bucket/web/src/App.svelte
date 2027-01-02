<script lang="ts">
  import { onMount } from "svelte";
  import {
    Activity,
    AlertTriangle,
    Brain,
    CheckCircle2,
    ChevronDown,
    ChevronRight,
    Circle,
    Clock,
    Code2,
    Database,
    Download,
    Gauge,
    HardDrive,
    Layers,
    MessageSquare,
    Radio,
    RefreshCw,
    ShieldCheck,
    Wrench,
  } from "lucide-svelte";
  import type { BucketStats, TraceCategory } from "../../shared/types";
  import {
    fmtBytes,
    fmtClock,
    fmtCompact,
    fmtEta,
    fmtInt,
    fmtPct,
    fmtRelative,
  } from "./format";
  import HourlyBars from "./HourlyBars.svelte";

  type LoadState =
    | { readonly status: "loading" }
    | { readonly status: "error"; readonly message: string }
    | { readonly status: "ready"; readonly data: BucketStats };

  type CategoryFilter = "all" | TraceCategory;

  let loadState = $state<LoadState>({ status: "loading" });
  let streamState = $state<"connecting" | "live" | "reconnecting">("connecting");
  let filter = $state<CategoryFilter>("all");
  let expandedId = $state<number | null>(null);
  let refreshing = $state(false);
  let nowMs = $state(Date.now());

  const STRETCH_CAP = 50_000_000;

  async function fetchStats(signal?: AbortSignal): Promise<void> {
    refreshing = true;
    try {
      const res = await fetch("/api/stats?limit=60", {
        cache: "no-store",
        ...(signal ? { signal } : {}),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data: unknown = await res.json();
      if (typeof data !== "object" || data === null || !("totals" in data)) {
        throw new Error("Invalid stats response");
      }
      loadState = { status: "ready", data: data as BucketStats };
      nowMs = Date.now();
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      const msg = err instanceof Error ? err.message : "Failed to load stats";
      if (loadState.status !== "ready") {
        loadState = { status: "error", message: msg };
      }
    } finally {
      refreshing = false;
    }
  }

  onMount(() => {
    const controller = new AbortController();
    void fetchStats(controller.signal);

    const es = new EventSource("/api/stream");
    es.addEventListener("open", () => {
      streamState = "live";
    });
    es.addEventListener("stats", (ev: MessageEvent<string>) => {
      try {
        const parsed: unknown = JSON.parse(ev.data);
        if (typeof parsed === "object" && parsed !== null && "totals" in parsed) {
          loadState = { status: "ready", data: parsed as BucketStats };
          streamState = "live";
          nowMs = Date.now();
        }
      } catch {
        // Ignore malformed frame; next heartbeat/refresh recovers.
      }
    });
    es.addEventListener("error", () => {
      streamState = "reconnecting";
    });

    const tick = setInterval(() => {
      nowMs = Date.now();
    }, 5_000);

    return () => {
      controller.abort();
      es.close();
      clearInterval(tick);
    };
  });

  function toggleRow(id: number): void {
    expandedId = expandedId === id ? null : id;
  }

  function categoryBadgeLabel(cat: TraceCategory): string {
    switch (cat) {
      case "coding":
        return "Coding";
      case "thinking":
        return "Thinking";
      case "tool_call":
        return "Tool call";
      case "chat":
        return "Chat";
    }
  }

  const stats = $derived(loadState.status === "ready" ? loadState.data : null);

  const categoryRows = $derived.by(() => {
    if (!stats) return [];
    return stats.categories.map((cat) => ({
      cat,
      quotaPct: Math.min(100, (cat.supervised_tokens / Math.max(1, cat.target_tokens)) * 100),
      underQuota: stats.totals.trajectories > 0 && cat.delta_share < -0.06,
    }));
  });

  const filteredTraces = $derived.by(() => {
    if (!stats) return [];
    const list = stats.recent_traces;
    if (filter === "all") return list;
    return list.filter((t) => t.category === filter);
  });

  const fullPct = $derived.by(() => {
    if (!stats) return 0;
    return Math.min(100, (stats.totals.supervised_tokens / stats.primary_target_tokens) * 100);
  });

  const railFillPct = $derived.by(() => {
    if (!stats) return 0;
    return Math.min(100, (stats.totals.supervised_tokens / STRETCH_CAP) * 100);
  });
</script>

<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <Database size={16} strokeWidth={1.75} />
      </div>
      <div class="brand-copy">
        <h1>DFly2 corpus bucket</h1>
        <p class="subtitle">DeepSeek V4.1-Flash-1214 live distillation store on 9070 XT</p>
      </div>
    </div>

    <div class="topbar-actions">
      <span
        class={["stream-pill", streamState === "live" ? "stream-live" : "stream-warn"]}
        role="status"
      >
        <Radio size={14} strokeWidth={1.75} aria-hidden="true" />
        <span>{streamState === "live" ? "Live stream" : "Reconnecting"}</span>
      </span>

      <button
        type="button"
        class="btn btn-secondary"
        onclick={() => void fetchStats()}
        disabled={refreshing}
        aria-busy={refreshing}
      >
        <RefreshCw size={16} strokeWidth={1.75} class={refreshing ? "spin" : ""} aria-hidden="true" />
        <span>Refresh</span>
      </button>

      <a class="btn btn-primary" href="/api/export" download="dfly2-bucket-manifest.json">
        <Download size={16} strokeWidth={1.75} aria-hidden="true" />
        <span>Export manifest</span>
      </a>
    </div>
  </header>

  <main class="main">
    {#if loadState.status === "loading"}
      <section class="panel state-panel" aria-busy="true">
        <p class="state-title">Loading DFly2 corpus telemetry</p>
        <p class="state-copy">Reading local SQLite index and JSONL shards...</p>
      </section>
    {:else if loadState.status === "error"}
      <section class="panel state-panel state-error" role="alert">
        <div class="state-row">
          <AlertTriangle size={20} strokeWidth={1.75} aria-hidden="true" />
          <div>
            <p class="state-title">Unable to reach bucket server</p>
            <p class="state-copy">{loadState.message}. Check that halomesh-dfly-bucket is running on port 8787.</p>
          </div>
        </div>
        <button type="button" class="btn btn-secondary" onclick={() => void fetchStats()}>
          Retry
        </button>
      </section>
    {:else if stats}
      <!-- 1. Primary Hero: Corpus Readiness Rail -->
      <section class="panel hero-panel" aria-labelledby="hero-heading">
        <div class="hero-top">
          <div class="hero-metric">
            <span id="hero-heading" class="eyebrow">Supervised output tokens (thinking + tool calls + content)</span>
            <div class="hero-number-row">
              <span class="hero-number tabular">{fmtInt(stats.totals.supervised_tokens)}</span>
              <span class="hero-denom tabular">/ {fmtInt(stats.primary_target_tokens)} target</span>
              <span class="hero-pct tabular">{fullPct.toFixed(2)}%</span>
            </div>
          </div>

          <div class="hero-status">
            <span class={["readiness-tag", stats.ready_to_train && "tag-ready"]}>
              {#if stats.ready_to_train}
                <ShieldCheck size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>Ready for full DFly2 training</span>
              {:else}
                <Activity size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>Collecting real traces</span>
              {/if}
            </span>
            <span class="meta-line tabular">
              Last trace: {fmtRelative(stats.totals.last_ingest_ms, nowMs)} · Total ctx+out: {fmtCompact(stats.totals.total_tokens)}
            </span>
          </div>
        </div>

        <div class="rail-block">
          <div
            class="rail-track"
            role="progressbar"
            aria-label="Progress toward 50M stretch token scale"
            aria-valuenow={stats.totals.supervised_tokens}
            aria-valuemin={0}
            aria-valuemax={STRETCH_CAP}
          >
            <div class="rail-fill" style="width: {railFillPct}%;"></div>
            <div class="rail-marker" style="left: 10%;" title="5M LoRA adapt"></div>
            <div class="rail-marker rail-marker-primary" style="left: 40%;" title="20M full DFly2 target"></div>
            <div class="rail-marker" style="left: 100%;" title="50M max speed stretch"></div>
          </div>

          <div class="milestone-grid">
            {#each stats.milestones as ms (ms.id)}
              <div class={["milestone-cell", ms.reached && "milestone-reached"]}>
                <div class="milestone-head">
                  <span class="milestone-label">
                    {#if ms.reached}
                      <CheckCircle2 size={14} strokeWidth={1.75} aria-hidden="true" />
                    {:else}
                      <Circle size={14} strokeWidth={1.75} aria-hidden="true" />
                    {/if}
                    {ms.label}
                  </span>
                  <span class="milestone-pct tabular">{ms.pct.toFixed(1)}%</span>
                </div>
                <p class="milestone-desc">{ms.description}</p>
                <div class="milestone-foot tabular">
                  {#if ms.reached}
                    Target met
                  {:else}
                    {fmtCompact(Math.max(0, ms.target_tokens - stats.totals.supervised_tokens))} tok left · {fmtInt(ms.target_trajectories)} traj goal
                  {/if}
                </div>
              </div>
            {/each}
          </div>
        </div>
      </section>

      <!-- 2. Compact 4-column KPI Strip -->
      <section class="kpi-strip" aria-label="Key corpus metrics">
        <article class="kpi-cell">
          <div class="kpi-label">
            <Layers size={14} strokeWidth={1.75} aria-hidden="true" />
            <span>Unique trajectories</span>
          </div>
          <div class="kpi-value tabular">{fmtInt(stats.totals.trajectories)}</div>
          <div class="kpi-sub tabular">
            Goal {fmtInt(stats.primary_target_trajectories)} · {fmtInt(stats.totals.duplicates_skipped)} dupes dropped
          </div>
        </article>

        <article class="kpi-cell">
          <div class="kpi-label">
            <Brain size={14} strokeWidth={1.75} aria-hidden="true" />
            <span>Thinking &amp; tool tokens</span>
          </div>
          <div class="kpi-value tabular">{fmtCompact(stats.totals.thinking_tokens)}</div>
          <div class="kpi-sub tabular">
            {fmtInt(stats.totals.tool_calls_total)} tool calls · {fmtCompact(stats.totals.tool_trace_tokens)} tool-trace tok
          </div>
        </article>

        <article class="kpi-cell">
          <div class="kpi-label">
            <Gauge size={14} strokeWidth={1.75} aria-hidden="true" />
            <span>Long-context &amp; exact IDs</span>
          </div>
          <div class="kpi-value tabular">{fmtPct(stats.totals.long_context_share)}</div>
          <div class="kpi-sub tabular">
            8K+ target 25% · {fmtPct(stats.totals.exact_id_share)} exact token IDs
          </div>
        </article>

        <article class="kpi-cell">
          <div class="kpi-label">
            <Clock size={14} strokeWidth={1.75} aria-hidden="true" />
            <span>Ingest velocity (24h)</span>
          </div>
          <div class="kpi-value tabular">{fmtCompact(stats.rates.tokens_per_hour_24h)}/h</div>
          <div class="kpi-sub tabular">
            ETA to 20M {fmtEta(stats.rates.eta_hours_to_full_20m)}
          </div>
        </article>
      </section>

      <!-- 3. Corpus Mix + Velocity & Readiness -->
      <section class="two-col">
        <div class="panel">
          <div class="section-head">
            <div>
              <h2>Corpus mix vs A1 §3.1 target</h2>
              <p class="section-sub">Balanced real-world mix keeps DFly2 acceptance high across coding, thinking, and DSML tools.</p>
            </div>
          </div>

          <div class="mix-list">
            {#each categoryRows as item (item.cat.category)}
              <div class="mix-row">
                <div class="mix-top">
                  <span class="mix-name">
                    {#if item.cat.category === "coding"}
                      <Code2 size={14} strokeWidth={1.75} aria-hidden="true" />
                    {:else if item.cat.category === "thinking"}
                      <Brain size={14} strokeWidth={1.75} aria-hidden="true" />
                    {:else if item.cat.category === "tool_call"}
                      <Wrench size={14} strokeWidth={1.75} aria-hidden="true" />
                    {:else}
                      <MessageSquare size={14} strokeWidth={1.75} aria-hidden="true" />
                    {/if}
                    <span>{item.cat.label}</span>
                  </span>
                  <span class="mix-nums tabular">
                    <strong>{fmtCompact(item.cat.supervised_tokens)}</strong>
                    <span class="muted">/ {fmtCompact(item.cat.target_tokens)}</span>
                    <span class={["share-tag", item.underQuota && "share-warn"]}>
                      {fmtPct(item.cat.actual_share)} (aim {fmtPct(item.cat.target_share)})
                    </span>
                  </span>
                </div>
                <div class="bar-track">
                  <div
                    class={["bar-val", item.underQuota && "bar-warn"]}
                    style="width: {item.quotaPct}%;"
                  ></div>
                </div>
                <div class="mix-foot tabular">
                  <span>{fmtInt(item.cat.trajectories)} traces</span>
                  <span>{fmtCompact(item.cat.prompt_tokens)} prompt tok</span>
                </div>
              </div>
            {/each}
          </div>

          <div class="split-bar">
            <div class="split-head">
              <span class="split-title">Sealed 80/10/10 session-hash split (zero leakage)</span>
              <span class="split-disk tabular">
                <HardDrive size={14} strokeWidth={1.75} aria-hidden="true" />
                {stats.storage.shard_files} shards · {fmtBytes(stats.storage.jsonl_bytes + stats.storage.sqlite_bytes)} used · {fmtBytes(stats.storage.disk_free_bytes)} free
              </span>
            </div>
            <div class="split-cells tabular">
              <div><span class="muted">train</span> {fmtInt(stats.splits.train.trajectories)} ({fmtCompact(stats.splits.train.supervised_tokens)} tok)</div>
              <div><span class="muted">val</span> {fmtInt(stats.splits.val.trajectories)} ({fmtCompact(stats.splits.val.supervised_tokens)} tok)</div>
              <div><span class="muted">test (sealed)</span> {fmtInt(stats.splits.test.trajectories)} ({fmtCompact(stats.splits.test.supervised_tokens)} tok)</div>
            </div>
          </div>
        </div>

        <div class="panel right-col">
          <HourlyBars series={stats.hourly_series} />

          <div class="divider"></div>

          <div class="readiness-block">
            <h2>Training readiness gates</h2>
            <ul class="check-list">
              {#each stats.readiness as item (item.id)}
                <li class={["check-item", item.passed && "check-pass"]}>
                  <span class="check-icon" aria-hidden="true">
                    {#if item.passed}
                      <CheckCircle2 size={16} strokeWidth={1.75} />
                    {:else}
                      <Circle size={16} strokeWidth={1.75} />
                    {/if}
                  </span>
                  <div class="check-copy">
                    <span class="check-label">{item.label}</span>
                    <span class="check-detail tabular">{item.detail}</span>
                  </div>
                </li>
              {/each}
            </ul>
          </div>
        </div>
      </section>

      <!-- 4. Live Trace Stream Table -->
      <section class="panel">
        <div class="table-header">
          <div>
            <h2>Recent captured traces</h2>
            <p class="section-sub tabular">Stored in {stats.bucket_dir}/traces/YYYY-MM-DD.jsonl</p>
          </div>

          <div class="filter-group" role="tablist" aria-label="Filter traces by category">
            {#each (["all", "coding", "thinking", "tool_call", "chat"] as const) as item}
              <button
                type="button"
                role="tab"
                aria-selected={filter === item}
                class={["tab-btn", filter === item && "tab-active"]}
                onclick={() => (filter = item)}
              >
                {item === "all" ? "All" : categoryBadgeLabel(item)}
              </button>
            {/each}
          </div>
        </div>

        {#if stats.totals.timing_window?.rows}
          <p class="section-sub tabular">
            Last {fmtInt(stats.totals.timing_window.rows)} unique traces · first occurrences only
            · request median {stats.totals.median_decode_tok_s} tok/s
            · decode median {stats.totals.median_producer_decode_tok_s == null ? "—" : `${stats.totals.median_producer_decode_tok_s.toFixed(2)} tok/s`}
            ({fmtInt(stats.totals.producer_decode_samples)} measured)
          </p>
        {/if}
        {#if filteredTraces.length === 0}
          <div class="empty-box">
            <p class="empty-title">No traces in this view yet</p>
            <p class="empty-copy">
              Every completed chat, thinking chain, and tool-call turn on <code class="inline-code">compute-node-1</code> forwards automatically to <code class="inline-code">POST /api/ingest</code> on this trace server. Run any DSH or coding session to see tokens land live.
            </p>
          </div>
        {:else}
          <div class="table-scroll">
            <table class="trace-table">
              <thead>
                <tr>
                  <th class="col-exp"><span class="sr-only">Expand</span></th>
                  <th>Time</th>
                  <th>Category</th>
                  <th>Split</th>
                  <th class="num">Prompt (cached)</th>
                  <th class="num">Output (think)</th>
                  <th class="num">Tools</th>
                  <th class="num">TTFT</th>
                  <th class="num">Request</th>
                  <th class="num">Decode</th>
                  <th>IDs</th>
                </tr>
              </thead>
              <tbody>
                {#each filteredTraces as row (row.id)}
                  <tr class={["data-row", expandedId === row.id && "row-open"]}>
                    <td class="col-exp">
                      <button
                        type="button"
                        class="exp-btn"
                        aria-expanded={expandedId === row.id}
                        aria-label={expandedId === row.id ? `Collapse trace ${row.request_id}` : `Inspect trace ${row.request_id}`}
                        onclick={() => toggleRow(row.id)}
                      >
                        {#if expandedId === row.id}
                          <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
                        {:else}
                          <ChevronRight size={14} strokeWidth={1.75} aria-hidden="true" />
                        {/if}
                      </button>
                    </td>
                    <td class="tabular muted">{fmtClock(row.ts_ms)}</td>
                    <td>
                      <span class="cat-badge cat-{row.category}">{categoryBadgeLabel(row.category)}</span>
                      {#if row.is_long_context}
                        <span class="mini-badge">8K+</span>
                      {/if}
                    </td>
                    <td class="tabular muted">{row.split}</td>
                    <td class="num tabular">
                      {fmtInt(row.prompt_tokens)}
                      <span class="muted">({fmtInt(row.cached_tokens)})</span>
                    </td>
                    <td class="num tabular">
                      <strong>{fmtInt(row.completion_tokens)}</strong>
                      {#if row.reasoning_tokens > 0}
                        <span class="muted">({fmtInt(row.reasoning_tokens)})</span>
                      {/if}
                    </td>
                    <td class="num tabular">{row.tool_call_count}</td>
                    <td class="num tabular">{fmtInt(row.ttft_ms)} ms</td>
                    <td class="num tabular">{row.decode_tok_s.toFixed(1)}/s</td>
                    <td class="num tabular">{row.producer_decode_tok_s == null ? "—" : `${row.producer_decode_tok_s.toFixed(1)}/s`}</td>
                    <td class="tabular">
                      <span class={row.has_exact_ids ? "ok-text" : "muted"}>
                        {row.has_exact_ids ? "exact" : "text"}
                      </span>
                    </td>
                  </tr>
                  {#if expandedId === row.id}
                    <tr class="detail-row">
                      <td colspan="11">
                        <div class="detail-grid">
                          <div class="detail-pane">
                            <div class="detail-label">Prompt preview · req {row.request_id} · finish {row.finish_reason}</div>
                            <pre class="detail-pre">{row.prompt_preview || "(empty)"}</pre>
                          </div>
                          {#if row.reasoning_preview}
                            <div class="detail-pane">
                              <div class="detail-label">Thinking preview ({fmtInt(row.reasoning_tokens)} tok)</div>
                              <pre class="detail-pre">{row.reasoning_preview}</pre>
                            </div>
                          {/if}
                          <div class="detail-pane">
                            <div class="detail-label">
                              Output preview {#if row.tool_names.length > 0}· tools: {row.tool_names.join(", ")}{/if}
                            </div>
                            <pre class="detail-pre">{row.content_preview || (row.tool_names.length > 0 ? "(tool call only)" : "(empty)")}</pre>
                          </div>
                        </div>
                      </td>
                    </tr>
                  {/if}
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </section>
    {/if}
  </main>
</div>

<style>
  .shell {
    max-width: 1320px;
    margin: 0 auto;
    padding: var(--space-6) var(--space-4) var(--space-12);
    display: flex;
    flex-direction: column;
    gap: var(--space-6);
  }

  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-4);
    padding-bottom: var(--space-4);
    border-bottom: var(--border-w) solid var(--color-border);
  }

  .brand {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    min-width: 0;
  }

  .brand-mark {
    width: var(--control-md-h);
    height: var(--control-md-h);
    border-radius: var(--radius-control-md);
    border: var(--border-w) solid var(--color-border);
    background: var(--color-surface);
    color: var(--color-accent);
    display: grid;
    place-items: center;
    flex-shrink: 0;
  }

  .brand-copy {
    min-width: 0;
  }

  h1 {
    font-size: var(--text-xl);
    line-height: var(--leading-xl);
    font-weight: 600;
    letter-spacing: var(--tracking-xl);
  }

  h2 {
    font-size: var(--text-lg);
    line-height: var(--leading-lg);
    font-weight: 600;
  }

  .subtitle,
  .section-sub {
    font-size: var(--text-sm);
    line-height: var(--leading-sm);
    color: var(--color-text-muted);
    margin-top: var(--space-0_5);
  }

  .topbar-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }

  .stream-pill {
    height: var(--control-sm-h);
    padding: 0 var(--space-3);
    border-radius: var(--radius-control-sm);
    border: var(--border-w) solid var(--color-border);
    background: var(--color-surface);
    font-size: var(--text-sm);
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: var(--space-1_5);
  }

  .stream-live {
    color: var(--color-accent);
    border-color: var(--accent-900);
    background: var(--color-accent-soft);
  }

  .stream-warn {
    color: var(--color-warning);
    background: var(--color-warning-soft);
  }

  .btn {
    height: var(--control-sm-h);
    padding: 0 var(--control-sm-px);
    border-radius: var(--radius-control-sm);
    border: var(--border-w) solid transparent;
    font-size: var(--text-sm);
    font-weight: 500;
    text-decoration: none;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: var(--control-sm-gap);
    transition: background-color var(--dur-1) var(--ease-out), border-color var(--dur-1) var(--ease-out);
  }

  .btn-primary {
    background: var(--color-accent);
    color: var(--color-on-accent);
  }

  .btn-primary:hover {
    background: var(--color-accent-hover);
  }

  .btn-secondary {
    background: var(--color-surface);
    border-color: var(--color-border);
    color: var(--color-text);
  }

  .btn-secondary:hover {
    background: var(--color-surface-raised);
    border-color: var(--color-border-strong);
  }

  .btn:disabled {
    opacity: 0.6;
    cursor: not-allowed;
  }

  .main {
    display: flex;
    flex-direction: column;
    gap: var(--space-6);
  }

  .panel {
    background: var(--color-surface);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-surface);
    padding: var(--space-5);
    display: flex;
    flex-direction: column;
    gap: var(--space-4);
    min-width: 0;
  }

  .state-panel {
    padding: var(--space-8);
    align-items: flex-start;
  }

  .state-error {
    border-color: var(--color-danger);
    background: var(--color-danger-soft);
  }

  .state-row {
    display: flex;
    align-items: flex-start;
    gap: var(--space-3);
  }

  .state-title {
    font-weight: 600;
    font-size: var(--text-base);
  }

  .state-copy {
    color: var(--color-text-muted);
    font-size: var(--text-sm);
    margin-top: var(--space-1);
  }

  .hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: var(--space-4);
  }

  .eyebrow {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
    display: block;
    margin-bottom: var(--space-1);
  }

  .hero-number-row {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--space-3);
  }

  .hero-number {
    font-size: var(--text-4xl);
    line-height: var(--leading-4xl);
    letter-spacing: var(--tracking-4xl);
    font-weight: 600;
    color: var(--color-text);
  }

  .hero-denom {
    font-size: var(--text-lg);
    color: var(--color-text-muted);
  }

  .hero-pct {
    font-size: var(--text-lg);
    font-weight: 600;
    color: var(--color-accent);
  }

  .hero-status {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: var(--space-1);
  }

  .readiness-tag {
    height: var(--control-sm-h);
    padding: 0 var(--space-3);
    border-radius: var(--radius-control-sm);
    border: var(--border-w) solid var(--color-border);
    background: var(--color-sunken);
    color: var(--color-text-secondary);
    font-size: var(--text-sm);
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: var(--space-1_5);
  }

  .tag-ready {
    color: var(--color-accent);
    background: var(--color-accent-soft);
    border-color: var(--accent-900);
  }

  .meta-line {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
  }

  .rail-block {
    display: flex;
    flex-direction: column;
    gap: var(--space-4);
  }

  .rail-track {
    position: relative;
    height: 12px;
    border-radius: var(--radius-control-sm);
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    overflow: hidden;
  }

  .rail-fill {
    height: 100%;
    background: var(--color-accent);
    transition: width var(--dur-2) var(--ease-out);
  }

  .rail-marker {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 1px;
    background: var(--color-border-strong);
  }

  .rail-marker-primary {
    width: 2px;
    background: var(--color-text);
  }

  .milestone-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
    gap: var(--space-3);
  }

  .milestone-cell {
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-inner);
    padding: var(--space-3);
    display: flex;
    flex-direction: column;
    gap: var(--space-1_5);
  }

  .milestone-reached {
    border-color: var(--accent-900);
    background: var(--color-accent-soft);
  }

  .milestone-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
  }

  .milestone-label {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1_5);
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--color-text);
  }

  .milestone-reached .milestone-label {
    color: var(--color-accent);
  }

  .milestone-pct {
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--color-text-secondary);
  }

  .milestone-desc {
    font-size: var(--text-sm);
    line-height: var(--leading-sm);
    color: var(--color-text-muted);
  }

  .milestone-foot {
    font-size: var(--text-sm);
    color: var(--color-text-secondary);
    margin-top: auto;
  }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
    gap: var(--space-4);
  }

  .kpi-cell {
    background: var(--color-surface);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-surface);
    padding: var(--space-4);
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    min-width: 0;
  }

  .kpi-label {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1_5);
    font-size: var(--text-sm);
    color: var(--color-text-muted);
  }

  .kpi-value {
    font-size: var(--text-2xl);
    line-height: var(--leading-2xl);
    font-weight: 600;
    color: var(--color-text);
  }

  .kpi-sub {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
  }

  .two-col {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: var(--space-6);
  }

  .mix-list {
    display: flex;
    flex-direction: column;
    gap: var(--space-4);
  }

  .mix-row {
    display: flex;
    flex-direction: column;
    gap: var(--space-1_5);
  }

  .mix-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
    font-size: var(--text-sm);
  }

  .mix-name {
    display: inline-flex;
    align-items: center;
    gap: var(--space-2);
    font-weight: 500;
    color: var(--color-text);
  }

  .mix-nums {
    display: inline-flex;
    align-items: baseline;
    gap: var(--space-2);
  }

  .share-tag {
    font-size: var(--text-sm);
    color: var(--color-text-secondary);
  }

  .share-warn {
    color: var(--color-warning);
  }

  .bar-track {
    height: 8px;
    border-radius: var(--radius-badge);
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    overflow: hidden;
  }

  .bar-val {
    height: 100%;
    background: var(--color-accent);
  }

  .bar-warn {
    background: var(--color-warning);
  }

  .mix-foot {
    display: flex;
    justify-content: space-between;
    font-size: var(--text-sm);
    color: var(--color-text-muted);
  }

  .split-bar {
    margin-top: var(--space-2);
    padding-top: var(--space-4);
    border-top: var(--border-w) solid var(--color-border);
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }

  .split-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
    font-size: var(--text-sm);
  }

  .split-title {
    font-weight: 500;
    color: var(--color-text-secondary);
  }

  .split-disk {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1_5);
    color: var(--color-text-muted);
  }

  .split-cells {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--space-2);
    font-size: var(--text-sm);
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-inner);
    padding: var(--space-3);
  }

  .divider {
    height: var(--border-w);
    background: var(--color-border);
  }

  .readiness-block {
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
  }

  .check-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }

  .check-item {
    display: flex;
    align-items: flex-start;
    gap: var(--space-2);
    padding: var(--space-2) var(--space-3);
    border-radius: var(--radius-inner);
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
  }

  .check-pass {
    border-color: var(--accent-900);
    background: var(--color-accent-soft);
  }

  .check-icon {
    color: var(--color-text-muted);
    margin-top: 2px;
    flex-shrink: 0;
  }

  .check-pass .check-icon {
    color: var(--color-accent);
  }

  .check-copy {
    display: flex;
    flex-direction: column;
    gap: var(--space-0_5);
    min-width: 0;
  }

  .check-label {
    font-size: var(--text-sm);
    font-weight: 500;
    color: var(--color-text);
  }

  .check-detail {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
  }

  .table-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-3);
  }

  .filter-group {
    display: inline-flex;
    flex-wrap: wrap;
    gap: var(--space-1);
    padding: var(--space-1);
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-inner);
  }

  .tab-btn {
    height: var(--control-sm-h);
    padding: 0 var(--space-3);
    border-radius: var(--radius-control-sm);
    border: var(--border-w) solid transparent;
    background: transparent;
    color: var(--color-text-muted);
    font-size: var(--text-sm);
    font-weight: 500;
    cursor: pointer;
    transition: background-color var(--dur-1) var(--ease-out), color var(--dur-1) var(--ease-out);
  }

  .tab-btn:hover {
    color: var(--color-text);
  }

  .tab-active {
    background: var(--color-surface-raised);
    border-color: var(--color-border);
    color: var(--color-text);
  }

  .empty-box {
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-inner);
    padding: var(--space-6);
  }

  .empty-title {
    font-weight: 600;
    font-size: var(--text-base);
  }

  .empty-copy {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
    margin-top: var(--space-2);
    max-width: 65ch;
  }

  .inline-code {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    background: var(--color-surface);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-badge);
    padding: 0 var(--space-1);
  }

  .table-scroll {
    overflow-x: auto;
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-inner);
  }

  .trace-table {
    width: 100%;
    border-collapse: collapse;
    font-size: var(--text-sm);
  }

  .trace-table thead th {
    text-align: left;
    font-weight: 500;
    color: var(--color-text-muted);
    background: var(--color-sunken);
    padding: var(--space-2) var(--space-3);
    border-bottom: var(--border-w) solid var(--color-border);
    white-space: nowrap;
  }

  .trace-table tbody td {
    padding: var(--space-2) var(--space-3);
    border-bottom: var(--border-w) solid var(--color-border);
    white-space: nowrap;
  }

  .trace-table tbody tr:last-child td {
    border-bottom: none;
  }

  .data-row:hover {
    background: var(--color-surface-raised);
  }

  .row-open {
    background: var(--color-surface-raised);
  }

  .num {
    text-align: right;
  }

  .col-exp {
    width: 36px;
    padding-right: 0;
  }

  .exp-btn {
    width: 28px;
    height: 28px;
    border-radius: var(--radius-control-sm);
    border: var(--border-w) solid transparent;
    background: transparent;
    color: var(--color-text-muted);
    display: grid;
    place-items: center;
    cursor: pointer;
  }

  .exp-btn:hover {
    border-color: var(--color-border);
    color: var(--color-text);
  }

  .cat-badge {
    display: inline-block;
    padding: 2px 6px;
    border-radius: var(--radius-badge);
    font-size: var(--text-sm);
    font-weight: 500;
    border: var(--border-w) solid var(--color-border);
  }

  .cat-coding {
    color: var(--color-accent);
    background: var(--color-accent-soft);
    border-color: var(--accent-900);
  }

  .cat-thinking {
    color: var(--color-info);
    background: var(--color-info-soft);
  }

  .cat-tool_call {
    color: var(--color-warning);
    background: var(--color-warning-soft);
  }

  .cat-chat {
    color: var(--color-text-secondary);
    background: var(--color-sunken);
  }

  .mini-badge {
    display: inline-block;
    margin-left: var(--space-1);
    padding: 2px 4px;
    border-radius: var(--radius-badge);
    background: var(--color-sunken);
    border: var(--border-w) solid var(--color-border);
    color: var(--color-text-muted);
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }

  .detail-row td {
    background: var(--color-sunken);
    padding: var(--space-4);
    white-space: normal;
  }

  .detail-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(280px, 100%), 1fr));
    gap: var(--space-3);
  }

  .detail-pane {
    background: var(--color-surface);
    border: var(--border-w) solid var(--color-border);
    border-radius: var(--radius-inner);
    padding: var(--space-3);
    min-width: 0;
  }

  .detail-label {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
    margin-bottom: var(--space-2);
    font-family: var(--font-mono);
  }

  .detail-pre {
    margin: 0;
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    line-height: var(--leading-base);
    color: var(--color-text-secondary);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    max-height: 180px;
    overflow-y: auto;
  }

  .muted {
    color: var(--color-text-muted);
  }

  .ok-text {
    color: var(--color-accent);
  }

  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    border: 0;
  }

  :global(.spin) {
    animation: spin 800ms linear infinite;
  }

  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }

  @media (max-width: 960px) {
    .two-col {
      grid-template-columns: minmax(0, 1fr);
    }
    .hero-status {
      align-items: flex-start;
    }
    .split-cells {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
