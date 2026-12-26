<script lang="ts">
  import type { HourlyPoint } from "../../shared/types";
  import { fmtCompact, fmtHourTick, fmtInt } from "./format";

  interface Props {
    series: readonly HourlyPoint[];
  }

  let { series }: Props = $props();

  const width = 560;
  const height = 144;
  const padLeft = 44;
  const padRight = 8;
  const padTop = 12;
  const padBottom = 24;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxTokens = $derived(Math.max(1, ...series.map((p) => p.supervised_tokens)));
  const total24h = $derived(series.reduce((acc, p) => acc + p.supervised_tokens, 0));
  const totalTraj24h = $derived(series.reduce((acc, p) => acc + p.trajectories, 0));

  const gridLines = $derived(
    [0, 0.5, 1].map((frac) => ({
      frac,
      y: padTop + plotH * (1 - frac),
      label: frac === 0 ? "0" : fmtCompact(Math.round(maxTokens * frac)),
    })),
  );

  const bars = $derived.by(() => {
    const slotW = plotW / Math.max(series.length, 1);
    const barW = Math.max(4, Math.min(18, slotW - 4));
    return series.map((point, i) => {
      const x = padLeft + i * slotW + (slotW - barW) / 2;
      const barH =
        point.supervised_tokens > 0
          ? Math.max(2, (point.supervised_tokens / maxTokens) * plotH)
          : 0;
      return {
        point,
        x,
        barW,
        barH,
        y: padTop + plotH - barH,
        showTick: i === 0 || i === 6 || i === 12 || i === 18 || i === series.length - 1,
        tickX: x + barW / 2,
        tickLabel: fmtHourTick(point.hour_ms),
      };
    });
  });
</script>

<div class="chart-wrap">
  <div class="chart-head">
    <span class="chart-title">24h supervised token ingest</span>
    <span class="chart-meta tabular">
      {fmtCompact(total24h)} tok · {fmtInt(totalTraj24h)} traces
    </span>
  </div>

  <svg
    class="chart-svg"
    viewBox="0 0 {width} {height}"
    role="img"
    aria-label="Hourly supervised tokens ingested over the last 24 hours: {fmtInt(total24h)} tokens across {fmtInt(totalTraj24h)} traces."
  >
    <title>Hourly supervised tokens (24h)</title>

    {#each gridLines as g (g.frac)}
      <line
        x1={padLeft}
        y1={g.y}
        x2={width - padRight}
        y2={g.y}
        class="grid-line"
        vector-effect="non-scaling-stroke"
      />
      <text x={padLeft - 8} y={g.y + 4} text-anchor="end" class="axis-label">
        {g.label}
      </text>
    {/each}

    {#each bars as b (b.point.hour_ms)}
      {#if b.barH > 0}
        <rect x={b.x} y={b.y} width={b.barW} height={b.barH} rx="2" class="bar-fill">
          <title>{b.tickLabel}: {fmtInt(b.point.supervised_tokens)} tokens ({b.point.trajectories} traces)</title>
        </rect>
      {:else}
        <rect x={b.x} y={padTop + plotH - 1} width={b.barW} height={1} class="bar-empty" />
      {/if}

      {#if b.showTick}
        <text x={b.tickX} y={height - 6} text-anchor="middle" class="axis-label">
          {b.tickLabel}
        </text>
      {/if}
    {/each}
  </svg>
</div>

<style>
  .chart-wrap {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .chart-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--space-2);
  }
  .chart-title {
    font-size: var(--text-sm);
    font-weight: 500;
    color: var(--color-text-secondary);
  }
  .chart-meta {
    font-size: var(--text-sm);
    color: var(--color-text-muted);
  }
  .chart-svg {
    display: block;
    width: 100%;
    height: auto;
  }
  .grid-line {
    stroke: var(--color-border);
    stroke-width: 1;
  }
  .axis-label {
    fill: var(--color-text-muted);
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }
  .bar-fill {
    fill: var(--color-accent);
  }
  .bar-empty {
    fill: var(--color-border);
  }
</style>
