//! Lock-free scalar metrics with small per-user and per-model breakdown maps.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use serde::Serialize;

const MAX_TRACKED_MODELS: usize = 64;
const MAX_MODEL_LABEL_LEN: usize = 128;

fn sanitize_model_key(model: &str) -> String {
    model
        .chars()
        .take(MAX_MODEL_LABEL_LEN)
        .map(|ch| match ch {
            '\n' | '\r' | '\0' => '_',
            other => other,
        })
        .collect()
}

fn format_milli(value_x1000: u64) -> String {
    format!("{}.{:03}", value_x1000 / 1000, value_x1000 % 1000)
}

/// Compute post-TTFT decode throughput in milli-tokens/sec from exact nanosecond
/// producer timestamps. Returns `None` for single-token or zero-duration completions.
pub fn compute_decode_tps_x1000(
    output_tokens: u64,
    first_emit: std::time::Instant,
    last_emit: std::time::Instant,
) -> Option<u64> {
    if output_tokens <= 1 {
        return None;
    }
    let decode_ns = last_emit.saturating_duration_since(first_emit).as_nanos();
    if decode_ns == 0 {
        return None;
    }
    let num = u128::from(output_tokens - 1).saturating_mul(1_000_000_000_000u128);
    Some((num / decode_ns).min(u128::from(u64::MAX)) as u64)
}

fn escape_prometheus_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

#[derive(Debug, Default, Serialize, Clone)]
pub struct RangeMetric {
    pub min: u64,
    pub avg: u64,
    pub max: u64,
    pub samples: u64,
}

#[derive(Debug, Default, Serialize, Clone)]
pub struct UserUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub requests: u64,
}

#[derive(Debug, Default, Serialize, Clone)]
pub struct ModelUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub requests: u64,
}

#[derive(Debug, Serialize, Clone)]
pub struct MetricsSnapshot {
    pub requests: u64,
    pub ttft_ms: RangeMetric,
    pub tok_per_sec_x1000: RangeMetric,
    pub decode_tok_per_sec_x1000: RangeMetric,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_hit_tokens: u64,
    pub armor_opt_outs: u64,
    pub prefix_lookups: u64,
    pub prefix_first_diff_page_last: i64,
    pub prefix_diverged_before_system_tools: u64,
    pub prefix_hit_ratio_milli_avg: u64,
    pub per_user: BTreeMap<u32, UserUsage>,
    pub per_model: BTreeMap<String, ModelUsage>,
}

#[derive(Clone, Copy)]
pub struct Record<'a> {
    pub user_id: u32,
    pub model: &'a str,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub ttft_ms: u64,
    pub tok_per_sec_x1000: u64,
    pub decode_tok_per_sec_x1000: Option<u64>,
    pub cache_hit_tokens: u64,
    pub armor_opt_out: bool,
}

#[derive(Default)]
struct RangeAccum {
    min: u64,
    max: u64,
    sum: u128,
    samples: u64,
}

impl RangeAccum {
    fn record(&mut self, value: u64) {
        if self.samples == 0 {
            self.min = value;
            self.max = value;
        } else {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
        self.sum += u128::from(value);
        self.samples += 1;
    }

    fn snapshot(&self) -> RangeMetric {
        if self.samples == 0 {
            return RangeMetric::default();
        }
        RangeMetric {
            min: self.min,
            avg: (self.sum / u128::from(self.samples)) as u64,
            max: self.max,
            samples: self.samples,
        }
    }
}

#[derive(Default)]
struct ScalarRanges {
    ttft: RangeAccum,
    tps: RangeAccum,
    decode_tps: RangeAccum,
}

/// Request counters and coherent per-request range metrics.
pub struct Metrics {
    requests: AtomicU64,
    ranges: Mutex<ScalarRanges>,
    input_tokens: AtomicU64,
    output_tokens: AtomicU64,
    cache_hit_tokens: AtomicU64,
    armor_opt_outs: AtomicU64,
    prefix_lookups: AtomicU64,
    prefix_first_diff_page_last: AtomicI64,
    prefix_diverged_before_system_tools: AtomicU64,
    prefix_hit_ratio_milli_sum: AtomicU64,
    prefix_hit_ratio_milli_count: AtomicU64,
    per_user: Mutex<BTreeMap<u32, UserUsage>>,
    per_model: Mutex<BTreeMap<String, ModelUsage>>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            requests: AtomicU64::new(0),
            ranges: Mutex::new(ScalarRanges::default()),
            input_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
            cache_hit_tokens: AtomicU64::new(0),
            armor_opt_outs: AtomicU64::new(0),
            prefix_lookups: AtomicU64::new(0),
            prefix_first_diff_page_last: AtomicI64::new(-1),
            prefix_diverged_before_system_tools: AtomicU64::new(0),
            prefix_hit_ratio_milli_sum: AtomicU64::new(0),
            prefix_hit_ratio_milli_count: AtomicU64::new(0),
            per_user: Mutex::new(BTreeMap::new()),
            per_model: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn record(&self, event: Record<'_>) {
        let Record {
            user_id,
            model,
            input_tokens,
            output_tokens,
            ttft_ms,
            tok_per_sec_x1000,
            decode_tok_per_sec_x1000,
            cache_hit_tokens,
            armor_opt_out,
        } = event;
        self.requests.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut ranges) = self.ranges.lock() {
            ranges.ttft.record(ttft_ms);
            ranges.tps.record(tok_per_sec_x1000);
            if let Some(decode_tps) = decode_tok_per_sec_x1000 {
                ranges.decode_tps.record(decode_tps);
            }
        }
        self.input_tokens.fetch_add(input_tokens, Ordering::Relaxed);
        self.output_tokens
            .fetch_add(output_tokens, Ordering::Relaxed);
        self.cache_hit_tokens
            .fetch_add(cache_hit_tokens, Ordering::Relaxed);
        if armor_opt_out {
            self.armor_opt_outs.fetch_add(1, Ordering::Relaxed);
        }

        if let Ok(mut users) = self.per_user.lock() {
            let entry = users.entry(user_id).or_default();
            entry.input_tokens += input_tokens;
            entry.output_tokens += output_tokens;
            entry.requests += 1;
        }
        if let Ok(mut models) = self.per_model.lock() {
            let key = sanitize_model_key(model);
            let bucket = if models.contains_key(&key) || models.len() < MAX_TRACKED_MODELS {
                key
            } else {
                "__other__".to_owned()
            };
            let entry = models.entry(bucket).or_default();
            entry.input_tokens += input_tokens;
            entry.output_tokens += output_tokens;
            entry.requests += 1;
        }
    }

    /// Record one non-PII prefix divergence observation. Only numeric page
    /// counts and lead booleans leave the cache; no tokens or digests.
    pub fn record_prefix_lookup(
        &self,
        first_diff_page: i32,
        diverged_before_system_tools: bool,
        hit_ratio_milli: u32,
    ) {
        self.prefix_lookups.fetch_add(1, Ordering::Relaxed);
        self.prefix_first_diff_page_last
            .store(i64::from(first_diff_page), Ordering::Relaxed);
        if diverged_before_system_tools {
            self.prefix_diverged_before_system_tools
                .fetch_add(1, Ordering::Relaxed);
        }
        self.prefix_hit_ratio_milli_sum
            .fetch_add(u64::from(hit_ratio_milli), Ordering::Relaxed);
        self.prefix_hit_ratio_milli_count
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let (ttft_ms, tok_per_sec_x1000, decode_tok_per_sec_x1000) = self
            .ranges
            .lock()
            .map(|r| (r.ttft.snapshot(), r.tps.snapshot(), r.decode_tps.snapshot()))
            .unwrap_or_default();
        let per_user = self
            .per_user
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        let per_model = self
            .per_model
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        let prefix_hit_count = self.prefix_hit_ratio_milli_count.load(Ordering::Relaxed);
        MetricsSnapshot {
            requests: self.requests.load(Ordering::Relaxed),
            ttft_ms,
            tok_per_sec_x1000,
            decode_tok_per_sec_x1000,
            input_tokens: self.input_tokens.load(Ordering::Relaxed),
            output_tokens: self.output_tokens.load(Ordering::Relaxed),
            cache_hit_tokens: self.cache_hit_tokens.load(Ordering::Relaxed),
            armor_opt_outs: self.armor_opt_outs.load(Ordering::Relaxed),
            prefix_lookups: self.prefix_lookups.load(Ordering::Relaxed),
            prefix_first_diff_page_last: self.prefix_first_diff_page_last.load(Ordering::Relaxed),
            prefix_diverged_before_system_tools: self
                .prefix_diverged_before_system_tools
                .load(Ordering::Relaxed),
            prefix_hit_ratio_milli_avg: self
                .prefix_hit_ratio_milli_sum
                .load(Ordering::Relaxed)
                .checked_div(prefix_hit_count)
                .unwrap_or(0),
            per_user,
            per_model,
        }
    }

    pub fn render_prometheus(&self) -> String {
        let snap = self.snapshot();
        let mut out = String::new();
        let _ = writeln!(out, "halomesh_requests_total {}", snap.requests);
        let _ = writeln!(out, "halomesh_ttft_ms_min {}", snap.ttft_ms.min);
        let _ = writeln!(out, "halomesh_ttft_ms_avg {}", snap.ttft_ms.avg);
        let _ = writeln!(out, "halomesh_ttft_ms_max {}", snap.ttft_ms.max);
        let _ = writeln!(
            out,
            "halomesh_tokens_per_second_min {}",
            format_milli(snap.tok_per_sec_x1000.min)
        );
        let _ = writeln!(
            out,
            "halomesh_tokens_per_second_avg {}",
            format_milli(snap.tok_per_sec_x1000.avg)
        );
        let _ = writeln!(
            out,
            "halomesh_tokens_per_second_max {}",
            format_milli(snap.tok_per_sec_x1000.max)
        );
        let _ = writeln!(
            out,
            "halomesh_decode_tokens_per_second_min {}",
            format_milli(snap.decode_tok_per_sec_x1000.min)
        );
        let _ = writeln!(
            out,
            "halomesh_decode_tokens_per_second_avg {}",
            format_milli(snap.decode_tok_per_sec_x1000.avg)
        );
        let _ = writeln!(
            out,
            "halomesh_decode_tokens_per_second_max {}",
            format_milli(snap.decode_tok_per_sec_x1000.max)
        );
        let _ = writeln!(out, "halomesh_input_tokens_total {}", snap.input_tokens);
        let _ = writeln!(out, "halomesh_output_tokens_total {}", snap.output_tokens);
        let _ = writeln!(
            out,
            "halomesh_prefix_cache_hits_total {}",
            snap.cache_hit_tokens
        );
        let _ = writeln!(out, "halomesh_armor_opt_outs_total {}", snap.armor_opt_outs);
        let _ = writeln!(out, "halomesh_prefix_lookups_total {}", snap.prefix_lookups);
        let _ = writeln!(
            out,
            "halomesh_prefix_first_diff_page_last {}",
            snap.prefix_first_diff_page_last
        );
        let _ = writeln!(
            out,
            "halomesh_prefix_diverged_before_system_tools_total {}",
            snap.prefix_diverged_before_system_tools
        );
        let _ = writeln!(
            out,
            "halomesh_prefix_hit_ratio_milli_avg {}",
            snap.prefix_hit_ratio_milli_avg
        );
        for (user, usage) in &snap.per_user {
            let _ = writeln!(
                out,
                "halomesh_user_input_tokens_total{{user_id=\"{user}\"}} {}",
                usage.input_tokens
            );
            let _ = writeln!(
                out,
                "halomesh_user_output_tokens_total{{user_id=\"{user}\"}} {}",
                usage.output_tokens
            );
            let _ = writeln!(
                out,
                "halomesh_user_requests_total{{user_id=\"{user}\"}} {}",
                usage.requests
            );
        }
        for (model, usage) in &snap.per_model {
            let escaped = escape_prometheus_label(model);
            let _ = writeln!(
                out,
                "halomesh_model_input_tokens_total{{model=\"{escaped}\"}} {}",
                usage.input_tokens
            );
            let _ = writeln!(
                out,
                "halomesh_model_output_tokens_total{{model=\"{escaped}\"}} {}",
                usage.output_tokens
            );
            let _ = writeln!(
                out,
                "halomesh_model_requests_total{{model=\"{escaped}\"}} {}",
                usage.requests
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_tps_skips_none_and_tracks_range() {
        let metrics = Metrics::new();
        metrics.record(Record {
            user_id: 1,
            model: "test-model",
            input_tokens: 100,
            output_tokens: 1,
            ttft_ms: 500,
            tok_per_sec_x1000: 2_000,
            decode_tok_per_sec_x1000: None,
            cache_hit_tokens: 0,
            armor_opt_out: false,
        });
        let snap = metrics.snapshot();
        assert_eq!(snap.decode_tok_per_sec_x1000.samples, 0);
        assert_eq!(snap.decode_tok_per_sec_x1000.min, 0);

        metrics.record(Record {
            user_id: 1,
            model: "test-model",
            input_tokens: 100,
            output_tokens: 51,
            ttft_ms: 500,
            tok_per_sec_x1000: 34_000,
            decode_tok_per_sec_x1000: Some(50_000),
            cache_hit_tokens: 0,
            armor_opt_out: false,
        });
        metrics.record(Record {
            user_id: 1,
            model: "test-model",
            input_tokens: 100,
            output_tokens: 71,
            ttft_ms: 500,
            tok_per_sec_x1000: 40_000,
            decode_tok_per_sec_x1000: Some(70_000),
            cache_hit_tokens: 0,
            armor_opt_out: false,
        });
        let snap = metrics.snapshot();
        assert_eq!(snap.decode_tok_per_sec_x1000.samples, 2);
        assert_eq!(snap.decode_tok_per_sec_x1000.min, 50_000);
        assert_eq!(snap.decode_tok_per_sec_x1000.avg, 60_000);
        assert_eq!(snap.decode_tok_per_sec_x1000.max, 70_000);
        let prom = metrics.render_prometheus();
        assert!(prom.contains("halomesh_decode_tokens_per_second_min 50.000\n"));
        assert!(prom.contains("halomesh_decode_tokens_per_second_avg 60.000\n"));
        assert!(prom.contains("halomesh_decode_tokens_per_second_max 70.000\n"));

        let t0 = std::time::Instant::now();
        assert_eq!(compute_decode_tps_x1000(1, t0, t0), None);
        assert_eq!(compute_decode_tps_x1000(4, t0, t0), None);
        let t19 = t0 + std::time::Duration::from_micros(1_900);
        assert_eq!(compute_decode_tps_x1000(2, t0, t19), Some(526_315));
        let t100 = t0 + std::time::Duration::from_millis(100);
        assert_eq!(compute_decode_tps_x1000(11, t0, t100), Some(100_000));
    }
}
