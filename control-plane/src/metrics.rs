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
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_hit_tokens: u64,
    pub armor_opt_outs: u64,
    pub prefix_lookups: u64,
    pub prefix_first_diff_page_last: i64,
    pub prefix_diverged_before_system_tools: u64,
    pub prefix_hit_ratio_milli_avg: u64,
    pub fairness_steps: u64,
    pub fairness_floor_permille_last: u64,
    pub fairness_floor_permille_avg: u64,
    pub fairness_lead_capped_streams: u64,
    pub fairness_min_committed_tokens_last: u64,
    pub fairness_max_committed_tokens_last: u64,
    pub queue_wait_ms: RangeMetric,
    pub per_user: BTreeMap<u32, UserUsage>,
    pub per_model: BTreeMap<String, ModelUsage>,
}

pub struct Record<'a> {
    pub user_id: u32,
    pub model: &'a str,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub ttft_ms: u64,
    pub tok_per_sec_x1000: u64,
    pub cache_hit_tokens: u64,
    pub armor_opt_out: bool,
}

/// Atomic scalar counters. Min starts at `u64::MAX`; snapshot maps an empty
/// sample set to zero instead of exposing the sentinel.
pub struct Metrics {
    requests: AtomicU64,
    ttft_min: AtomicU64,
    ttft_max: AtomicU64,
    ttft_sum: AtomicU64,
    ttft_count: AtomicU64,
    tps_min: AtomicU64,
    tps_max: AtomicU64,
    tps_sum: AtomicU64,
    tps_count: AtomicU64,
    input_tokens: AtomicU64,
    output_tokens: AtomicU64,
    cache_hit_tokens: AtomicU64,
    armor_opt_outs: AtomicU64,
    prefix_lookups: AtomicU64,
    prefix_first_diff_page_last: AtomicI64,
    prefix_diverged_before_system_tools: AtomicU64,
    prefix_hit_ratio_milli_sum: AtomicU64,
    prefix_hit_ratio_milli_count: AtomicU64,
    fairness_steps: AtomicU64,
    fairness_floor_sum: AtomicU64,
    fairness_floor_last: AtomicU64,
    fairness_lead_capped: AtomicU64,
    fairness_min_committed_last: AtomicU64,
    fairness_max_committed_last: AtomicU64,
    queue_wait_min: AtomicU64,
    queue_wait_max: AtomicU64,
    queue_wait_sum: AtomicU64,
    queue_wait_count: AtomicU64,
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
            ttft_min: AtomicU64::new(u64::MAX),
            ttft_max: AtomicU64::new(0),
            ttft_sum: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            tps_min: AtomicU64::new(u64::MAX),
            tps_max: AtomicU64::new(0),
            tps_sum: AtomicU64::new(0),
            tps_count: AtomicU64::new(0),
            input_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
            cache_hit_tokens: AtomicU64::new(0),
            armor_opt_outs: AtomicU64::new(0),
            prefix_lookups: AtomicU64::new(0),
            prefix_first_diff_page_last: AtomicI64::new(-1),
            prefix_diverged_before_system_tools: AtomicU64::new(0),
            prefix_hit_ratio_milli_sum: AtomicU64::new(0),
            prefix_hit_ratio_milli_count: AtomicU64::new(0),
            fairness_steps: AtomicU64::new(0),
            fairness_floor_sum: AtomicU64::new(0),
            fairness_floor_last: AtomicU64::new(0),
            fairness_lead_capped: AtomicU64::new(0),
            fairness_min_committed_last: AtomicU64::new(0),
            fairness_max_committed_last: AtomicU64::new(0),
            queue_wait_min: AtomicU64::new(u64::MAX),
            queue_wait_max: AtomicU64::new(0),
            queue_wait_sum: AtomicU64::new(0),
            queue_wait_count: AtomicU64::new(0),
            per_user: Mutex::new(BTreeMap::new()),
            per_model: Mutex::new(BTreeMap::new()),
        }
    }

    fn update_min(slot: &AtomicU64, value: u64) {
        let mut current = slot.load(Ordering::Relaxed);
        while value < current {
            match slot.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }

    fn update_max(slot: &AtomicU64, value: u64) {
        let mut current = slot.load(Ordering::Relaxed);
        while value > current {
            match slot.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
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
            cache_hit_tokens,
            armor_opt_out,
        } = event;
        self.requests.fetch_add(1, Ordering::Relaxed);
        Self::update_min(&self.ttft_min, ttft_ms);
        Self::update_max(&self.ttft_max, ttft_ms);
        self.ttft_sum.fetch_add(ttft_ms, Ordering::Relaxed);
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
        Self::update_min(&self.tps_min, tok_per_sec_x1000);
        Self::update_max(&self.tps_max, tok_per_sec_x1000);
        self.tps_sum.fetch_add(tok_per_sec_x1000, Ordering::Relaxed);
        self.tps_count.fetch_add(1, Ordering::Relaxed);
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

    /// Record one contended decode-step fairness decision: the common
    /// committed-token floor selected by `token_floor_drafts`, the committed
    /// range across active streams, and how many streams the lead cap throttled.
    pub fn record_fairness(
        &self,
        target_permille: u32,
        min_committed: u64,
        max_committed: u64,
        lead_capped_streams: u32,
    ) {
        self.fairness_steps.fetch_add(1, Ordering::Relaxed);
        self.fairness_floor_sum
            .fetch_add(u64::from(target_permille), Ordering::Relaxed);
        self.fairness_floor_last
            .store(u64::from(target_permille), Ordering::Relaxed);
        self.fairness_lead_capped
            .fetch_add(u64::from(lead_capped_streams), Ordering::Relaxed);
        self.fairness_min_committed_last
            .store(min_committed, Ordering::Relaxed);
        self.fairness_max_committed_last
            .store(max_committed, Ordering::Relaxed);
    }

    /// Record how long a queued request waited between submission and
    /// admission into the engine worker.
    pub fn record_queue_wait_ms(&self, wait_ms: u64) {
        Self::update_min(&self.queue_wait_min, wait_ms);
        Self::update_max(&self.queue_wait_max, wait_ms);
        self.queue_wait_sum.fetch_add(wait_ms, Ordering::Relaxed);
        self.queue_wait_count.fetch_add(1, Ordering::Relaxed);
    }

    fn range(min: &AtomicU64, max: &AtomicU64, sum: &AtomicU64, count: &AtomicU64) -> RangeMetric {
        let samples = count.load(Ordering::Relaxed);
        if samples == 0 {
            return RangeMetric::default();
        }
        RangeMetric {
            min: min.load(Ordering::Relaxed),
            avg: sum.load(Ordering::Relaxed) / samples,
            max: max.load(Ordering::Relaxed),
            samples,
        }
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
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
        let fairness_steps = self.fairness_steps.load(Ordering::Relaxed);
        MetricsSnapshot {
            requests: self.requests.load(Ordering::Relaxed),
            ttft_ms: Self::range(
                &self.ttft_min,
                &self.ttft_max,
                &self.ttft_sum,
                &self.ttft_count,
            ),
            tok_per_sec_x1000: Self::range(
                &self.tps_min,
                &self.tps_max,
                &self.tps_sum,
                &self.tps_count,
            ),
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
            fairness_steps,
            fairness_floor_permille_last: self.fairness_floor_last.load(Ordering::Relaxed),
            fairness_floor_permille_avg: self
                .fairness_floor_sum
                .load(Ordering::Relaxed)
                .checked_div(fairness_steps)
                .unwrap_or(0),
            fairness_lead_capped_streams: self.fairness_lead_capped.load(Ordering::Relaxed),
            fairness_min_committed_tokens_last: self
                .fairness_min_committed_last
                .load(Ordering::Relaxed),
            fairness_max_committed_tokens_last: self
                .fairness_max_committed_last
                .load(Ordering::Relaxed),
            queue_wait_ms: Self::range(
                &self.queue_wait_min,
                &self.queue_wait_max,
                &self.queue_wait_sum,
                &self.queue_wait_count,
            ),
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
        let _ = writeln!(out, "halomesh_fairness_steps_total {}", snap.fairness_steps);
        let _ = writeln!(
            out,
            "halomesh_fairness_floor_permille_last {}",
            snap.fairness_floor_permille_last
        );
        let _ = writeln!(
            out,
            "halomesh_fairness_floor_permille_avg {}",
            snap.fairness_floor_permille_avg
        );
        let _ = writeln!(
            out,
            "halomesh_fairness_lead_capped_streams_total {}",
            snap.fairness_lead_capped_streams
        );
        let _ = writeln!(
            out,
            "halomesh_fairness_min_committed_tokens_last {}",
            snap.fairness_min_committed_tokens_last
        );
        let _ = writeln!(
            out,
            "halomesh_fairness_max_committed_tokens_last {}",
            snap.fairness_max_committed_tokens_last
        );
        let _ = writeln!(out, "halomesh_queue_wait_ms_min {}", snap.queue_wait_ms.min);
        let _ = writeln!(out, "halomesh_queue_wait_ms_avg {}", snap.queue_wait_ms.avg);
        let _ = writeln!(out, "halomesh_queue_wait_ms_max {}", snap.queue_wait_ms.max);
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
