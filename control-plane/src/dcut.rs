//! MoE-Dcut asymmetric draft allocator with per-owner fairness and bounded
//! progress.
//!
//! The allocator only chooses how many drafts `n_i` each owner verifies. Every
//! draft is still verified by the target. It maximizes the concave utility
//! `sum_i log(A_i(n_i) / T(n))` subject to:
//! - worst-case MoE expert-union latency from the A1 roofline (or online
//!   step-time calibration when supplied),
//! - the p99 step cap `T_cap`,
//! - total rows `sum_i active_sequences_i * (n_i + 1) <= kSpecBatchRows`,
//! - per-owner fairness floor `r_min`,
//! - target-only fallback (`K_i = 0`) when speculation does not improve the
//!   utility or violates the cap/fairness floor.
//!
//! The calibration path is exact for the measured 7-owner M1/M6/M16 points, so
//! a weak early drafter (`tau = 1.539`) correctly selects K=0.

use std::fmt;

use crate::factor_spec::MAX_PROPOSAL_DRAFTS;

pub const MAX_SPEC_BATCH_ROWS: u32 = 576;
pub const MAX_HALOFLASH_DRAFTS: u32 = 15;
pub const MAX_LATENCY_POINTS: usize = 64;
const SCALE: u64 = 1_000_000;

// A1 reconciled roofline constants (A1_roofline.py).
const BW_MEASURED_GBS: f64 = 243.60;
const BW_EFF: f64 = 0.85;
const RDMA_EFF_GBS: f64 = 5.00;
const A_DENSE_GB: f64 = 3.909_211_554;
const E_EXPERT_GB: f64 = 0.239_633_880;
const KV_GB_OWNER: f64 = 0.0614;
const LAUNCH_MS: f64 = 2.5;
const DRAFT_B7_MS: f64 = 1.95;
const K_HIDDEN: f64 = 5_120.0;
const K_LAYERS: f64 = 40.0;
const K_EXPERTS: f64 = 384.0;
const U7_ANCHOR: f64 = 35.944;
const U1_M6_LIVE: f64 = 22.734;
const U7_M6_LIVE: f64 = 103.341;

const NEON_U1: &[(u32, f64)] = &[
    (1, 6.0),
    (6, 22.562_432_662_319_253),
    (8, 27.608_292_220_113_853),
    (10, 32.195_014_177_693_764),
    (12, 36.429_736_245_036_87),
    (16, 43.956_599_081_866_87),
    (24, 56.687_227_324_913_89),
    (32, 67.343_234_836_702_96),
    (64, 97.916_800_643_086_82),
    (128, 135.563_965_517_241_37),
    (256, 177.688_690_476_190_5),
    (512, 220.591_666_666_666_67),
];

const DS_U1: &[(u32, f64)] = &[
    (1, 6.0),
    (3, 12.694),
    (5, 19.389),
    (6, 22.734),
    (8, 27.608_292_220_113_853),
    (10, 32.195_014_177_693_764),
    (12, 36.429_736_245_036_87),
    (16, 43.956_599_081_866_87),
    (24, 56.687_227_324_913_89),
    (32, 67.343_234_836_702_96),
    (64, 97.916_800_643_086_82),
    (128, 135.563_965_517_241_37),
    (256, 177.688_690_476_190_5),
    (512, 220.591_666_666_666_67),
];

fn interp(table: &[(u32, f64)], width: f64) -> f64 {
    if width <= 0.0 {
        return 0.0;
    }
    if width <= f64::from(table[0].0) {
        return table[0].1 * (width / f64::from(table[0].0));
    }
    for pair in table.windows(2) {
        let (x1, y1) = (f64::from(pair[0].0), pair[0].1);
        let (x2, y2) = (f64::from(pair[1].0), pair[1].1);
        if width <= x2 {
            return y1 + (y2 - y1) * ((width - x1) / (x2 - x1));
        }
    }
    table[table.len() - 1].1
}

#[inline]
pub fn u_ind(rows: u32) -> f64 {
    if rows == 0 {
        0.0
    } else {
        K_EXPERTS * (1.0 - (63.0f64 / 64.0).powi(rows as i32))
    }
}

/// A1/verifier13 two-level union using independent 0.8 retention.
pub fn u_gamma80(ks: &[u32]) -> f64 {
    if ks.is_empty() {
        return 0.0;
    }
    if ks.len() == 1 {
        return 6.0f64.max(interp(NEON_U1, f64::from(ks[0] + 1)));
    }
    let mut prod = 1.0f64;
    let mut max_single = 6.0f64;
    for &k in ks {
        let u1 = interp(NEON_U1, f64::from(k + 1));
        max_single = max_single.max(u1);
        let p = (0.80 * u1 / K_EXPERTS).min(1.0);
        prod *= 1.0 - p;
    }
    K_EXPERTS.mul_add(1.0 - prod, 0.0).max(max_single).max(6.0)
}

/// A1_ds empirical linear two-level fit through the live `[5]*7` anchor.
pub fn u_kappa_live(ks: &[u32]) -> f64 {
    if ks.is_empty() {
        return 0.0;
    }
    if ks.len() == 1 {
        return 6.0f64.max(interp(DS_U1, f64::from(ks[0] + 1)));
    }
    let b = ks.len() as f64;
    let anchor = 6.0 + (U7_ANCHOR - 6.0) * (b - 1.0) / 6.0;
    let kappa = (U7_M6_LIVE - U7_ANCHOR) / (7.0 * (U1_M6_LIVE - 6.0));
    let total = anchor
        + kappa
            * ks.iter()
                .map(|&k| (interp(DS_U1, f64::from(k + 1)) - 6.0).max(0.0))
                .sum::<f64>();
    let max_single = ks
        .iter()
        .map(|&k| interp(DS_U1, f64::from(k + 1)))
        .fold(0.0f64, f64::max);
    total.max(max_single).min(K_EXPERTS)
}

/// Worst-case union used by the conservative Dcut constraint.
pub fn worst_case_union(ks: &[u32]) -> f64 {
    u_gamma80(ks).max(u_kappa_live(ks))
}

/// Geometric expected drafts per step for constant per-slot acceptance `p`.
pub fn geom_tau(k: u32, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if (1.0 - p).abs() < 1e-12 {
        return f64::from(k + 1);
    }
    (1.0 - p.powi(k as i32 + 1)) / (1.0 - p)
}

fn rdma_time_ms_v13(total_rows: u32) -> f64 {
    let attn = f64::from(total_rows) * K_HIDDEN * 2.0;
    let moe = f64::from(total_rows) * K_HIDDEN * 4.0;
    let per_layer = (4.0 / 3.0) * (attn + moe);
    let total_gb = K_LAYERS * per_layer / 1e9;
    let wire_ms = (total_gb / RDMA_EFF_GBS) * 1e3;
    0.50 * wire_ms + 0.80
}

#[derive(Clone, Debug, PartialEq)]
pub struct RooflineLatencyConfig {
    pub eta: f64,
    pub fixed_dense_gb: f64,
    pub expert_gb: f64,
    pub kv_owner_gb: f64,
    pub launch_ms: f64,
    pub draft_ms: f64,
    pub rdma_on: bool,
}

impl Default for RooflineLatencyConfig {
    fn default() -> Self {
        Self {
            eta: BW_EFF,
            fixed_dense_gb: A_DENSE_GB,
            expert_gb: E_EXPERT_GB,
            kv_owner_gb: KV_GB_OWNER,
            launch_ms: LAUNCH_MS,
            draft_ms: DRAFT_B7_MS,
            rdma_on: true,
        }
    }
}

impl RooflineLatencyConfig {
    pub fn conservative() -> Self {
        Self::default()
    }

    pub fn predict_ms(&self, ks: &[u32]) -> f64 {
        if ks.is_empty() {
            return 0.0;
        }
        let rows: u32 = ks.iter().map(|k| k + 1).sum();
        let owners = ks.len() as f64;
        let u_experts = worst_case_union(ks);
        let kv_gb = self.kv_owner_gb * owners;
        let weight_kv_gb = self.fixed_dense_gb + self.expert_gb * u_experts + kv_gb;
        let mut ms = (weight_kv_gb / (BW_MEASURED_GBS * self.eta)) * 1e3 + self.launch_ms;
        if ks.iter().any(|k| *k > 0) {
            ms += self.draft_ms;
        }
        if self.rdma_on {
            ms += rdma_time_ms_v13(rows);
        }
        ms
    }

    pub fn predict_us(&self, ks: &[u32]) -> u64 {
        let ms = self.predict_ms(ks);
        if ms <= 0.0 {
            0
        } else {
            (ms * 1_000.0).ceil().min(u64::MAX as f64) as u64
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatencyPoint {
    pub total_rows: u32,
    pub step_us: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LatencyError {
    Empty,
    ZeroRows,
    ZeroStep,
    DuplicateRows,
    TooManyPoints,
}

impl fmt::Display for LatencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "latency calibration requires at least one point"),
            Self::ZeroRows => write!(f, "latency calibration rows must be positive"),
            Self::ZeroStep => write!(f, "latency calibration step time must be positive"),
            Self::DuplicateRows => write!(f, "latency calibration rows must be unique"),
            Self::TooManyPoints => write!(f, "latency calibration exceeds the point limit"),
        }
    }
}

impl std::error::Error for LatencyError {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CalibratedLatency {
    points: Vec<LatencyPoint>,
}

impl CalibratedLatency {
    pub fn new(mut points: Vec<LatencyPoint>) -> Result<Self, LatencyError> {
        if points.is_empty() {
            return Err(LatencyError::Empty);
        }
        if points.len() > MAX_LATENCY_POINTS {
            return Err(LatencyError::TooManyPoints);
        }
        if points.iter().any(|point| point.total_rows == 0) {
            return Err(LatencyError::ZeroRows);
        }
        if points.iter().any(|point| point.step_us == 0) {
            return Err(LatencyError::ZeroStep);
        }
        points.sort_by_key(|point| point.total_rows);
        if points
            .windows(2)
            .any(|pair| pair[0].total_rows == pair[1].total_rows)
        {
            return Err(LatencyError::DuplicateRows);
        }
        Ok(Self { points })
    }

    pub fn points(&self) -> &[LatencyPoint] {
        &self.points
    }

    /// Recalibrate online from one observed step. Deterministic and bounded:
    /// same rows replace the point; at capacity the oldest low-row point is
    /// dropped before inserting.
    pub fn observe(&mut self, point: LatencyPoint) {
        if point.total_rows == 0 || point.step_us == 0 {
            return;
        }
        if let Some(existing) = self
            .points
            .iter_mut()
            .find(|existing| existing.total_rows == point.total_rows)
        {
            existing.step_us = point.step_us;
            return;
        }
        if self.points.len() >= MAX_LATENCY_POINTS {
            self.points.remove(0);
        }
        let position = self
            .points
            .iter()
            .position(|existing| existing.total_rows > point.total_rows)
            .unwrap_or(self.points.len());
        self.points.insert(position, point);
    }

    /// Piecewise linear interpolation; below the first point it interpolates
    /// from the origin, above the last it extends the final segment.
    pub fn predict_us(&self, total_rows: u32) -> Option<u64> {
        if total_rows == 0 {
            return Some(0);
        }
        if self.points.is_empty() {
            return None;
        }
        let first = self.points[0];
        if total_rows <= first.total_rows {
            let scaled =
                u128::from(first.step_us) * u128::from(total_rows) / u128::from(first.total_rows);
            return Some(scaled.max(1).min(u128::from(u64::MAX)) as u64);
        }
        for pair in self.points.windows(2) {
            let left = pair[0];
            let right = pair[1];
            if total_rows <= right.total_rows {
                let dr = u128::from(right.total_rows - left.total_rows);
                let dt = u128::from(right.step_us.saturating_sub(left.step_us));
                let scaled =
                    u128::from(left.step_us) + u128::from(total_rows - left.total_rows) * dt / dr;
                return Some(scaled.max(1).min(u128::from(u64::MAX)) as u64);
            }
        }
        if self.points.len() == 1 {
            let last = self.points[0];
            let scaled =
                u128::from(last.step_us) * u128::from(total_rows) / u128::from(last.total_rows);
            return Some(scaled.max(1).min(u128::from(u64::MAX)) as u64);
        }
        let left = self.points[self.points.len() - 2];
        let right = self.points[self.points.len() - 1];
        let dr = u128::from(right.total_rows - left.total_rows);
        let dt = u128::from(right.step_us.saturating_sub(left.step_us));
        let scaled =
            u128::from(right.step_us) + u128::from(total_rows - right.total_rows) * dt / dr;
        Some(scaled.max(1).min(u128::from(u64::MAX)) as u64)
    }
}

#[derive(Clone, Debug, Default)]
pub struct StepLatencyModel {
    pub calibration: CalibratedLatency,
    pub roofline: Option<RooflineLatencyConfig>,
}

impl StepLatencyModel {
    pub fn calibrated(points: Vec<LatencyPoint>) -> Result<Self, LatencyError> {
        Ok(Self {
            calibration: CalibratedLatency::new(points)?,
            roofline: None,
        })
    }

    pub fn conservative() -> Self {
        Self {
            calibration: CalibratedLatency::default(),
            roofline: Some(RooflineLatencyConfig::conservative()),
        }
    }

    pub fn with_roofline(mut self, roofline: RooflineLatencyConfig) -> Self {
        self.roofline = Some(roofline);
        self
    }

    pub fn observe_step(&mut self, total_rows: u32, step_us: u64) {
        self.calibration.observe(LatencyPoint {
            total_rows,
            step_us,
        });
    }

    pub fn predict_us(&self, ks: &[u32]) -> u64 {
        if ks.is_empty() {
            return 0;
        }
        let rows: u32 = ks.iter().map(|k| k + 1).sum();
        let empirical = self.calibration.predict_us(rows).unwrap_or(0);
        let roofline = self
            .roofline
            .as_ref()
            .map(|model| model.predict_us(ks))
            .unwrap_or(0);
        empirical.max(roofline)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DcutOwnerInput {
    pub user_id: u32,
    pub active_sequences: u32,
    pub max_drafts: u32,
    pub confidence_permille: Vec<u16>,
    pub acceptance_permille: u32,
}

impl DcutOwnerInput {
    pub fn new(user_id: u32, active_sequences: u32, max_drafts: u32) -> Self {
        Self {
            user_id,
            active_sequences,
            max_drafts,
            confidence_permille: Vec::new(),
            acceptance_permille: 0,
        }
    }

    pub fn with_confidence(mut self, confidence_permille: Vec<u16>) -> Self {
        self.confidence_permille = confidence_permille;
        self
    }

    pub fn with_acceptance(mut self, acceptance_permille: u32) -> Self {
        self.acceptance_permille = acceptance_permille;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DcutOwnerHint {
    pub user_id: u32,
    pub max_drafts: Option<u32>,
    pub confidence_permille: Vec<u16>,
    pub acceptance_permille: Option<u32>,
}

impl DcutOwnerHint {
    pub fn new(user_id: u32) -> Self {
        Self {
            user_id,
            max_drafts: None,
            confidence_permille: Vec::new(),
            acceptance_permille: None,
        }
    }

    pub fn with_max_drafts(mut self, max_drafts: u32) -> Self {
        self.max_drafts = Some(max_drafts);
        self
    }

    pub fn with_confidence(mut self, confidence_permille: Vec<u16>) -> Self {
        self.confidence_permille = confidence_permille;
        self
    }

    pub fn with_acceptance(mut self, acceptance_permille: u32) -> Self {
        self.acceptance_permille = Some(acceptance_permille);
        self
    }
}

#[derive(Clone, Debug)]
pub struct DcutConfig {
    pub max_total_rows: u32,
    pub t_cap_us: u64,
    pub fairness_floor_milli_tps: u64,
    pub max_k_cap: u32,
    pub latency: StepLatencyModel,
}

impl Default for DcutConfig {
    fn default() -> Self {
        Self {
            max_total_rows: MAX_SPEC_BATCH_ROWS,
            t_cap_us: 150_000,
            fairness_floor_milli_tps: 0,
            max_k_cap: MAX_PROPOSAL_DRAFTS as u32,
            latency: StepLatencyModel::conservative(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DcutOwnerAllocation {
    pub user_id: u32,
    pub k_star: u32,
    pub rows: u32,
    pub expected_tokens_scaled: u64,
    pub rate_milli_tps: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DcutAllocation {
    pub owners: Vec<DcutOwnerAllocation>,
    pub total_rows: u32,
    pub predicted_step_us: u64,
    pub aggregate_rate_milli_tps: u64,
    pub min_rate_milli_tps: u64,
    pub target_only_rate_milli_tps: u64,
    pub fairness_ok: bool,
    pub p99_ok: bool,
    pub used_target_only: bool,
    pub objective: f64,
}

pub struct DcutAllocator {
    config: DcutConfig,
}

struct Participant {
    user_id: u32,
    active_sequences: u32,
    max_n: usize,
    a_scaled: Vec<u64>,
}

#[derive(Clone)]
struct Evaluation {
    total_rows: u32,
    predicted_step_us: u64,
    score: f64,
    min_rate_milli_tps: u64,
    aggregate_rate_milli_tps: u64,
    owner_rates: Vec<u64>,
    owner_expected: Vec<u64>,
}

impl DcutAllocator {
    pub fn new(mut config: DcutConfig) -> Self {
        config.max_total_rows = config.max_total_rows.clamp(1, MAX_SPEC_BATCH_ROWS);
        config.max_k_cap = config.max_k_cap.min(MAX_PROPOSAL_DRAFTS as u32);
        Self { config }
    }

    fn build_participants(&self, owners: &[DcutOwnerInput]) -> Vec<Participant> {
        let mut participants = Vec::new();
        for owner in owners {
            if owner.active_sequences == 0 {
                continue;
            }
            let mut max_n = owner
                .max_drafts
                .min(self.config.max_k_cap)
                .min(MAX_PROPOSAL_DRAFTS as u32) as usize;
            if !owner.confidence_permille.is_empty() {
                max_n = max_n.min(owner.confidence_permille.len());
            }
            let mut a_scaled = Vec::with_capacity(max_n + 1);
            a_scaled.push(SCALE);
            let mut survival = SCALE;
            for slot in 0..max_n {
                let confidence = if !owner.confidence_permille.is_empty() {
                    owner.confidence_permille[slot].min(1000)
                } else {
                    owner.acceptance_permille.min(1000) as u16
                };
                survival = survival * u64::from(confidence) / 1000;
                let next = a_scaled[slot].saturating_add(survival);
                a_scaled.push(next);
            }
            participants.push(Participant {
                user_id: owner.user_id,
                active_sequences: owner.active_sequences,
                max_n,
                a_scaled,
            });
        }
        participants
    }

    fn expanded_ks(participants: &[Participant], ks: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        for (index, participant) in participants.iter().enumerate() {
            for _ in 0..participant.active_sequences {
                out.push(ks[index]);
            }
        }
        out
    }

    fn evaluate(&self, participants: &[Participant], ks: &[u32]) -> Option<Evaluation> {
        if participants.is_empty() {
            return Some(Evaluation {
                total_rows: 0,
                predicted_step_us: 0,
                score: 0.0,
                min_rate_milli_tps: 0,
                aggregate_rate_milli_tps: 0,
                owner_rates: Vec::new(),
                owner_expected: Vec::new(),
            });
        }
        let expanded = Self::expanded_ks(participants, ks);
        let total_rows: u32 = participants
            .iter()
            .enumerate()
            .map(|(index, participant)| {
                participant
                    .active_sequences
                    .saturating_mul(ks[index].saturating_add(1))
            })
            .sum();
        let predicted_step_us = self.config.latency.predict_us(&expanded);
        if predicted_step_us == 0 {
            return None;
        }
        let mut sum_log = 0.0f64;
        let mut owner_rates = Vec::with_capacity(participants.len());
        let mut owner_expected = Vec::with_capacity(participants.len());
        let mut aggregate_rate = 0u128;
        let mut min_rate = u64::MAX;
        for (index, participant) in participants.iter().enumerate() {
            let a_scaled = participant.a_scaled[ks[index] as usize];
            let expanded_count = u64::from(participant.active_sequences);
            sum_log += f64::from(participant.active_sequences) * (a_scaled as f64).ln();
            let per_owner_expected = a_scaled.saturating_mul(expanded_count);
            let rate = (u128::from(a_scaled) * 1_000 / u128::from(predicted_step_us)) as u64;
            owner_rates.push(rate);
            owner_expected.push(per_owner_expected);
            aggregate_rate +=
                u128::from(per_owner_expected) * 1_000 / u128::from(predicted_step_us);
            min_rate = min_rate.min(rate);
        }
        let sequences: u32 = participants.iter().map(|p| p.active_sequences).sum();
        let score = sum_log - f64::from(sequences) * (predicted_step_us as f64).ln();
        Some(Evaluation {
            total_rows,
            predicted_step_us,
            score,
            min_rate_milli_tps: min_rate,
            aggregate_rate_milli_tps: aggregate_rate.min(u128::from(u64::MAX)) as u64,
            owner_rates,
            owner_expected,
        })
    }

    fn build_allocation(
        &self,
        owners: &[DcutOwnerInput],
        participants: &[Participant],
        ks: &[u32],
        eval: Option<Evaluation>,
        target_only_rate_milli_tps: u64,
        used_target_only: bool,
    ) -> DcutAllocation {
        let mut owner_allocations = Vec::with_capacity(owners.len());
        let mut participant_cursor = 0usize;
        for owner in owners {
            let is_active = owner.active_sequences > 0;
            if is_active {
                let participant_index = participant_cursor;
                let participant = &participants[participant_index];
                let (k_star, expected_tokens_scaled, rate_milli_tps) =
                    if let Some(eval) = eval.as_ref() {
                        (
                            ks[participant_index],
                            eval.owner_expected[participant_index],
                            eval.owner_rates[participant_index],
                        )
                    } else {
                        (0, SCALE, target_only_rate_milli_tps)
                    };
                owner_allocations.push(DcutOwnerAllocation {
                    user_id: participant.user_id,
                    k_star,
                    rows: participant
                        .active_sequences
                        .saturating_mul(k_star.saturating_add(1)),
                    expected_tokens_scaled,
                    rate_milli_tps,
                });
                participant_cursor += 1;
            } else {
                owner_allocations.push(DcutOwnerAllocation {
                    user_id: owner.user_id,
                    k_star: 0,
                    rows: 0,
                    expected_tokens_scaled: 0,
                    rate_milli_tps: 0,
                });
            }
        }
        let (total_rows, predicted_step_us, aggregate_rate, min_rate, objective) = match eval {
            Some(eval) => (
                eval.total_rows,
                eval.predicted_step_us,
                eval.aggregate_rate_milli_tps,
                eval.min_rate_milli_tps,
                eval.score,
            ),
            None => (0, 0, 0, 0, 0.0),
        };
        let fairness_ok = min_rate >= self.config.fairness_floor_milli_tps;
        let p99_ok = predicted_step_us <= self.config.t_cap_us;
        DcutAllocation {
            owners: owner_allocations,
            total_rows,
            predicted_step_us,
            aggregate_rate_milli_tps: aggregate_rate,
            min_rate_milli_tps: min_rate,
            target_only_rate_milli_tps,
            fairness_ok,
            p99_ok,
            used_target_only,
            objective,
        }
    }

    pub fn allocate(&self, owners: &[DcutOwnerInput]) -> DcutAllocation {
        let participants = self.build_participants(owners);
        if participants.is_empty() {
            return self.build_allocation(
                owners,
                &participants,
                &[],
                Some(Evaluation {
                    total_rows: 0,
                    predicted_step_us: 0,
                    score: 0.0,
                    min_rate_milli_tps: 0,
                    aggregate_rate_milli_tps: 0,
                    owner_rates: Vec::new(),
                    owner_expected: Vec::new(),
                }),
                0,
                true,
            );
        }
        let n = participants.len();
        let zero_ks = vec![0u32; n];
        let base_rows: u32 = participants.iter().map(|p| p.active_sequences).sum();
        let Some(baseline) = self.evaluate(&participants, &zero_ks) else {
            return self.build_allocation(owners, &participants, &zero_ks, None, 0, true);
        };
        let target_only_rate = baseline.owner_rates.iter().copied().min().unwrap_or(0);
        if base_rows > self.config.max_total_rows {
            return self.build_allocation(
                owners,
                &participants,
                &zero_ks,
                Some(baseline),
                target_only_rate,
                true,
            );
        }
        if baseline.predicted_step_us > self.config.t_cap_us {
            return self.build_allocation(
                owners,
                &participants,
                &zero_ks,
                Some(baseline),
                target_only_rate,
                true,
            );
        }

        let mut ks = zero_ks.clone();
        let mut current = self
            .evaluate(&participants, &ks)
            .expect("baseline evaluated");
        let mut iterations = 0u32;
        loop {
            iterations += 1;
            if iterations > self.config.max_total_rows.saturating_add(n as u32) + 4 {
                break;
            }
            let mut best: Option<(usize, u32, Evaluation)> = None;
            for index in 0..n {
                let next_k = ks[index].saturating_add(1);
                if next_k as usize > participants[index].max_n {
                    continue;
                }
                if participants[index].a_scaled[next_k as usize]
                    <= participants[index].a_scaled[ks[index] as usize]
                {
                    continue;
                }
                let mut candidate = ks.clone();
                candidate[index] = next_k;
                let rows: u32 = participants
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p.active_sequences.saturating_mul(candidate[i] + 1))
                    .sum();
                if rows > self.config.max_total_rows {
                    continue;
                }
                let Some(eval) = self.evaluate(&participants, &candidate) else {
                    continue;
                };
                if eval.predicted_step_us > self.config.t_cap_us {
                    continue;
                }
                let delta = eval.score - current.score;
                if delta <= 1e-9 {
                    continue;
                }
                let better = match best.as_ref() {
                    None => true,
                    Some((old_index, _, old_eval)) => {
                        let old_delta = old_eval.score - current.score;
                        delta > old_delta + 1e-9
                            || ((delta - old_delta).abs() <= 1e-9 && index < *old_index)
                    }
                };
                if better {
                    best = Some((index, next_k, eval));
                }
            }
            let Some((index, next_k, eval)) = best else {
                break;
            };
            ks[index] = next_k;
            current = eval;
        }

        let mut selected_ks = ks;
        let mut selected_eval = current;
        let floor = self.config.fairness_floor_milli_tps;
        if floor > 0 && selected_eval.min_rate_milli_tps < floor {
            let mut repaired = selected_ks.clone();
            let mut repaired_eval = selected_eval.clone();
            let mut repair_iterations = 0u32;
            loop {
                if repaired_eval.min_rate_milli_tps >= floor {
                    break;
                }
                repair_iterations += 1;
                if repair_iterations > self.config.max_total_rows.saturating_add(n as u32) + 4 {
                    break;
                }
                let mut best: Option<(usize, u32, Evaluation)> = None;
                for index in 0..n {
                    if repaired_eval.owner_rates[index] >= floor {
                        continue;
                    }
                    let next_k = repaired[index].saturating_add(1);
                    if next_k as usize > participants[index].max_n {
                        continue;
                    }
                    if participants[index].a_scaled[next_k as usize]
                        <= participants[index].a_scaled[repaired[index] as usize]
                    {
                        continue;
                    }
                    let mut candidate = repaired.clone();
                    candidate[index] = next_k;
                    let rows: u32 = participants
                        .iter()
                        .enumerate()
                        .map(|(i, p)| p.active_sequences.saturating_mul(candidate[i] + 1))
                        .sum();
                    if rows > self.config.max_total_rows {
                        continue;
                    }
                    let Some(eval) = self.evaluate(&participants, &candidate) else {
                        continue;
                    };
                    if eval.predicted_step_us > self.config.t_cap_us {
                        continue;
                    }
                    let better = match best.as_ref() {
                        None => true,
                        Some((_, _, old)) => {
                            eval.min_rate_milli_tps > old.min_rate_milli_tps
                                || (eval.min_rate_milli_tps == old.min_rate_milli_tps
                                    && eval.score > old.score + 1e-9)
                        }
                    };
                    if better {
                        best = Some((index, next_k, eval));
                    }
                }
                let Some((index, next_k, eval)) = best else {
                    break;
                };
                repaired[index] = next_k;
                repaired_eval = eval;
            }
            if repaired_eval.min_rate_milli_tps >= floor
                && repaired_eval.score > baseline.score + 1e-9
            {
                selected_ks = repaired;
                selected_eval = repaired_eval;
            } else {
                return self.build_allocation(
                    owners,
                    &participants,
                    &zero_ks,
                    Some(baseline),
                    target_only_rate,
                    true,
                );
            }
        }

        let all_zero = selected_ks.iter().all(|k| *k == 0);
        if all_zero || selected_eval.score <= baseline.score + 1e-9 {
            return self.build_allocation(
                owners,
                &participants,
                &zero_ks,
                Some(baseline),
                target_only_rate,
                true,
            );
        }
        self.build_allocation(
            owners,
            &participants,
            &selected_ks,
            Some(selected_eval),
            target_only_rate,
            false,
        )
    }
}
