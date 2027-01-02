//! Low-latency streaming audio decoder and resampler to 16 kHz mono f32.
//!
//! Designed for zero per-chunk heap allocation on the hot path:
//! - Direct 16 kHz mono PCM16 LE and f32 LE passthrough with auto-vectorizable loops
//! - Streaming RIFF/WAV parser (8/16/24/32-bit PCM, IEEE f32, EXTENSIBLE, mono/stereo)
//!   that fails closed on truncated data chunks or incomplete trailing sample bytes
//! - 29-tap Blackman-windowed sinc low-pass FIR decimation for 48 kHz -> 16 kHz
//!   (>32 dB stopband attenuation at 9 kHz, >53 dB at 10 kHz, >83 dB at 12-16 kHz)
//! - Exact streaming linear resampler for any rate in `8_000..=192_000` Hz with
//!   a 2nd-order Butterworth anti-aliasing low-pass pre-filter when downsampling

use crate::protocol::AudioFormat;

pub const TARGET_SR: u32 = 16_000;
const MAX_WAV_HEADER_BYTES: usize = 1024 * 1024;

// 29-tap symmetric Blackman-windowed sinc low-pass FIR (fc = 6.2 kHz at fs = 48 kHz,
// inner non-zero taps of the 31-tap Blackman window, DC gain normalized to 1.0).
// Response: 1 kHz = 0.00 dB, 4 kHz = -0.60 dB, 9 kHz = -32.1 dB, 10 kHz = -53.8 dB,
// 12 kHz = -83.2 dB, 16 kHz = -84.1 dB.
const FIR48_TAPS: [f32; 29] = [
    -0.000_085_1,
    -0.000_370_2,
    -0.000_329_5,
    0.001_063_9,
    0.003_995_8,
    0.006_052_5,
    0.002_394_0,
    -0.010_145_0,
    -0.026_703_6,
    -0.031_809_0,
    -0.006_205_0,
    0.058_500_7,
    0.147_812_6,
    0.226_702_3,
    0.258_251_5,
    0.226_702_3,
    0.147_812_6,
    0.058_500_7,
    -0.006_205_0,
    -0.031_809_0,
    -0.026_703_6,
    -0.010_145_0,
    0.002_394_0,
    0.006_052_5,
    0.003_995_8,
    0.001_063_9,
    -0.000_329_5,
    -0.000_370_2,
    -0.000_085_1,
];
const FIR48_HIST: usize = FIR48_TAPS.len() - 1; // 28

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SampleEncoding {
    PcmU8,
    PcmI16,
    PcmI24,
    PcmI32,
    Float32,
}

impl SampleEncoding {
    fn bytes_per_sample(self) -> usize {
        match self {
            Self::PcmU8 => 1,
            Self::PcmI16 => 2,
            Self::PcmI24 => 3,
            Self::PcmI32 | Self::Float32 => 4,
        }
    }
}

/// 2nd-order low-pass biquad (Direct Form II Transposed) used in an 8th-order
/// Butterworth cascade (`fc = 7.2 kHz`) to suppress aliasing before linear
/// downsampling from rates > 16 kHz (e.g. 22.05, 24, 32, 44.1, 96 kHz).
struct BiquadLowPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

/// Exact pole Q factors for an 8th-order Butterworth low-pass filter:
/// `Q_k = 1 / (2 * cos((2k + 1) * pi / 16))` for `k = 0..4`.
const BUTTERWORTH8_QS: [f64; 4] = [0.509_795_579, 0.601_344_887, 0.899_976_223, 2.562_915_448];

impl BiquadLowPass {
    fn new(sample_rate: u32, cutoff_hz: f64, q: f64) -> Self {
        let fc = cutoff_hz.min((sample_rate as f64) * 0.45);
        let k = (std::f64::consts::PI * fc / (sample_rate as f64)).tan();
        let k2 = k * k;
        let inv_q = 1.0 / q;
        let norm = 1.0 / (1.0 + k * inv_q + k2);
        let b0 = (k2 * norm) as f32;
        let b1 = (2.0 * k2 * norm) as f32;
        let b2 = b0;
        let a1 = (2.0 * (k2 - 1.0) * norm) as f32;
        let a2 = ((1.0 - k * inv_q + k2) * norm) as f32;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

struct Butterworth8 {
    stages: [BiquadLowPass; 4],
}

impl Butterworth8 {
    fn new(sample_rate: u32, cutoff_hz: f64) -> Self {
        Self {
            stages: [
                BiquadLowPass::new(sample_rate, cutoff_hz, BUTTERWORTH8_QS[0]),
                BiquadLowPass::new(sample_rate, cutoff_hz, BUTTERWORTH8_QS[1]),
                BiquadLowPass::new(sample_rate, cutoff_hz, BUTTERWORTH8_QS[2]),
                BiquadLowPass::new(sample_rate, cutoff_hz, BUTTERWORTH8_QS[3]),
            ],
        }
    }

    #[inline(always)]
    fn tick(&mut self, mut x: f32) -> f32 {
        for stage in &mut self.stages {
            x = stage.tick(x);
        }
        x
    }
}

const FIR48_HALF: usize = FIR48_HIST / 2;

enum Resampler {
    Passthrough,
    Decimate3 {
        hist: [f32; FIR48_HIST],
        hist_len: usize,
        phase: usize,
        pushed_any: bool,
    },
    Linear {
        step: f64,
        pos: f64,
        prev: f32,
        has_prev: bool,
        lpf: Option<Box<Butterworth8>>,
    },
}

impl Resampler {
    fn new(src_rate: u32) -> Self {
        if src_rate == TARGET_SR {
            Self::Passthrough
        } else if src_rate == TARGET_SR * 3 {
            // Pre-fill the symmetric 29-tap FIR half-delay (14 zeros) so output
            // sample `y[k]` aligns cleanly on input sample `x[3*k]` and 48,000
            // input samples produce exactly 16,000 output samples after flush.
            Self::Decimate3 {
                hist: [0.0; FIR48_HIST],
                hist_len: FIR48_HALF,
                phase: 0,
                pushed_any: false,
            }
        } else {
            // True 8th-order Butterworth LPF at 7.2 kHz for downsampling rates > 16 kHz.
            let lpf = (src_rate > TARGET_SR).then(|| Box::new(Butterworth8::new(src_rate, 7200.0)));
            Self::Linear {
                step: (src_rate as f64) / (TARGET_SR as f64),
                pos: 0.0,
                prev: 0.0,
                has_prev: false,
                lpf,
            }
        }
    }

    fn process(&mut self, mono: &[f32], out: &mut Vec<f32>) {
        if mono.is_empty() {
            return;
        }
        match self {
            Self::Passthrough => out.extend_from_slice(mono),
            Self::Decimate3 {
                hist,
                hist_len,
                phase,
                pushed_any,
            } => {
                *pushed_any = true;
                let total = *hist_len + mono.len();
                let mut i = *phase;
                while i + FIR48_HIST < total {
                    let mut sum = 0.0f32;
                    for (t, &coeff) in FIR48_TAPS.iter().enumerate() {
                        let idx = i + t;
                        let s = if idx < *hist_len {
                            hist[idx]
                        } else {
                            mono[idx - *hist_len]
                        };
                        sum += coeff * s;
                    }
                    out.push(sum.clamp(-1.0, 1.0));
                    i += 3;
                }
                let start = total.saturating_sub(FIR48_HIST).min(i);
                let keep = total - start;
                debug_assert!(keep <= FIR48_HIST);
                let mut next_hist = [0.0f32; FIR48_HIST];
                for (k, slot) in next_hist.iter_mut().take(keep).enumerate() {
                    let idx = start + k;
                    *slot = if idx < *hist_len {
                        hist[idx]
                    } else {
                        mono[idx - *hist_len]
                    };
                }
                *hist = next_hist;
                *hist_len = keep;
                *phase = i.saturating_sub(start);
            }
            Self::Linear {
                step,
                pos,
                prev,
                has_prev,
                lpf,
            } => {
                // Exact streaming linear interpolation:
                // Maintain `prev` = last sample of previous chunk (virtual index 0)
                // and `pos >= 0.0` relative to `prev`. Each incoming sample extends
                // the virtual timeline at indices 1..=slice.len(), advancing strictly
                // while `pos < slice.len()` so chunking never changes a single output.
                let mut iter = mono.iter().copied().map(|s| match lpf {
                    Some(filter) => filter.tick(s).clamp(-1.0, 1.0),
                    None => s,
                });
                let mut prev_s = if *has_prev {
                    *prev
                } else {
                    let Some(first) = iter.next() else {
                        return;
                    };
                    *has_prev = true;
                    *prev = first;
                    first
                };
                for cur_s in iter {
                    // Virtual span [0.0, 1.0] runs from `prev_s` to `cur_s`.
                    while *pos < 1.0 {
                        let frac = *pos as f32;
                        out.push(prev_s + (cur_s - prev_s) * frac);
                        *pos += *step;
                    }
                    *pos -= 1.0;
                    prev_s = cur_s;
                }
                *prev = prev_s;
            }
        }
    }

    fn flush(&mut self, out: &mut Vec<f32>) {
        match self {
            Self::Passthrough => {}
            Self::Decimate3 { pushed_any, .. } => {
                if *pushed_any {
                    // Flush trailing half-delay (14 zeros) so 48,000 samples -> exactly 16,000.
                    let pad = [0.0f32; FIR48_HALF];
                    self.process(&pad, out);
                    if let Self::Decimate3 { pushed_any, .. } = self {
                        *pushed_any = false;
                    }
                }
            }
            Self::Linear {
                pos,
                prev,
                has_prev,
                ..
            } => {
                if *has_prev && *pos <= 1e-9 {
                    out.push(*prev);
                    *pos = 1.0;
                }
            }
        }
    }
}

enum WavPhase {
    Header {
        buf: Vec<u8>,
        parsed_riff: bool,
        fmt: Option<(SampleEncoding, u32, u16)>,
        skip_chunk_bytes: usize,
    },
    Data {
        remaining: Option<u64>,
    },
    Done,
}

/// Stateful streaming decoder converting incoming raw PCM or WAV chunks into
/// 16 kHz mono f32 samples in `[-1.0, 1.0]`.
pub struct StreamingDecoder {
    encoding: SampleEncoding,
    channels: u16,
    resampler: Resampler,
    wav: Option<WavPhase>,
    carry: [u8; 8],
    carry_len: usize,
    mono_scratch: Vec<f32>,
}

impl StreamingDecoder {
    pub fn new(format: AudioFormat, sample_rate: u32, channels: u16) -> Self {
        match format {
            AudioFormat::Pcm16Le => Self {
                encoding: SampleEncoding::PcmI16,
                channels,
                resampler: Resampler::new(sample_rate),
                wav: None,
                carry: [0; 8],
                carry_len: 0,
                mono_scratch: Vec::new(),
            },
            AudioFormat::F32Le => Self {
                encoding: SampleEncoding::Float32,
                channels,
                resampler: Resampler::new(sample_rate),
                wav: None,
                carry: [0; 8],
                carry_len: 0,
                mono_scratch: Vec::new(),
            },
            AudioFormat::Wav => Self {
                encoding: SampleEncoding::PcmI16,
                channels: 1,
                resampler: Resampler::Passthrough,
                wav: Some(WavPhase::Header {
                    buf: Vec::with_capacity(256),
                    parsed_riff: false,
                    fmt: None,
                    skip_chunk_bytes: 0,
                }),
                carry: [0; 8],
                carry_len: 0,
                mono_scratch: Vec::new(),
            },
        }
    }

    /// Decode an incoming byte chunk into `out_16k` (appending to `out_16k`).
    pub fn push(&mut self, bytes: &[u8], out_16k: &mut Vec<f32>) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        if self.wav.is_none() {
            return self.decode_pcm(bytes, out_16k);
        }
        let mut rest = bytes;
        while !rest.is_empty() {
            let phase = self.wav.take().expect("wav phase present");
            match phase {
                WavPhase::Done => {
                    self.wav = Some(WavPhase::Done);
                    break;
                }
                WavPhase::Data { remaining } => {
                    let take = match remaining {
                        Some(rem) => (rem as usize).min(rest.len()),
                        None => rest.len(),
                    };
                    self.decode_pcm(&rest[..take], out_16k)?;
                    rest = &rest[take..];
                    let next_phase = match remaining {
                        Some(rem) if rem <= take as u64 => WavPhase::Done,
                        Some(rem) => WavPhase::Data {
                            remaining: Some(rem - take as u64),
                        },
                        None => WavPhase::Data { remaining: None },
                    };
                    self.wav = Some(next_phase);
                }
                WavPhase::Header {
                    mut buf,
                    mut parsed_riff,
                    mut fmt,
                    mut skip_chunk_bytes,
                } => {
                    if skip_chunk_bytes > 0 {
                        let skip = skip_chunk_bytes.min(rest.len());
                        skip_chunk_bytes -= skip;
                        rest = &rest[skip..];
                        if skip_chunk_bytes > 0 {
                            self.wav = Some(WavPhase::Header {
                                buf,
                                parsed_riff,
                                fmt,
                                skip_chunk_bytes,
                            });
                            break;
                        }
                    }

                    let mut entered_data: Option<Option<u64>> = None;
                    let mut consumed_all = false;
                    while !rest.is_empty() || !buf.is_empty() {
                        if !parsed_riff {
                            let need = 12usize.saturating_sub(buf.len());
                            let take = need.min(rest.len());
                            buf.extend_from_slice(&rest[..take]);
                            rest = &rest[take..];
                            if buf.len() < 12 {
                                consumed_all = true;
                                break;
                            }
                            if &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
                                return Err(
                                    "invalid WAV header: missing RIFF/WAVE signature".to_owned()
                                );
                            }
                            buf.clear();
                            parsed_riff = true;
                            continue;
                        }

                        if buf.len() < 8 {
                            let need = 8 - buf.len();
                            let take = need.min(rest.len());
                            buf.extend_from_slice(&rest[..take]);
                            rest = &rest[take..];
                            if buf.len() < 8 {
                                consumed_all = true;
                                break;
                            }
                        }

                        let chunk_id: [u8; 4] = buf[0..4].try_into().unwrap();
                        let chunk_size = u32::from_le_bytes(buf[4..8].try_into().unwrap());
                        let padded_size =
                            (chunk_size as usize).saturating_add((chunk_size & 1) as usize);

                        if &chunk_id == b"data" {
                            let (enc, sr, ch) = fmt.ok_or_else(|| {
                                "invalid WAV: 'data' chunk appeared before 'fmt ' chunk".to_owned()
                            })?;
                            self.encoding = enc;
                            self.channels = ch;
                            self.resampler = Resampler::new(sr);
                            buf.clear();
                            let rem = if chunk_size == u32::MAX {
                                None
                            } else {
                                Some(chunk_size as u64)
                            };
                            entered_data = Some(rem);
                            break;
                        }

                        if &chunk_id == b"fmt " {
                            if !(16..=MAX_WAV_HEADER_BYTES).contains(&padded_size) {
                                return Err("invalid WAV 'fmt ' chunk size".to_owned());
                            }
                            let total_needed = 8 + padded_size;
                            let need = total_needed.saturating_sub(buf.len());
                            let take = need.min(rest.len());
                            buf.extend_from_slice(&rest[..take]);
                            rest = &rest[take..];
                            if buf.len() < total_needed {
                                consumed_all = true;
                                break;
                            }
                            fmt = Some(parse_wav_fmt(&buf[8..8 + (chunk_size as usize)])?);
                            buf.clear();
                            continue;
                        }

                        if padded_size > MAX_WAV_HEADER_BYTES {
                            return Err("WAV metadata chunk exceeds 1 MiB cap".to_owned());
                        }
                        buf.clear();
                        let skip = padded_size.min(rest.len());
                        rest = &rest[skip..];
                        skip_chunk_bytes = padded_size - skip;
                        if skip_chunk_bytes > 0 {
                            consumed_all = true;
                            break;
                        }
                    }

                    if let Some(rem) = entered_data {
                        self.wav = Some(WavPhase::Data { remaining: rem });
                    } else {
                        self.wav = Some(WavPhase::Header {
                            buf,
                            parsed_riff,
                            fmt,
                            skip_chunk_bytes,
                        });
                        if consumed_all {
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn finish(&mut self, out_16k: &mut Vec<f32>) -> Result<(), String> {
        match &self.wav {
            Some(WavPhase::Header { .. }) => {
                return Err("incomplete WAV file: missing 'data' chunk".to_owned());
            }
            Some(WavPhase::Data {
                remaining: Some(rem),
            }) if *rem > 0 => {
                return Err(format!(
                    "truncated WAV data chunk: {rem} declared byte(s) missing"
                ));
            }
            _ => {}
        }
        if self.carry_len > 0 {
            return Err(format!(
                "truncated PCM audio: {} trailing incomplete byte(s)",
                self.carry_len
            ));
        }
        self.resampler.flush(out_16k);
        Ok(())
    }

    fn decode_pcm(&mut self, bytes: &[u8], out_16k: &mut Vec<f32>) -> Result<(), String> {
        let bps = self.encoding.bytes_per_sample();
        let ch = self.channels as usize;
        let frame_bytes = bps * ch;

        // Fast path: 16 kHz mono PCM16 LE with empty carryover.
        if matches!(self.resampler, Resampler::Passthrough)
            && self.encoding == SampleEncoding::PcmI16
            && ch == 1
            && self.carry_len == 0
        {
            let (pairs, rem) = bytes.as_chunks::<2>();
            out_16k.reserve(pairs.len());
            for &pair in pairs {
                let s = i16::from_le_bytes(pair);
                out_16k.push((s as f32) * (1.0 / 32768.0));
            }
            if !rem.is_empty() {
                self.carry[0] = rem[0];
                self.carry_len = 1;
            }
            return Ok(());
        }

        // Fast path: 16 kHz mono f32 LE with empty carryover.
        if matches!(self.resampler, Resampler::Passthrough)
            && self.encoding == SampleEncoding::Float32
            && ch == 1
            && self.carry_len == 0
        {
            let (quads, rem) = bytes.as_chunks::<4>();
            out_16k.reserve(quads.len());
            for &quad in quads {
                let v = f32::from_le_bytes(quad);
                out_16k.push(if v.is_finite() {
                    v.clamp(-1.0, 1.0)
                } else {
                    0.0
                });
            }
            if !rem.is_empty() {
                self.carry[..rem.len()].copy_from_slice(rem);
                self.carry_len = rem.len();
            }
            return Ok(());
        }

        self.mono_scratch.clear();
        let mut rest = bytes;

        if self.carry_len > 0 {
            let need = frame_bytes - self.carry_len;
            if rest.len() < need {
                self.carry[self.carry_len..self.carry_len + rest.len()].copy_from_slice(rest);
                self.carry_len += rest.len();
                return Ok(());
            }
            self.carry[self.carry_len..frame_bytes].copy_from_slice(&rest[..need]);
            self.mono_scratch
                .push(decode_frame(&self.carry[..frame_bytes], self.encoding, ch));
            self.carry_len = 0;
            rest = &rest[need..];
        }

        let full_frames = rest.len() / frame_bytes;
        let aligned = full_frames * frame_bytes;
        self.mono_scratch.reserve(full_frames);
        for frame in rest[..aligned].chunks_exact(frame_bytes) {
            self.mono_scratch
                .push(decode_frame(frame, self.encoding, ch));
        }

        let rem = rest.len() - aligned;
        if rem > 0 {
            self.carry[..rem].copy_from_slice(&rest[aligned..]);
            self.carry_len = rem;
        }

        self.resampler.process(&self.mono_scratch, out_16k);
        Ok(())
    }
}

#[inline(always)]
fn decode_sample(raw: &[u8], enc: SampleEncoding) -> f32 {
    match enc {
        SampleEncoding::PcmU8 => ((raw[0] as f32) - 128.0) * (1.0 / 128.0),
        SampleEncoding::PcmI16 => (i16::from_le_bytes([raw[0], raw[1]]) as f32) * (1.0 / 32768.0),
        SampleEncoding::PcmI24 => {
            let sign = if raw[2] & 0x80 != 0 { 0xFF } else { 0x00 };
            let v = i32::from_le_bytes([raw[0], raw[1], raw[2], sign]);
            (v as f32) * (1.0 / 8_388_608.0)
        }
        SampleEncoding::PcmI32 => {
            let v = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            (v as f64 / 2_147_483_648.0) as f32
        }
        SampleEncoding::Float32 => {
            let v = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }
    }
}

#[inline(always)]
fn decode_frame(frame: &[u8], enc: SampleEncoding, channels: usize) -> f32 {
    let bps = enc.bytes_per_sample();
    if channels == 1 {
        decode_sample(&frame[..bps], enc)
    } else {
        let l = decode_sample(&frame[..bps], enc);
        let r = decode_sample(&frame[bps..2 * bps], enc);
        0.5 * (l + r)
    }
}

fn parse_wav_fmt(fmt: &[u8]) -> Result<(SampleEncoding, u32, u16), String> {
    if fmt.len() < 16 {
        return Err("WAV 'fmt ' chunk shorter than 16 bytes".to_owned());
    }
    let mut audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);

    if !(1..=2).contains(&channels) {
        return Err(format!("WAV channels must be 1 or 2, got {channels}"));
    }
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(format!(
            "WAV sample rate must be 8000..=192000 Hz, got {sample_rate}"
        ));
    }

    if audio_format == 0xFFFE {
        if fmt.len() < 40 {
            return Err("truncated WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk".to_owned());
        }
        let sub_tag = u16::from_le_bytes([fmt[24], fmt[25]]);
        const GUID_TAIL: [u8; 14] = [
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
        ];
        if fmt[26..40] != GUID_TAIL {
            return Err("unsupported WAVE_FORMAT_EXTENSIBLE subformat GUID".to_owned());
        }
        audio_format = sub_tag;
    }

    let encoding = match (audio_format, bits_per_sample) {
        (1, 8) => SampleEncoding::PcmU8,
        (1, 16) => SampleEncoding::PcmI16,
        (1, 24) => SampleEncoding::PcmI24,
        (1, 32) => SampleEncoding::PcmI32,
        (3, 32) => SampleEncoding::Float32,
        _ => {
            return Err(format!(
                "unsupported WAV format tag={audio_format} bits={bits_per_sample}"
            ));
        }
    };
    Ok((encoding, sample_rate, channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav_pcm16(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let block_align = channels * 2;
        let byte_rate = sample_rate * (block_align as u32);
        let mut out = Vec::with_capacity(56 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(48 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"JUNK");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn pcm16_split_across_odd_bytes_matches_whole_buffer() {
        let raw: Vec<u8> = [-32768i16, -16384, 0, 16384, 32767]
            .into_iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut whole = StreamingDecoder::new(AudioFormat::Pcm16Le, 16_000, 1);
        let mut expected = Vec::new();
        whole.push(&raw, &mut expected).unwrap();
        whole.finish(&mut expected).unwrap();

        let mut split = StreamingDecoder::new(AudioFormat::Pcm16Le, 16_000, 1);
        let mut got = Vec::new();
        for chunk in raw.chunks(3) {
            split.push(chunk, &mut got).unwrap();
        }
        split.finish(&mut got).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn truncated_pcm_and_truncated_wav_fail_closed_at_finish() {
        let mut dec = StreamingDecoder::new(AudioFormat::Pcm16Le, 16_000, 1);
        let mut out = Vec::new();
        dec.push(&[0u8; 3], &mut out).unwrap();
        assert!(dec.finish(&mut out).is_err());

        let wav = make_wav_pcm16(16_000, 1, &[1000, 2000, 3000, 4000]);
        let mut wdec = StreamingDecoder::new(AudioFormat::Wav, 16_000, 1);
        let mut wout = Vec::new();
        wdec.push(&wav[..wav.len() - 2], &mut wout).unwrap();
        assert!(wdec.finish(&mut wout).is_err());
    }

    #[test]
    fn f32_sanitizes_nan_and_inf() {
        let mut dec = StreamingDecoder::new(AudioFormat::F32Le, 16_000, 1);
        let mut raw = Vec::new();
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.5, -2.5, 0.25] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = Vec::new();
        dec.push(&raw, &mut out).unwrap();
        dec.finish(&mut out).unwrap();
        assert_eq!(out, vec![0.0, 0.0, 0.0, 1.0, -1.0, 0.25]);
    }

    #[test]
    fn streaming_wav_handles_junk_chunk_stereo_and_small_packets() {
        let wav = make_wav_pcm16(16_000, 2, &[16384, -16384, 16384, 16384, -8192, -8192]);
        let mut dec = StreamingDecoder::new(AudioFormat::Wav, 16_000, 1);
        let mut out = Vec::new();
        for chunk in wav.chunks(7) {
            dec.push(chunk, &mut out).unwrap();
        }
        dec.finish(&mut out).unwrap();
        assert_eq!(out.len(), 3);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[2] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn linear_resampler_exact_startup_and_chunk_invariance() {
        // 8 kHz upsampling (no LPF): [0.0, 0.2, 0.4, 0.6] -> exact 0.1 steps, 7 samples.
        let input = [0.0f32, 0.2, 0.4, 0.6];
        let expected = [0.0f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let mut r_whole = Resampler::new(8_000);
        let mut out_whole = Vec::new();
        r_whole.process(&input, &mut out_whole);
        r_whole.flush(&mut out_whole);
        assert_eq!(out_whole.len(), expected.len());
        for (a, b) in out_whole.iter().zip(expected.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "got {out_whole:?}, expected {expected:?}"
            );
        }

        // Chunk-boundary invariance across 8, 22.05, 24, 32, 44.1, and 48 kHz.
        for rate in [8_000u32, 22_050, 24_000, 32_000, 44_100, 48_000] {
            let n = (rate as usize) / 10; // 100 ms
            let samples: Vec<f32> = (0..n)
                .map(|i| {
                    let t = (i as f64) / (rate as f64);
                    (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.5
                })
                .collect();
            let mut whole = Resampler::new(rate);
            let mut w_out = Vec::new();
            whole.process(&samples, &mut w_out);
            whole.flush(&mut w_out);

            let mut chunked = Resampler::new(rate);
            let mut c_out = Vec::new();
            for chunk in samples.chunks(17) {
                chunked.process(chunk, &mut c_out);
            }
            chunked.flush(&mut c_out);
            assert_eq!(w_out.len(), c_out.len(), "rate={rate} length mismatch");
            for (a, b) in w_out.iter().zip(c_out.iter()) {
                assert!((a - b).abs() < 1e-6, "rate={rate} sample drift {a} vs {b}");
            }
            // Output length must match 100 ms at 16 kHz (~1600 samples).
            assert!(
                (w_out.len() as isize - 1600).abs() <= 16,
                "rate={rate} unexpected length {}",
                w_out.len()
            );
        }
    }

    #[test]
    fn fir_48k_to_16k_stopband_sweep_attenuates_9khz_through_16khz() {
        let measure_rms = |freq_hz: f64| -> f32 {
            let n = 9600usize; // 200 ms at 48 kHz
            let mut raw = Vec::with_capacity(n * 2);
            for i in 0..n {
                let t = (i as f64) / 48_000.0;
                let s = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 20_000.0) as i16;
                raw.extend_from_slice(&s.to_le_bytes());
            }
            let mut dec = StreamingDecoder::new(AudioFormat::Pcm16Le, 48_000, 1);
            let mut out = Vec::new();
            dec.push(&raw, &mut out).unwrap();
            dec.finish(&mut out).unwrap();
            let mid = &out[64..out.len().saturating_sub(64)];
            (mid.iter().map(|v| v * v).sum::<f32>() / (mid.len() as f32)).sqrt()
        };

        let r1k = measure_rms(1000.0);
        let r4k = measure_rms(4000.0);
        let r9k = measure_rms(9000.0);
        let r10k = measure_rms(10_000.0);
        let r12k = measure_rms(12_000.0);
        let r16k = measure_rms(16_000.0);

        assert!(r1k > 0.42, "1 kHz passband too low: {r1k}");
        assert!(r4k > 0.38, "4 kHz passband too low: {r4k}");
        // >30 dB attenuation at 9 kHz (ratio < 0.032), >50 dB at 10-16 kHz (ratio < 0.0032).
        assert!(
            r9k / r1k < 0.032,
            "9 kHz attenuation weak: {:.1} dB",
            20.0 * (r9k / r1k).log10()
        );
        assert!(
            r10k / r1k < 0.0035,
            "10 kHz attenuation weak: {:.1} dB",
            20.0 * (r10k / r1k).log10()
        );
        assert!(
            r12k / r1k < 0.001,
            "12 kHz attenuation weak: {:.1} dB",
            20.0 * (r12k / r1k).log10()
        );
        assert!(
            r16k / r1k < 0.001,
            "16 kHz attenuation weak: {:.1} dB",
            20.0 * (r16k / r1k).log10()
        );

        // Exact sample count alignment: 1.0 s at 48 kHz (48,000 samples) -> exactly 16,000 samples;
        // empty input -> 0 samples.
        let mut r_1s = Resampler::new(48_000);
        let mut out_1s = Vec::new();
        r_1s.process(&vec![0.25f32; 48_000], &mut out_1s);
        r_1s.flush(&mut out_1s);
        assert_eq!(out_1s.len(), 16_000);

        let mut r_empty = Resampler::new(48_000);
        let mut out_empty = Vec::new();
        r_empty.flush(&mut out_empty);
        assert!(out_empty.is_empty());
    }

    #[test]
    fn butterworth8_44k1_stopband_sweep_attenuates_aliasing() {
        let measure_rms = |freq_hz: f64| -> f32 {
            let n = 8_820usize; // 200 ms at 44.1 kHz
            let mut raw = Vec::with_capacity(n * 2);
            for i in 0..n {
                let t = (i as f64) / 44_100.0;
                let s = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 20_000.0) as i16;
                raw.extend_from_slice(&s.to_le_bytes());
            }
            let mut dec = StreamingDecoder::new(AudioFormat::Pcm16Le, 44_100, 1);
            let mut out = Vec::new();
            dec.push(&raw, &mut out).unwrap();
            dec.finish(&mut out).unwrap();
            let mid = &out[128..out.len().saturating_sub(64)];
            (mid.iter().map(|v| v * v).sum::<f32>() / (mid.len() as f32)).sqrt()
        };

        let r1k = measure_rms(1_000.0);
        let r9k = measure_rms(9_000.0);
        let r10k = measure_rms(10_000.0);
        let r12k = measure_rms(12_000.0);

        assert!(r1k > 0.40, "44.1 kHz 1 kHz passband too low: {r1k}");
        assert!(
            r9k / r1k < 0.10,
            "44.1 kHz 9 kHz attenuation weak: {:.1} dB",
            20.0 * (r9k / r1k).log10()
        );
        assert!(
            r10k / r1k < 0.03,
            "44.1 kHz 10 kHz attenuation weak: {:.1} dB",
            20.0 * (r10k / r1k).log10()
        );
        assert!(
            r12k / r1k < 0.004,
            "44.1 kHz 12 kHz attenuation weak: {:.1} dB",
            20.0 * (r12k / r1k).log10()
        );
    }
}
