//! Low-latency streaming audio decoder and resampler to 16 kHz mono f32.
//!
//! Designed for zero per-chunk heap allocation on the hot path:
//! - Direct 16 kHz mono PCM16 LE and f32 LE passthrough with auto-vectorizable loops
//! - Streaming RIFF/WAV parser (8/16/24/32-bit PCM, IEEE f32, EXTENSIBLE, mono/stereo)
//! - Exact 3:1 low-pass FIR decimation for 48 kHz -> 16 kHz (WebRTC / browser mic standard)
//! - Stateful streaming linear resampler for any other rate in `8_000..=192_000` Hz

use crate::protocol::AudioFormat;

pub const TARGET_SR: u32 = 16_000;
const MAX_WAV_HEADER_BYTES: usize = 1024 * 1024;

// 15-tap symmetric Hamming-windowed sinc low-pass filter (fc = 0.44 * Nyquist_16k = 7.04 kHz
// at 48 kHz input, DC gain = 1.0) for clean 48 kHz -> 16 kHz decimation without aliasing.
const FIR48_TAPS: [f32; 15] = [
    -0.002_849_5,
    0.004_954_0,
    0.014_235_7,
    -0.018_398_2,
    -0.052_833_7,
    0.044_452_0,
    0.295_099_1,
    0.430_681_2,
    0.295_099_1,
    0.044_452_0,
    -0.052_833_7,
    -0.018_398_2,
    0.014_235_7,
    0.004_954_0,
    -0.002_849_5,
];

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

enum Resampler {
    Passthrough,
    Decimate3 {
        hist: [f32; 14],
        hist_len: usize,
        phase: usize,
    },
    Linear {
        step: f64,
        pos: f64,
        prev: f32,
        has_prev: bool,
    },
}

impl Resampler {
    fn new(src_rate: u32) -> Self {
        if src_rate == TARGET_SR {
            Self::Passthrough
        } else if src_rate == TARGET_SR * 3 {
            Self::Decimate3 {
                hist: [0.0; 14],
                hist_len: 0,
                phase: 0,
            }
        } else {
            Self::Linear {
                step: (src_rate as f64) / (TARGET_SR as f64),
                pos: 0.0,
                prev: 0.0,
                has_prev: false,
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
            } => {
                // Feed samples while keeping a 14-sample history window.
                let total = *hist_len + mono.len();
                let mut i = *phase;
                while i + 14 < total {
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
                // Advance history so `i` starts at 0..2 on the next call.
                let drop = i.min(total);
                let rem = total - drop;
                debug_assert!(rem <= 14 + 2);
                let keep = rem.min(14);
                let start = total - keep;
                let mut next_hist = [0.0f32; 14];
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
            } => {
                if !*has_prev {
                    *prev = mono[0];
                    *has_prev = true;
                }
                // Virtual stream: index 0 is `*prev`, indices 1..=mono.len() are `mono`.
                let max_idx = mono.len() as f64;
                while *pos <= max_idx {
                    let idx = *pos as usize;
                    let frac = (*pos - (idx as f64)) as f32;
                    let s0 = if idx == 0 { *prev } else { mono[idx - 1] };
                    let s1 = if idx < mono.len() {
                        mono[idx]
                    } else {
                        mono[mono.len() - 1]
                    };
                    out.push(s0 + (s1 - s0) * frac);
                    *pos += *step;
                }
                *pos -= max_idx;
                *prev = mono[mono.len() - 1];
            }
        }
    }

    fn flush(&mut self, out: &mut Vec<f32>) {
        if let Self::Decimate3 { hist_len, .. } = self
            && *hist_len > 0
        {
            let pad = [0.0f32; 7];
            self.process(&pad, out);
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

                    // Parse RIFF header and chunk headers incrementally.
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

                        // Ensure 8-byte chunk header is in `buf`.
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

                        // Unknown chunk (LIST, JUNK, bext, fact, etc.): skip safely.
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
        if let Some(WavPhase::Header { .. }) = self.wav {
            return Err("incomplete WAV file: missing 'data' chunk".to_owned());
        }
        self.resampler.flush(out_16k);
        Ok(())
    }

    fn decode_pcm(&mut self, bytes: &[u8], out_16k: &mut Vec<f32>) -> Result<(), String> {
        let bps = self.encoding.bytes_per_sample();
        let ch = self.channels as usize;
        let frame_bytes = bps * ch;

        // Fast path: 16 kHz mono PCM16 LE with empty carryover (most live streams!).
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

        // General path: decode into reusable mono scratch buffer, then resample.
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
        // WAVE_FORMAT_EXTENSIBLE: subformat GUID starts at byte 24.
        if fmt.len() < 40 {
            return Err("truncated WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk".to_owned());
        }
        let sub_tag = u16::from_le_bytes([fmt[24], fmt[25]]);
        // Standard Microsoft KSDATAFORMAT_SUBTYPE tail bytes.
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
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        // Insert an extra JUNK chunk before fmt to verify chunk skipping.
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

        let mut split = StreamingDecoder::new(AudioFormat::Pcm16Le, 16_000, 1);
        let mut got = Vec::new();
        for chunk in raw.chunks(3) {
            split.push(chunk, &mut got).unwrap();
        }
        assert_eq!(got, expected);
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
    fn fir_48k_to_16k_preserves_1khz_and_attenuates_16khz() {
        let n = 4800usize; // 100 ms at 48 kHz
        let mut low = Vec::with_capacity(n * 2);
        let mut high = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = (i as f64) / 48_000.0;
            let s_low = ((2.0 * std::f64::consts::PI * 1000.0 * t).sin() * 20_000.0) as i16;
            let s_high = ((2.0 * std::f64::consts::PI * 16_000.0 * t).sin() * 20_000.0) as i16;
            low.extend_from_slice(&s_low.to_le_bytes());
            high.extend_from_slice(&s_high.to_le_bytes());
        }
        let mut dec_low = StreamingDecoder::new(AudioFormat::Pcm16Le, 48_000, 1);
        let mut out_low = Vec::new();
        dec_low.push(&low, &mut out_low).unwrap();
        dec_low.finish(&mut out_low).unwrap();

        let mut dec_high = StreamingDecoder::new(AudioFormat::Pcm16Le, 48_000, 1);
        let mut out_high = Vec::new();
        dec_high.push(&high, &mut out_high).unwrap();
        dec_high.finish(&mut out_high).unwrap();

        let rms = |xs: &[f32]| -> f32 {
            let mid = &xs[32..xs.len().saturating_sub(32)];
            (mid.iter().map(|v| v * v).sum::<f32>() / (mid.len() as f32)).sqrt()
        };
        assert!(out_low.len() >= 1590 && out_low.len() <= 1610);
        assert!(rms(&out_low) > 0.35, "1 kHz tone should pass cleanly");
        assert!(
            rms(&out_high) < 0.02,
            "16 kHz alias tone must be attenuated"
        );
    }
}
