//! Binary framing (`HMA1`) and zero-dependency JSON helpers for the isolated
//! HaloMesh TinyASR Unix-socket worker.
//!
//! Frame layout: `[tag: u8][len: u32 LE][payload: len bytes]`.
//! Every payload is bounded by `MAX_FRAME_BYTES` so malformed peers cannot
//! trigger unbounded allocations.

use std::io::{self, IoSlice, Read, Write};
use tinyasr::Word;

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_PROMPT_BYTES: usize = 8 * 1024;

// Client -> Worker tags.
pub const TAG_PING: u8 = 0x01;
pub const TAG_START: u8 = 0x02;
pub const TAG_AUDIO: u8 = 0x03;
pub const TAG_FINISH: u8 = 0x04;

// Worker -> Client tags.
pub const TAG_PONG: u8 = 0x81;
pub const TAG_READY: u8 = 0x82;
pub const TAG_EVENT: u8 = 0x83;
pub const TAG_DONE: u8 = 0x84;
pub const TAG_ERROR: u8 = 0x8F;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamMode {
    Live,
    File,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFormat {
    Pcm16Le,
    F32Le,
    Wav,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartRequest {
    pub mode: StreamMode,
    pub format: AudioFormat,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: Option<String>,
    pub beam: Option<usize>,
    pub low_cpu: bool,
    pub prompt: Option<String>,
}

/// Read one framed message into `buf` (reusing its capacity across calls).
/// Returns `Ok(None)` on clean EOF at a frame boundary.
pub fn read_frame<R: Read>(reader: &mut R, buf: &mut Vec<u8>) -> io::Result<Option<u8>> {
    let mut header = [0u8; 5];
    let mut got = 0usize;
    while got < header.len() {
        match reader.read(&mut header[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated audio frame header",
                ));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    let tag = header[0];
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "audio IPC frame exceeds size cap",
        ));
    }
    buf.resize(len, 0);
    if len > 0 {
        reader.read_exact(buf)?;
    }
    Ok(Some(tag))
}

/// Write one framed message in a single vectored syscall whenever possible.
pub fn write_frame<W: Write>(writer: &mut W, tag: u8, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "outgoing audio IPC frame exceeds size cap",
        ));
    }
    let len = (payload.len() as u32).to_le_bytes();
    let header = [tag, len[0], len[1], len[2], len[3]];
    if payload.is_empty() {
        return writer.write_all(&header);
    }
    let mut h_off = 0usize;
    let mut p_off = 0usize;
    while h_off < header.len() || p_off < payload.len() {
        let mut slices = [IoSlice::new(&[]), IoSlice::new(&[])];
        let count = if h_off < header.len() {
            slices[0] = IoSlice::new(&header[h_off..]);
            slices[1] = IoSlice::new(&payload[p_off..]);
            2
        } else {
            slices[0] = IoSlice::new(&payload[p_off..]);
            1
        };
        match writer.write_vectored(&slices[..count]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "audio IPC peer closed during write",
                ));
            }
            Ok(n) => {
                let h_rem = header.len() - h_off;
                if n <= h_rem {
                    h_off += n;
                } else {
                    h_off = header.len();
                    p_off += n - h_rem;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub fn write_error<W: Write>(writer: &mut W, code: &str, message: &str) -> io::Result<()> {
    let mut out = String::with_capacity(message.len() + 48);
    out.push_str("{\"code\":");
    push_json_str(&mut out, code);
    out.push_str(",\"message\":");
    push_json_str(&mut out, message);
    out.push('}');
    write_frame(writer, TAG_ERROR, out.as_bytes())
}

pub fn format_pong(
    chunk_ms: u32,
    languages: &[String],
    has_lid: bool,
    has_para: bool,
    default_lang: Option<&str>,
    threads: usize,
) -> String {
    let mut out = String::with_capacity(160 + languages.len() * 10);
    out.push_str("{\"version\":");
    push_u64(&mut out, PROTOCOL_VERSION as u64);
    out.push_str(",\"chunk_ms\":");
    push_u64(&mut out, chunk_ms as u64);
    out.push_str(",\"languages\":[");
    for (i, lang) in languages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, lang);
    }
    out.push_str("],\"has_lid\":");
    out.push_str(if has_lid { "true" } else { "false" });
    out.push_str(",\"has_para\":");
    out.push_str(if has_para { "true" } else { "false" });
    out.push_str(",\"threads\":");
    push_u64(&mut out, threads as u64);
    if let Some(lang) = default_lang {
        out.push_str(",\"default_language\":");
        push_json_str(&mut out, lang);
    }
    out.push('}');
    out
}

pub fn format_ready(language: &str, chunk_ms: u32) -> String {
    let mut out = String::with_capacity(80 + language.len());
    out.push_str("{\"type\":\"ready\",\"version\":1,\"language\":");
    push_json_str(&mut out, language);
    out.push_str(",\"chunk_ms\":");
    push_u64(&mut out, chunk_ms as u64);
    out.push('}');
    out
}

pub fn format_done(language: &str, audio_ms: u64, committed_segments: u64) -> String {
    let mut out = String::with_capacity(96 + language.len());
    out.push_str("{\"type\":\"done\",\"language\":");
    push_json_str(&mut out, language);
    out.push_str(",\"audio_ms\":");
    push_u64(&mut out, audio_ms);
    out.push_str(",\"committed_segments\":");
    push_u64(&mut out, committed_segments);
    out.push('}');
    out
}

/// Join TinyASR words into human-readable text respecting `Word::join` (no
/// leading space for CJK characters, Khmer syllables, and newline tokens).
pub fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        if w.text.is_empty() {
            continue;
        }
        if !w.join && !out.is_empty() && !out.ends_with(|c: char| c.is_whitespace()) {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

pub fn format_commit_event(kind: &str, words: &[Word], text: &str, offset_s: f64) -> String {
    let leading_join = words.first().is_some_and(|w| w.join);
    let mut out = String::with_capacity(80 + text.len() + words.len() * 40);
    out.push_str("{\"type\":");
    push_json_str(&mut out, kind);
    out.push_str(",\"text\":");
    push_json_str(&mut out, text);
    if leading_join {
        out.push_str(",\"join\":true");
    }
    out.push_str(",\"words\":");
    push_words_json(&mut out, words, offset_s);
    out.push('}');
    out
}

pub fn format_partial_event(open: &[Word], tail: &[Word], offset_s: f64) -> String {
    let mut combined = String::new();
    for w in open.iter().chain(tail.iter()) {
        if w.text.is_empty() {
            continue;
        }
        if !w.join && !combined.is_empty() && !combined.ends_with(|c: char| c.is_whitespace()) {
            combined.push(' ');
        }
        combined.push_str(&w.text);
    }
    let mut out = String::with_capacity(80 + combined.len() + (open.len() + tail.len()) * 40);
    out.push_str("{\"type\":\"partial\",\"text\":");
    push_json_str(&mut out, &combined);
    out.push_str(",\"open\":");
    push_words_json(&mut out, open, offset_s);
    out.push_str(",\"tail\":");
    push_words_json(&mut out, tail, offset_s);
    out.push('}');
    out
}

pub fn format_eou_event(at: f64, p: f32) -> String {
    let mut out = String::with_capacity(48);
    out.push_str("{\"type\":\"eou\",\"at\":");
    push_fixed(&mut out, at, 2);
    out.push_str(",\"p\":");
    push_fixed(&mut out, p as f64, 3);
    out.push('}');
    out
}

fn push_words_json(out: &mut String, words: &[Word], offset_s: f64) {
    out.push('[');
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"text\":");
        push_json_str(out, &w.text);
        out.push_str(",\"start\":");
        push_fixed(out, (w.start as f64) + offset_s, 2);
        out.push_str(",\"end\":");
        push_fixed(out, (w.end as f64) + offset_s, 2);
        if w.join {
            out.push_str(",\"join\":true");
        }
        out.push('}');
    }
    out.push(']');
}

pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let v = c as usize;
                out.push_str("\\u00");
                out.push(HEX[(v >> 4) & 0xf] as char);
                out.push(HEX[v & 0xf] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for &b in &buf[i..] {
        out.push(b as char);
    }
}

fn push_fixed(out: &mut String, v: f64, dp: u32) {
    if !v.is_finite() {
        out.push_str(if dp == 3 { "0.000" } else { "0.00" });
        return;
    }
    let scale = if dp == 3 { 1000.0f64 } else { 100.0f64 };
    let mut n = v * scale;
    if n < 0.0 {
        out.push('-');
        n = -n;
    }
    let scaled = (n + 0.5) as u64;
    let div = if dp == 3 { 1000 } else { 100 };
    push_u64(out, scaled / div);
    out.push('.');
    let frac = scaled % div;
    if dp == 3 {
        out.push((b'0' + (frac / 100) as u8) as char);
        out.push((b'0' + ((frac / 10) % 10) as u8) as char);
        out.push((b'0' + (frac % 10) as u8) as char);
    } else {
        out.push((b'0' + (frac / 10) as u8) as char);
        out.push((b'0' + (frac % 10) as u8) as char);
    }
}

/// Strict flat JSON object parser for `StartRequest` (zero external crates).
/// Rejects duplicate keys, trailing garbage, invalid surrogates, and out-of-range values.
pub fn parse_start_request(bytes: &[u8]) -> Result<StartRequest, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "start payload must be valid UTF-8")?;
    let mut p = JsonParser::new(text);
    p.skip_ws();
    p.expect_byte(b'{')?;
    p.skip_ws();

    let mut mode: Option<StreamMode> = None;
    let mut format: Option<AudioFormat> = None;
    let mut sample_rate: Option<u32> = None;
    let mut channels: Option<u16> = None;
    let mut language: Option<Option<String>> = None;
    let mut beam: Option<Option<usize>> = None;
    let mut low_cpu: Option<bool> = None;
    let mut prompt: Option<Option<String>> = None;

    if p.peek() != Some(b'}') {
        loop {
            p.skip_ws();
            let key = p.parse_string()?;
            p.skip_ws();
            p.expect_byte(b':')?;
            p.skip_ws();
            match key.as_str() {
                "mode" => {
                    if mode.is_some() {
                        return Err("duplicate 'mode' field".to_owned());
                    }
                    let val = p.parse_string()?;
                    mode = Some(match val.as_str() {
                        "live" => StreamMode::Live,
                        "file" => StreamMode::File,
                        _ => return Err(format!("unsupported mode: {val}")),
                    });
                }
                "format" => {
                    if format.is_some() {
                        return Err("duplicate 'format' field".to_owned());
                    }
                    let val = p.parse_string()?;
                    format = Some(match val.as_str() {
                        "pcm16le" | "pcm16" => AudioFormat::Pcm16Le,
                        "f32le" | "f32" => AudioFormat::F32Le,
                        "wav" => AudioFormat::Wav,
                        _ => return Err(format!("unsupported format: {val}")),
                    });
                }
                "sample_rate" => {
                    if sample_rate.is_some() {
                        return Err("duplicate 'sample_rate' field".to_owned());
                    }
                    let sr = p.parse_u64()?;
                    if !(8_000..=192_000).contains(&sr) {
                        return Err("sample_rate must be between 8000 and 192000".to_owned());
                    }
                    sample_rate = Some(sr as u32);
                }
                "channels" => {
                    if channels.is_some() {
                        return Err("duplicate 'channels' field".to_owned());
                    }
                    let ch = p.parse_u64()?;
                    if !(1..=2).contains(&ch) {
                        return Err("channels must be 1 or 2".to_owned());
                    }
                    channels = Some(ch as u16);
                }
                "language" => {
                    if language.is_some() {
                        return Err("duplicate 'language' field".to_owned());
                    }
                    if p.try_null() {
                        language = Some(None);
                    } else {
                        let s = p.parse_string()?;
                        let trimmed = s.trim();
                        if trimmed.len() > 32 {
                            return Err("language code too long".to_owned());
                        }
                        language = Some(if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_owned())
                        });
                    }
                }
                "beam" => {
                    if beam.is_some() {
                        return Err("duplicate 'beam' field".to_owned());
                    }
                    if p.try_null() {
                        beam = Some(None);
                    } else {
                        let b = p.parse_u64()?;
                        if !(1..=8).contains(&b) {
                            return Err("beam must be between 1 and 8".to_owned());
                        }
                        beam = Some(Some(b as usize));
                    }
                }
                "low_cpu" => {
                    if low_cpu.is_some() {
                        return Err("duplicate 'low_cpu' field".to_owned());
                    }
                    low_cpu = Some(p.parse_bool()?);
                }
                "prompt" => {
                    if prompt.is_some() {
                        return Err("duplicate 'prompt' field".to_owned());
                    }
                    if p.try_null() {
                        prompt = Some(None);
                    } else {
                        let s = p.parse_string()?;
                        if s.len() > MAX_PROMPT_BYTES {
                            return Err("prompt exceeds 8 KiB cap".to_owned());
                        }
                        let trimmed = s.trim();
                        prompt = Some(if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_owned())
                        });
                    }
                }
                other => return Err(format!("unknown start field: {other}")),
            }
            p.skip_ws();
            match p.peek() {
                Some(b',') => {
                    p.pos += 1;
                }
                Some(b'}') => break,
                _ => return Err("expected ',' or '}' in start object".to_owned()),
            }
        }
    }
    p.expect_byte(b'}')?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing characters after start object".to_owned());
    }

    let mode = mode.unwrap_or(StreamMode::Live);
    let default_format = match mode {
        StreamMode::Live => AudioFormat::Pcm16Le,
        StreamMode::File => AudioFormat::Wav,
    };
    Ok(StartRequest {
        mode,
        format: format.unwrap_or(default_format),
        sample_rate: sample_rate.unwrap_or(16_000),
        channels: channels.unwrap_or(1),
        language: language.flatten(),
        beam: beam.flatten(),
        low_cpu: low_cpu.unwrap_or(false),
        prompt: prompt.flatten(),
    })
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s,
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{}'", expected as char))
        }
    }

    fn try_null(&mut self) -> bool {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            true
        } else {
            false
        }
    }

    fn parse_bool(&mut self) -> Result<bool, String> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err("expected boolean".to_owned())
        }
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err("expected unsigned integer".to_owned());
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "invalid integer")?;
        s.parse::<u64>()
            .map_err(|_| "integer out of range".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated unicode escape".to_owned());
        }
        let mut val = 0u16;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("invalid hex digit in unicode escape".to_owned()),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape in string".to_owned())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err("lone high surrogate in string".to_owned());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate in string".to_owned());
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "invalid unicode scalar".to_owned())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("lone low surrogate in string".to_owned());
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode scalar".to_owned())?;
                                out.push(ch);
                            }
                        }
                        _ => return Err("invalid escape sequence in string".to_owned()),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in string".to_owned()),
                _ => {
                    // `self.src` was validated as UTF-8 once at entry and `self.pos`
                    // always sits on a UTF-8 character boundary: O(1) per char.
                    let ch = self.src[self.pos..].chars().next().ok_or("invalid UTF-8")?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated string".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn frame_roundtrip_and_size_cap() {
        let mut wire = Vec::new();
        write_frame(&mut wire, TAG_START, b"{\"mode\":\"live\"}").expect("write");
        write_frame(&mut wire, TAG_FINISH, b"").expect("write finish");

        let mut cur = Cursor::new(wire);
        let mut buf = Vec::new();
        assert_eq!(read_frame(&mut cur, &mut buf).unwrap(), Some(TAG_START));
        assert_eq!(buf, b"{\"mode\":\"live\"}");
        assert_eq!(read_frame(&mut cur, &mut buf).unwrap(), Some(TAG_FINISH));
        assert!(buf.is_empty());
        assert_eq!(read_frame(&mut cur, &mut buf).unwrap(), None);

        // Oversized header must fail closed without allocating.
        let mut bad = [0u8; 5];
        bad[0] = TAG_AUDIO;
        bad[1..5].copy_from_slice(&((MAX_FRAME_BYTES as u32) + 1).to_le_bytes());
        let mut bad_cur = Cursor::new(bad);
        assert!(read_frame(&mut bad_cur, &mut buf).is_err());
    }

    #[test]
    fn parse_start_validates_and_rejects_bad_inputs() {
        let req = parse_start_request(
            br#"{"mode":"live","format":"pcm16le","sample_rate":48000,"channels":2,"language":"en","beam":1,"low_cpu":false,"prompt":"HaloMesh"}"#,
        )
        .expect("valid start");
        assert_eq!(req.mode, StreamMode::Live);
        assert_eq!(req.format, AudioFormat::Pcm16Le);
        assert_eq!(req.sample_rate, 48_000);
        assert_eq!(req.channels, 2);
        assert_eq!(req.language.as_deref(), Some("en"));
        assert_eq!(req.beam, Some(1));
        assert_eq!(req.prompt.as_deref(), Some("HaloMesh"));

        assert!(parse_start_request(br#"{"mode":"live","mode":"file"}"#).is_err());
        assert!(parse_start_request(br#"{"sample_rate":100}"#).is_err());
        assert!(parse_start_request(br#"{"channels":6}"#).is_err());
        assert!(parse_start_request(br#"{"beam":0}"#).is_err());
        assert!(parse_start_request(br#"{"unknown":1}"#).is_err());
        assert!(parse_start_request(br#"{"prompt":"\uD800"}"#).is_err());
    }

    #[test]
    fn join_words_respects_join_flag_and_newlines() {
        let ws = vec![
            Word {
                text: "Hello,".into(),
                start: 0.0,
                end: 0.4,
                join: false,
            },
            Word {
                text: "world!".into(),
                start: 0.4,
                end: 0.8,
                join: false,
            },
            Word {
                text: "\n\n".into(),
                start: 0.8,
                end: 0.8,
                join: true,
            },
            Word {
                text: "Next".into(),
                start: 1.0,
                end: 1.3,
                join: false,
            },
        ];
        assert_eq!(join_words(&ws), "Hello, world!\n\nNext");
    }

    #[test]
    fn f64_timestamp_offset_preserves_precision_past_multi_day_streams() {
        let ws = vec![
            Word {
                text: "a".into(),
                start: 0.04,
                end: 0.08,
                join: false,
            },
            Word {
                text: "b".into(),
                start: 0.08,
                end: 0.12,
                join: false,
            },
        ];
        // At 524,288 s (>6 days), f32 addition would collapse 0.04 and 0.08 to .06;
        // f64 addition preserves exact centisecond resolution.
        let json = format_commit_event("commit", &ws, "a b", 524_288.0);
        assert!(json.contains("\"start\":524288.04"), "json: {json}");
        assert!(json.contains("\"end\":524288.08"), "json: {json}");
        assert!(json.contains("\"start\":524288.08"), "json: {json}");
        assert!(json.contains("\"end\":524288.12"), "json: {json}");
    }
}
