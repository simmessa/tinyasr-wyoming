//! The Wyoming wire format: one event is a JSONL header line, then (optionally) exactly `data_length` bytes of a
//! JSON object merged on top of the header's `data`, then (optionally) exactly `payload_length` bytes of binary
//! payload (raw PCM for `audio-chunk`). See the protocol README of rhasspy/wyoming.

use crate::json::{Json, parse, write_str};
use std::fmt::Write as _;
use std::io::{BufRead, Write};

/// The protocol version this server speaks (reported in every event's `version` field).
pub const PROTOCOL_VERSION: &str = "1.12.0";

/// Guards against a broken or hostile peer: no header line, data blob or payload may exceed these.
const MAX_LINE: usize = 1 << 20;
const MAX_DATA: usize = 16 << 20;
const MAX_PAYLOAD: usize = 64 << 20;

/// One received event.
pub struct Event {
    pub ty: String,
    pub data: Json,
    pub payload: Vec<u8>,
}

impl Event {
    /// A string field of `data`.
    pub fn str(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(Json::as_str)
    }

    /// An integer field of `data`.
    pub fn int(&self, key: &str) -> Option<i64> {
        self.data.get(key).and_then(Json::as_i64)
    }

    /// A string array field of `data`.
    pub fn strs(&self, key: &str) -> Vec<String> {
        self.data
            .get(key)
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(Json::as_str).map(str::to_string).collect())
            .unwrap_or_default()
    }
}

/// Read the next event; None on end of stream or a malformed frame (the connection is then done).
pub fn read_event<R: BufRead>(r: &mut R) -> Option<Event> {
    let mut line = Vec::new();
    match r.read_until(b'\n', &mut line) {
        Ok(0) => return None, // end of stream
        Ok(_) => {}
        Err(_) => return None,
    }
    if line.len() > MAX_LINE {
        return None;
    }
    let Ok(line) = std::str::from_utf8(&line) else {
        return None;
    };
    let hdr = parse(line.trim_end()).ok()?;
    let ty = hdr.get("type").and_then(Json::as_str)?.to_string();
    let mut data = hdr.get("data").cloned().unwrap_or(Json::Null);

    let data_length = hdr.get("data_length").and_then(Json::as_i64).unwrap_or(0);
    if data_length > 0 {
        if data_length > MAX_DATA as i64 {
            return None;
        }
        let mut buf = vec![0u8; data_length as usize];
        r.read_exact(&mut buf).ok()?;
        let extra = parse(std::str::from_utf8(&buf).ok()?).ok()?;
        data.merge(&extra);
    }

    let payload_length = hdr.get("payload_length").and_then(Json::as_i64).unwrap_or(0);
    let mut payload = Vec::new();
    if payload_length > 0 {
        if payload_length > MAX_PAYLOAD as i64 {
            return None;
        }
        payload = vec![0u8; payload_length as usize];
        r.read_exact(&mut payload).ok()?;
    }

    Some(Event { ty, data, payload })
}

/// Write one event: the header line, then the data JSON (if any), then the payload (if any).
///
/// `data`: the event's data object (None or empty: no `data_length` section, as the Python client writes it).
pub fn send<W: Write>(w: &mut W, ty: &str, data: Option<&Json>, payload: &[u8]) -> std::io::Result<()> {
    let data_bytes: Option<Vec<u8>> = match data {
        Some(d) if !d.is_empty() => Some(d.dump().into_bytes()),
        _ => None,
    };
    let mut h = String::with_capacity(96 + data_bytes.as_ref().map_or(0, |b| b.len()));
    h.push_str("{\"type\":");
    write_str(&mut h, ty);
    if let Some(b) = &data_bytes {
        let _ = write!(h, ",\"data_length\":{}", b.len());
    }
    if !payload.is_empty() {
        let _ = write!(h, ",\"payload_length\":{}", payload.len());
    }
    let _ = write!(h, ",\"version\":");
    write_str(&mut h, PROTOCOL_VERSION);
    h.push_str("}\n");
    w.write_all(h.as_bytes())?;
    if let Some(b) = &data_bytes {
        w.write_all(b)?;
    }
    if !payload.is_empty() {
        w.write_all(payload)?;
    }
    w.flush()
}

/// `send` with a data object built from `(key, Json)` pairs.
pub fn send_kv<W: Write>(w: &mut W, ty: &str, pairs: Vec<(&str, Json)>) -> std::io::Result<()> {
    let data = Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
    send(w, ty, Some(&data), &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufReader;

    #[test]
    fn round_trip() {
        let mut buf: Vec<u8> = Vec::new();
        // plain data event
        send_kv(
            &mut buf,
            "transcript",
            vec![
                ("text", Json::Str("hello wörld\n".into())),
                ("language", Json::Str("en".into())),
            ],
        )
        .unwrap();
        // event with a binary payload
        send(&mut buf, "audio-chunk", Some(&Json::Obj(vec![("rate".into(), Json::Num(16000.0))])), &[1, 2, 3, 4])
            .unwrap();
        // event with no data at all
        send(&mut buf, "transcript-stop", None, &[]).unwrap();
        // header with an inline data object plus a data blob merged over it
        buf.extend_from_slice(br#"{"type":"transcribe","data":{"a":1},"data_length":13}"#);
        buf.extend_from_slice(b"\n");
        buf.extend_from_slice(br#"{"b":2,"a":3}"#);

        let mut r = BufReader::new(buf.as_slice());
        let e = read_event(&mut r).unwrap();
        assert_eq!(e.ty, "transcript");
        assert_eq!(e.str("text"), Some("hello wörld\n"));
        assert_eq!(e.str("language"), Some("en"));

        let e = read_event(&mut r).unwrap();
        assert_eq!(e.ty, "audio-chunk");
        assert_eq!(e.payload, vec![1, 2, 3, 4]);
        assert_eq!(e.int("rate"), Some(16000));

        let e = read_event(&mut r).unwrap();
        assert_eq!(e.ty, "transcript-stop");
        assert!(e.data.is_empty());

        let e = read_event(&mut r).unwrap();
        assert_eq!(e.ty, "transcribe");
        assert_eq!(e.int("a"), Some(3)); // the blob wins over the inline data
        assert_eq!(e.int("b"), Some(2));
        assert!(read_event(&mut r).is_none());
    }

    #[test]
    fn truncated_and_garbage_end_the_stream() {
        let mut buf: Vec<u8> = Vec::new();
        send(&mut buf, "ping", Some(&Json::Obj(vec![("text".into(), Json::Null)])), &[]).unwrap();
        // cut the data blob short: the next read must fail, not hang or panic
        buf.truncate(buf.len() - 1);
        let mut r = BufReader::new(buf.as_slice());
        assert!(read_event(&mut r).is_none());
        let mut r = BufReader::new(&b"not json\n"[..]);
        assert!(read_event(&mut r).is_none());
        // a header promising a payload that never comes
        let mut r = BufReader::new(&b"{\"type\":\"audio-chunk\",\"payload_length\":9}\n123"[..]);
        assert!(read_event(&mut r).is_none());
    }
}

