//! A tiny JSON reader and writer, just enough for the Wyoming protocol's events (the crate has no dependencies).
//!
//! `parse` reads any valid JSON (objects, arrays, strings with `\uXXXX` escapes including surrogate pairs, numbers,
//! booleans, null); `dump` writes it back, compact, escaping what JSON requires.

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

/// Nesting `parse` accepts (malicious input must not blow the stack).
const MAX_DEPTH: usize = 128;

impl Json {
    /// The value of `key` in an object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// An integer value (a number without a fractional part); None for anything else.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Num(n) if n.fract() == 0.0 && n.abs() < 9.2e18 => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    /// True for an object with no entries (or null / a missing value).
    pub fn is_empty(&self) -> bool {
        match self {
            Json::Null => true,
            Json::Obj(p) => p.is_empty(),
            _ => false,
        }
    }

    /// Merge `other`'s entries on top of this object's (a later key wins); a non-object `other` is ignored.
    pub fn merge(&mut self, other: &Json) {
        if matches!(self, Json::Null) {
            // no data in the header: the blob is the data (as the Python client writes it)
            *self = other.clone();
            return;
        }
        let (Json::Obj(mine), Json::Obj(theirs)) = (self, other) else {
            return;
        };
        for (k, v) in theirs {
            match mine.iter_mut().find(|(ek, _)| ek == k) {
                Some(slot) => slot.1 = v.clone(),
                None => mine.push((k.clone(), v.clone())),
            }
        }
    }

    /// Compact JSON text.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        write_val(&mut s, self);
        s
    }
}

fn write_val(s: &mut String, v: &Json) {
    match v {
        Json::Null => s.push_str("null"),
        Json::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        Json::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 9.2e18 {
                let _ = write!(s, "{}", *n as i64);
            } else {
                let _ = write!(s, "{n}");
            }
        }
        Json::Str(t) => write_str(s, t),
        Json::Arr(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                write_val(s, x);
            }
            s.push(']');
        }
        Json::Obj(pairs) => {
            s.push('{');
            for (i, (k, x)) in pairs.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                write_str(s, k);
                s.push(':');
                write_val(s, x);
            }
            s.push('}');
        }
    }
}

/// A JSON string, quoted and escaped (`"` `\` and the control characters; other UTF-8 goes through as it is).
pub fn write_str(s: &mut String, t: &str) {
    s.push('"');
    for c in t.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{8}' => s.push_str("\\b"),
            '\u{c}' => s.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

// ---------------------------------------------------------------- parsing

struct P<'a> {
    c: &'a [char],
    i: usize,
}

/// Parse one JSON value.
pub fn parse(text: &str) -> Result<Json, String> {
    let c: Vec<char> = text.chars().collect();
    let mut p = P { c: &c, i: 0 };
    p.ws();
    let v = p.val(0)?;
    p.ws();
    if p.i != p.c.len() {
        return Err("trailing characters".into());
    }
    Ok(v)
}

impl<'a> P<'a> {
    fn peek(&self) -> Option<char> {
        self.c.get(self.i).copied()
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: char) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected {c:?} at {}", self.i))
        }
    }

    fn val(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err("too deep".into());
        }
        match self.peek() {
            Some('{') => self.obj(depth),
            Some('[') => self.arr(depth),
            Some('"') => Ok(Json::Str(self.str()?)),
            Some('t') => self.lit("true", Json::Bool(true)),
            Some('f') => self.lit("false", Json::Bool(false)),
            Some('n') => self.lit("null", Json::Null),
            Some(_) => self.num(),
            None => Err("unexpected end".into()),
        }
    }

    fn lit(&mut self, word: &str, v: Json) -> Result<Json, String> {
        let wc: Vec<char> = word.chars().collect();
        if self.i + wc.len() <= self.c.len() && self.c[self.i..self.i + wc.len()] == wc[..] {
            self.i += wc.len();
            return Ok(v);
        }
        Err(format!("bad literal at {}", self.i))
    }

    fn num(&mut self) -> Result<Json, String> {
        let s = self.i;
        if matches!(self.peek(), Some('-' | '+')) {
            self.i += 1;
        }
        let mut digits = 0;
        let leading_zero = self.peek() == Some('0');
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.i += 1;
                digits += 1;
            } else {
                break;
            }
        }
        if leading_zero && digits > 1 {
            return Err(format!("leading zero in number at {s}"));
        }
        if !matches!(self.peek(), Some('.') | Some('e') | Some('E')) && digits > 0 {
            // plain integer
            let t: String = self.c[s..self.i].iter().collect();
            return Ok(Json::Num(t.parse::<f64>().map_err(|e| e.to_string())?));
        }
        if matches!(self.peek(), Some('.')) {
            self.i += 1;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some('e') | Some('E')) {
            self.i += 1;
            if matches!(self.peek(), Some('-' | '+')) {
                self.i += 1;
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let t: String = self.c[s..self.i].iter().collect();
        Ok(Json::Num(t.parse::<f64>().map_err(|e| e.to_string())?))
    }

    fn str(&mut self) -> Result<String, String> {
        self.eat('"')?;
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err("unterminated string".into());
            };
            self.i += 1;
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let Some(e) = self.peek() else {
                        return Err("unterminated escape".into());
                    };
                    self.i += 1;
                    match e {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let c1 = self.hex4()?;
                            if (0xD800..0xDC00).contains(&c1) {
                                // high surrogate: expect a low one
                                if self.peek() == Some('\\') {
                                    self.i += 1;
                                    if self.peek() == Some('u') {
                                        self.i += 1;
                                        let c2 = self.hex4()?;
                                        if (0xDC00..0xE000).contains(&c2) {
                                            let ch = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                                            out.push(char::from_u32(ch).unwrap_or('\u{fffd}'));
                                            continue;
                                        }
                                    }
                                }
                                out.push('\u{fffd}');
                            } else {
                                out.push(char::from_u32(c1).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => return Err("bad escape".into()),
                    }
                }
                c if (c as u32) < 0x20 => return Err("control character in string".into()),
                c => out.push(c),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.c.len() {
            return Err("bad \\u escape".into());
        }
        let mut v = 0u32;
        for _ in 0..4 {
            let c = self.c[self.i];
            self.i += 1;
            v = v * 16 + c.to_digit(16).ok_or_else(|| "bad \\u escape".to_string())?;
        }
        Ok(v)
    }

    fn arr(&mut self, depth: usize) -> Result<Json, String> {
        self.eat('[')?;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(']') {
            self.i += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            self.ws();
            out.push(self.val(depth + 1)?);
            self.ws();
            match self.peek() {
                Some(',') => self.i += 1,
                Some(']') => {
                    self.i += 1;
                    return Ok(Json::Arr(out));
                }
                _ => return Err("expected , or ]".into()),
            }
        }
    }

    fn obj(&mut self, depth: usize) -> Result<Json, String> {
        self.eat('{')?;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some('}') {
            self.i += 1;
            return Ok(Json::Obj(out));
        }
        loop {
            self.ws();
            let k = self.str()?;
            self.ws();
            self.eat(':')?;
            self.ws();
            let v = self.val(depth + 1)?;
            out.push((k, v));
            self.ws();
            match self.peek() {
                Some(',') => self.i += 1,
                Some('}') => {
                    self.i += 1;
                    return Ok(Json::Obj(out));
                }
                _ => return Err("expected , or }".into()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_dump() {
        let cases = [
            r#"{"type":"ping","data":{"text":null}}"#,
            r#"{"a":[1,2.5,-3,0.0,true,false,null]}"#,
            r#"{"s":"he said \"hi\"\n\t\u0041\u00e9"}"#,
            r#"  42  "#,
            r#"[[]]"#,
        ];
        for c in &cases[..3] {
            let v = parse(c).unwrap_or_else(|e| panic!("{c}: {e}"));
            let back = parse(&v.dump()).unwrap();
            assert_eq!(v, back, "{}", v.dump());
        }
        assert_eq!(parse(cases[3]).unwrap(), Json::Num(42.0));
        assert_eq!(parse(cases[4]).unwrap(), Json::Arr(vec![Json::Arr(vec![])]));
    }

    #[test]
    fn surrogates() {
        // U+1F600 = \uD83D\uDE00
        let v = parse(r#""\uD83D\uDE00""#).unwrap();
        assert_eq!(v.as_str(), Some("\u{1F600}"));
        // lone high surrogate -> replacement char, not a panic
        let v = parse(r#""\uD83D""#).unwrap();
        assert_eq!(v.as_str(), Some("\u{FFFD}"));
    }

    #[test]
    fn merges() {
        let mut a = parse(r#"{"x":1,"y":2}"#).unwrap();
        let b = parse(r#"{"y":"now","z":true}"#).unwrap();
        a.merge(&b);
        assert_eq!(a.get("x").unwrap().as_i64(), Some(1));
        assert_eq!(a.get("y").unwrap().as_str(), Some("now"));
        assert_eq!(a.get("z").unwrap(), &Json::Bool(true));
    }

    #[test]
    fn rejects_garbage() {
        for bad in ["", "{", "{'a':1}", "[1,]", "{\"a\":1} x", "01", "\"\\q\"", "\"x\",", "tru"] {
            assert!(parse(bad).is_err(), "{bad:?} should not parse");
        }
    }

    #[test]
    fn deep_nesting_is_bounded() {
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert!(parse(&deep).is_err());
    }
}
