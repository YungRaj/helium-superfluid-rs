//! Minimal zero-dependency JSON parser for Safetensors headers and HuggingFace config.json.

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(HashMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_obj()?.get(key)
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let bytes = input.as_bytes();
    let (val, _) = parse_val(bytes, 0)?;
    Ok(val)
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

fn parse_str(b: &[u8], mut i: usize) -> Result<(String, usize), String> {
    if b.get(i) != Some(&b'"') {
        return Err("Expected '\"'".into());
    }
    i += 1;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return Ok((out, i + 1));
        }
        if c == b'\\' {
            i += 1;
            if i >= b.len() {
                return Err("Unterminated escape".into());
            }
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if i + 4 >= b.len() {
                        return Err("Invalid unicode escape".into());
                    }
                    let hex = std::str::from_utf8(&b[i + 1..i + 5]).map_err(|e| e.to_string())?;
                    let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let start = i;
            while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                i += 1;
            }
            out.push_str(std::str::from_utf8(&b[start..i]).map_err(|e| e.to_string())?);
        }
    }
    Err("Unterminated string".into())
}

fn parse_val(b: &[u8], mut i: usize) -> Result<(JsonValue, usize), String> {
    i = skip_ws(b, i);
    if i >= b.len() {
        return Err("Unexpected EOF".into());
    }
    match b[i] {
        b'{' => {
            i += 1;
            let mut map = HashMap::new();
            i = skip_ws(b, i);
            if b.get(i) == Some(&b'}') {
                return Ok((JsonValue::Object(map), i + 1));
            }
            loop {
                i = skip_ws(b, i);
                let (k, next_i) = parse_str(b, i)?;
                i = skip_ws(b, next_i);
                if b.get(i) != Some(&b':') {
                    return Err("Expected ':'".into());
                }
                let (v, next_i2) = parse_val(b, i + 1)?;
                map.insert(k, v);
                i = skip_ws(b, next_i2);
                match b.get(i) {
                    Some(&b',') => i += 1,
                    Some(&b'}') => return Ok((JsonValue::Object(map), i + 1)),
                    _ => return Err("Expected ',' or '}'".into()),
                }
            }
        }
        b'[' => {
            i += 1;
            let mut arr = Vec::new();
            i = skip_ws(b, i);
            if b.get(i) == Some(&b']') {
                return Ok((JsonValue::Array(arr), i + 1));
            }
            loop {
                let (v, next_i) = parse_val(b, i)?;
                arr.push(v);
                i = skip_ws(b, next_i);
                match b.get(i) {
                    Some(&b',') => i += 1,
                    Some(&b']') => return Ok((JsonValue::Array(arr), i + 1)),
                    _ => return Err("Expected ',' or ']'".into()),
                }
            }
        }
        b'"' => {
            let (s, next_i) = parse_str(b, i)?;
            Ok((JsonValue::Str(s), next_i))
        }
        b't' if b[i..].starts_with(b"true") => Ok((JsonValue::Bool(true), i + 4)),
        b'f' if b[i..].starts_with(b"false") => Ok((JsonValue::Bool(false), i + 5)),
        b'n' if b[i..].starts_with(b"null") => Ok((JsonValue::Null, i + 4)),
        _ => {
            let start = i;
            while i < b.len() && matches!(b[i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
                i += 1;
            }
            let num_s = std::str::from_utf8(&b[start..i]).map_err(|e| e.to_string())?;
            let n: f64 = num_s.parse().map_err(|e| format!("Invalid number '{num_s}': {e}"))?;
            Ok((JsonValue::Number(n), i))
        }
    }
}
