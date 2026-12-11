//! OpenAI `response_format` (`json_object` & `json_schema`) parsing, validation,
//! and incremental constrained decoding state machine for Helium Superfluid.
//!
//! Zero external dependencies (`std` + `helium_core::json` only).

use crate::json_escape;
use helium_core::json::{parse_json, JsonValue};
use std::collections::BTreeMap;

/// Supported JSON Schema primitive/container types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaType {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Array,
    Object,
    /// Union of multiple allowed types (e.g. `["string", "null"]`).
    Union(Vec<SchemaType>),
}

/// Owned, comparable JSON constant used for `enum` validation.
#[derive(Clone, Debug, PartialEq)]
pub enum SchemaConst {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<SchemaConst>),
    Object(BTreeMap<String, SchemaConst>),
}

impl SchemaConst {
    pub fn from_json(v: &JsonValue) -> Self {
        match v {
            JsonValue::Null => Self::Null,
            JsonValue::Bool(b) => Self::Bool(*b),
            JsonValue::Number(n) => Self::Number(*n),
            JsonValue::Str(s) => Self::Str(s.clone()),
            JsonValue::Array(arr) => Self::Array(arr.iter().map(Self::from_json).collect()),
            JsonValue::Object(map) => {
                let mut out = BTreeMap::new();
                for (k, val) in map {
                    out.insert(k.clone(), Self::from_json(val));
                }
                Self::Object(out)
            }
        }
    }

    pub fn to_compact_json(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Bool(b) => if *b { "true" } else { "false" }.into(),
            Self::Number(n) => {
                if !n.is_finite() {
                    "null".into()
                } else if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Self::Str(s) => format!("\"{}\"", json_escape(s)),
            Self::Array(arr) => {
                let items: Vec<String> = arr.iter().map(Self::to_compact_json).collect();
                format!("[{}]", items.join(","))
            }
            Self::Object(map) => {
                let pairs: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", json_escape(k), v.to_compact_json()))
                    .collect();
                format!("{{{}}}", pairs.join(","))
            }
        }
    }

    fn matches_json(&self, v: &JsonValue) -> bool {
        match (self, v) {
            (Self::Null, JsonValue::Null) => true,
            (Self::Bool(a), JsonValue::Bool(b)) => a == b,
            (Self::Number(a), JsonValue::Number(b)) => (a - b).abs() <= 1e-12 || a == b,
            (Self::Str(a), JsonValue::Str(b)) => a == b,
            (Self::Array(a), JsonValue::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.matches_json(y))
            }
            (Self::Object(a), JsonValue::Object(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, x)| b.get(k).is_some_and(|y| x.matches_json(y)))
            }
            _ => false,
        }
    }
}

/// Parsed subset of JSON Schema Draft-7 / OpenAI Structured Outputs schema.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonSchema {
    pub schema_type: SchemaType,
    pub properties: BTreeMap<String, JsonSchema>,
    pub required: Vec<String>,
    pub additional_properties: bool,
    pub items: Option<Box<JsonSchema>>,
    pub enum_values: Option<Vec<SchemaConst>>,
    pub description: Option<String>,
}

impl Default for JsonSchema {
    fn default() -> Self {
        Self::any()
    }
}

impl JsonSchema {
    /// Unrestricted schema accepting any valid JSON value.
    pub fn any() -> Self {
        Self {
            schema_type: SchemaType::Any,
            properties: BTreeMap::new(),
            required: Vec::new(),
            additional_properties: true,
            items: None,
            enum_values: None,
            description: None,
        }
    }

    /// Schema accepting any JSON object (`{"type": "object"}`).
    pub fn any_object() -> Self {
        Self {
            schema_type: SchemaType::Object,
            ..Self::any()
        }
    }

    fn parse_type_name(s: &str) -> Result<SchemaType, String> {
        match s {
            "null" => Ok(SchemaType::Null),
            "boolean" => Ok(SchemaType::Boolean),
            "integer" => Ok(SchemaType::Integer),
            "number" => Ok(SchemaType::Number),
            "string" => Ok(SchemaType::String),
            "array" => Ok(SchemaType::Array),
            "object" => Ok(SchemaType::Object),
            other => Err(format!("unsupported JSON schema type '{other}'")),
        }
    }

    /// Parse a `JsonSchema` from a [`JsonValue`] object.
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let obj = v.as_obj().ok_or("JSON schema must be an object")?;

        let schema_type = match obj.get("type") {
            Some(JsonValue::Str(s)) => Self::parse_type_name(s)?,
            Some(JsonValue::Array(arr)) => {
                let mut types = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or("schema 'type' array elements must be strings")?;
                    types.push(Self::parse_type_name(s)?);
                }
                if types.is_empty() {
                    SchemaType::Any
                } else if types.len() == 1 {
                    types.pop().unwrap()
                } else {
                    SchemaType::Union(types)
                }
            }
            Some(_) => return Err("schema 'type' must be a string or array of strings".into()),
            None => {
                if obj.contains_key("properties") {
                    SchemaType::Object
                } else if obj.contains_key("items") {
                    SchemaType::Array
                } else {
                    SchemaType::Any
                }
            }
        };

        let mut properties = BTreeMap::new();
        if let Some(props_val) = obj.get("properties") {
            let props_obj = props_val
                .as_obj()
                .ok_or("schema 'properties' must be an object")?;
            for (k, prop_schema) in props_obj {
                properties.insert(k.clone(), Self::from_json(prop_schema)?);
            }
        }

        let mut required = Vec::new();
        if let Some(req_val) = obj.get("required") {
            let req_arr = req_val
                .as_arr()
                .ok_or("schema 'required' must be an array")?;
            for item in req_arr {
                let key = item
                    .as_str()
                    .ok_or("schema 'required' entries must be strings")?;
                required.push(key.to_string());
            }
        }

        let additional_properties = match obj.get("additionalProperties") {
            Some(JsonValue::Bool(b)) => *b,
            Some(JsonValue::Object(_)) => true,
            Some(_) => return Err("schema 'additionalProperties' must be a boolean or object".into()),
            None => true,
        };

        let items = match obj.get("items") {
            Some(item_val) => Some(Box::new(Self::from_json(item_val)?)),
            None => None,
        };

        let enum_values = match obj.get("enum") {
            Some(enum_val) => {
                let arr = enum_val.as_arr().ok_or("schema 'enum' must be an array")?;
                if arr.is_empty() {
                    return Err("schema 'enum' must not be empty".into());
                }
                Some(arr.iter().map(SchemaConst::from_json).collect())
            }
            None => None,
        };

        let description = obj
            .get("description")
            .and_then(JsonValue::as_str)
            .map(|s| s.to_string());

        Ok(Self {
            schema_type,
            properties,
            required,
            additional_properties,
            items,
            enum_values,
            description,
        })
    }

    /// Serialize this schema back into compact deterministic JSON (for prompt guidance).
    pub fn to_compact_json(&self) -> String {
        let mut fields = Vec::new();
        match &self.schema_type {
            SchemaType::Any => {}
            SchemaType::Null => fields.push("\"type\":\"null\"".to_string()),
            SchemaType::Boolean => fields.push("\"type\":\"boolean\"".to_string()),
            SchemaType::Integer => fields.push("\"type\":\"integer\"".to_string()),
            SchemaType::Number => fields.push("\"type\":\"number\"".to_string()),
            SchemaType::String => fields.push("\"type\":\"string\"".to_string()),
            SchemaType::Array => fields.push("\"type\":\"array\"".to_string()),
            SchemaType::Object => fields.push("\"type\":\"object\"".to_string()),
            SchemaType::Union(ts) => {
                let names: Vec<&str> = ts
                    .iter()
                    .filter_map(|t| match t {
                        SchemaType::Null => Some("\"null\""),
                        SchemaType::Boolean => Some("\"boolean\""),
                        SchemaType::Integer => Some("\"integer\""),
                        SchemaType::Number => Some("\"number\""),
                        SchemaType::String => Some("\"string\""),
                        SchemaType::Array => Some("\"array\""),
                        SchemaType::Object => Some("\"object\""),
                        _ => None,
                    })
                    .collect();
                fields.push(format!("\"type\":[{}]", names.join(",")));
            }
        }
        if !self.properties.is_empty() {
            let props: Vec<String> = self
                .properties
                .iter()
                .map(|(k, v)| format!("\"{}\":{}", json_escape(k), v.to_compact_json()))
                .collect();
            fields.push(format!("\"properties\":{{{}}}", props.join(",")));
        }
        if !self.required.is_empty() {
            let reqs: Vec<String> = self
                .required
                .iter()
                .map(|k| format!("\"{}\"", json_escape(k)))
                .collect();
            fields.push(format!("\"required\":[{}]", reqs.join(",")));
        }
        if !self.additional_properties {
            fields.push("\"additionalProperties\":false".to_string());
        }
        if let Some(ref item) = self.items {
            fields.push(format!("\"items\":{}", item.to_compact_json()));
        }
        if let Some(ref enums) = self.enum_values {
            let vals: Vec<String> = enums.iter().map(SchemaConst::to_compact_json).collect();
            fields.push(format!("\"enum\":[{}]", vals.join(",")));
        }
        format!("{{{}}}", fields.join(","))
    }

    fn allows_type(&self, target: &SchemaType) -> bool {
        if let Some(ref enums) = self.enum_values {
            let any_enum_matches = enums.iter().any(|c| match (c, target) {
                (SchemaConst::Null, SchemaType::Null) => true,
                (SchemaConst::Bool(_), SchemaType::Boolean) => true,
                (SchemaConst::Number(n), SchemaType::Integer) => n.is_finite() && n.fract() == 0.0,
                (SchemaConst::Number(_), SchemaType::Number) => true,
                (SchemaConst::Str(_), SchemaType::String) => true,
                (SchemaConst::Array(_), SchemaType::Array) => true,
                (SchemaConst::Object(_), SchemaType::Object) => true,
                _ => false,
            });
            if !any_enum_matches {
                return false;
            }
        }
        match &self.schema_type {
            SchemaType::Any => true,
            SchemaType::Union(ts) => ts.iter().any(|t| t == target || (t == &SchemaType::Number && target == &SchemaType::Integer)),
            SchemaType::Number if target == &SchemaType::Integer => true,
            other => other == target,
        }
    }

    fn is_integer_only(&self) -> bool {
        match &self.schema_type {
            SchemaType::Integer => true,
            SchemaType::Union(ts) => {
                ts.contains(&SchemaType::Integer) && !ts.contains(&SchemaType::Number)
            }
            _ => false,
        }
    }
}

/// OpenAI `response_format` request parameter.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ResponseFormat {
    /// Unconstrained plain text (default).
    #[default]
    Text,
    /// Forces a valid JSON object (`{"type": "json_object"}`).
    JsonObject,
    /// Forces JSON conforming to a schema (`{"type": "json_schema", "json_schema": {...}}`).
    JsonSchema {
        name: String,
        schema: JsonSchema,
        strict: bool,
    },
}

impl ResponseFormat {
    /// Parse an OpenAI `response_format` JSON object.
    pub fn parse(v: &JsonValue) -> Result<Self, String> {
        let obj = v.as_obj().ok_or("response_format must be an object")?;
        let ty = obj
            .get("type")
            .and_then(JsonValue::as_str)
            .ok_or("response_format missing string 'type'")?;
        match ty {
            "text" => Ok(Self::Text),
            "json_object" => Ok(Self::JsonObject),
            "json_schema" => {
                let js = obj
                    .get("json_schema")
                    .ok_or("response_format type 'json_schema' missing 'json_schema' object")?;
                let name = js
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("response")
                    .to_string();
                let strict = js
                    .get("strict")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                let schema_val = js
                    .get("schema")
                    .ok_or("response_format.json_schema missing 'schema'")?;
                let schema = JsonSchema::from_json(schema_val)?;
                Ok(Self::JsonSchema {
                    name,
                    schema,
                    strict,
                })
            }
            other => Err(format!("unsupported response_format type '{other}'")),
        }
    }

    /// Return optional system-prompt guidance instructing the model to emit matching JSON.
    pub fn prompt_guidance(&self) -> Option<String> {
        match self {
            Self::Text => None,
            Self::JsonObject => Some(
                "Respond ONLY with a valid JSON object. Do not include markdown fences or extra text."
                    .to_string(),
            ),
            Self::JsonSchema { name, schema, .. } => Some(format!(
                "Respond ONLY with valid JSON matching schema '{name}': {}. Do not include markdown fences or extra text.",
                schema.to_compact_json()
            )),
        }
    }
}

/// Validate a complete JSON string against a [`JsonSchema`].
pub fn validate_json_against_schema(json: &str, schema: &JsonSchema) -> Result<(), String> {
    let trimmed = json.trim();
    if trimmed.is_empty() {
        return Err("empty JSON input".into());
    }
    // Verify the entire string is a single complete JSON value (no trailing garbage).
    let mut syntax_check = JsonConstraint::new(JsonSchema::any());
    if !syntax_check.advance_checked(trimmed) || !syntax_check.is_complete() {
        return Err("invalid or incomplete JSON syntax".into());
    }
    let val = parse_json(trimmed)?;
    validate_value(&val, schema, "$")
}

fn validate_value(val: &JsonValue, schema: &JsonSchema, path: &str) -> Result<(), String> {
    if let Some(ref enums) = schema.enum_values {
        if !enums.iter().any(|c| c.matches_json(val)) {
            return Err(format!("{path}: value does not match any allowed enum entry"));
        }
    }
    validate_type(val, &schema.schema_type, schema, path)
}

fn validate_type(
    val: &JsonValue,
    ty: &SchemaType,
    schema: &JsonSchema,
    path: &str,
) -> Result<(), String> {
    match ty {
        SchemaType::Any => Ok(()),
        SchemaType::Null => match val {
            JsonValue::Null => Ok(()),
            _ => Err(format!("{path}: expected null")),
        },
        SchemaType::Boolean => match val {
            JsonValue::Bool(_) => Ok(()),
            _ => Err(format!("{path}: expected boolean")),
        },
        SchemaType::Integer => match val {
            JsonValue::Number(n) if n.is_finite() && n.fract() == 0.0 => Ok(()),
            _ => Err(format!("{path}: expected integer")),
        },
        SchemaType::Number => match val {
            JsonValue::Number(n) if n.is_finite() => Ok(()),
            _ => Err(format!("{path}: expected number")),
        },
        SchemaType::String => match val {
            JsonValue::Str(_) => Ok(()),
            _ => Err(format!("{path}: expected string")),
        },
        SchemaType::Array => {
            let arr = val.as_arr().ok_or_else(|| format!("{path}: expected array"))?;
            if let Some(ref item_schema) = schema.items {
                for (i, item) in arr.iter().enumerate() {
                    validate_value(item, item_schema, &format!("{path}[{i}]"))?;
                }
            }
            Ok(())
        }
        SchemaType::Object => {
            let map = val.as_obj().ok_or_else(|| format!("{path}: expected object"))?;
            for req in &schema.required {
                if !map.contains_key(req) {
                    return Err(format!("{path}: missing required property '{req}'"));
                }
            }
            for (k, v) in map {
                if let Some(prop_schema) = schema.properties.get(k) {
                    validate_value(v, prop_schema, &format!("{path}.{k}"))?;
                } else if !schema.additional_properties {
                    return Err(format!("{path}: additional property '{k}' is not allowed"));
                }
            }
            Ok(())
        }
        SchemaType::Union(types) => {
            let mut last_err = String::new();
            for candidate in types {
                match validate_type(val, candidate, schema, path) {
                    Ok(()) => return Ok(()),
                    Err(e) => last_err = e,
                }
            }
            Err(format!("{path}: value did not match any union type ({last_err})"))
        }
    }
}

// ============================================================================
// Incremental JSON + JSON-Schema Constrained Decoding State Machine
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumPhase {
    fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjStage {
    Start,
    AfterKey,
    InValue,
    AfterValue,
    AfterComma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrStage {
    Start,
    InValue,
    AfterValue,
    AfterComma,
}

#[derive(Clone, Debug)]
enum Frame {
    Object {
        schema: JsonSchema,
        seen_keys: Vec<String>,
        stage: ObjStage,
        current_key: Option<String>,
    },
    Array {
        item_schema: JsonSchema,
        stage: ArrStage,
    },
}

#[derive(Clone, Debug)]
enum ValueState {
    ExpectValue,
    InString {
        is_key: bool,
        escaped: bool,
        unicode_hex_left: u8,
        buf: String,
    },
    InNumber {
        integer_only: bool,
        phase: NumPhase,
        buf: String,
    },
    InLiteral {
        target: &'static str,
        matched: usize,
    },
    AfterValue,
}

/// Pure-Rust incremental JSON / JSON-Schema constraint state machine.
///
/// Tracks JSON syntax and schema structure (types, object keys, required properties,
/// `additionalProperties`, array `items`, nested objects, and `enum` values) across
/// arbitrary multi-character BPE token boundaries.
#[derive(Clone, Debug)]
pub struct JsonConstraint {
    root_schema: JsonSchema,
    frames: Vec<Frame>,
    state: ValueState,
    ws_run: usize,
    failed: bool,
}

impl JsonConstraint {
    /// Create a new constraint enforcing `schema`.
    pub fn new(schema: JsonSchema) -> Self {
        Self {
            root_schema: schema,
            frames: Vec::new(),
            state: ValueState::ExpectValue,
            ws_run: 0,
            failed: false,
        }
    }

    /// Create a constraint from a [`ResponseFormat`], returning `None` for [`ResponseFormat::Text`].
    pub fn from_response_format(fmt: &ResponseFormat) -> Option<Self> {
        match fmt {
            ResponseFormat::Text => None,
            ResponseFormat::JsonObject => Some(Self::new(JsonSchema::any_object())),
            ResponseFormat::JsonSchema { schema, .. } => Some(Self::new(schema.clone())),
        }
    }

    /// Returns `true` if the accumulated text so far forms a complete, schema-valid JSON document.
    pub fn is_complete(&self) -> bool {
        if self.failed || !self.frames.is_empty() {
            return false;
        }
        match &self.state {
            ValueState::AfterValue => true,
            ValueState::InNumber { phase, buf, .. } => {
                phase.is_terminal() && self.check_number_enum(buf)
            }
            _ => false,
        }
    }

    /// Returns `true` if a complete delimited root value (object, array, string, bool, null) has finished
    /// and no further JSON tokens can follow.
    pub fn is_finished_delimited(&self) -> bool {
        !self.failed && self.frames.is_empty() && matches!(self.state, ValueState::AfterValue)
    }

    /// Advance the state machine by the decoded text of a sampled token.
    pub fn advance(&mut self, token_text: &str) {
        if !self.advance_checked(token_text) {
            self.failed = true;
        }
    }

    /// Try advancing by `token_text`; returns `false` if any character violates JSON or schema rules.
    pub fn advance_checked(&mut self, token_text: &str) -> bool {
        if self.failed {
            return false;
        }
        for ch in token_text.chars() {
            if !self.push_char(ch) {
                return false;
            }
        }
        true
    }

    /// Check whether appending `token_text` keeps the state valid without mutating `self`.
    pub fn allows_token(&self, token_text: &str) -> bool {
        if self.failed {
            return false;
        }
        if token_text.is_empty() {
            return self.is_complete();
        }
        if is_control_or_eos_token(token_text) {
            return self.is_complete();
        }
        let mut probe = self.clone();
        probe.advance_checked(token_text)
    }

    /// Mask disallowed tokens in `logits` to `-inf`, preserving at least one valid token to prevent deadlocks.
    pub fn mask_logits(&self, vocab: &[String], logits: &mut [f32]) {
        if self.failed {
            return;
        }
        let n = vocab.len().min(logits.len());
        if n == 0 {
            return;
        }
        let (ascii_mask, allow_non_ascii) = self.allowed_first_bytes();
        let complete = self.is_complete();

        let mut allowed = vec![false; n];
        let mut allowed_count = 0usize;

        for i in 0..n {
            if !logits[i].is_finite() {
                continue;
            }
            let tok = &vocab[i];
            let ok = if tok.is_empty() || is_control_or_eos_token(tok) {
                complete
            } else {
                let first = tok.as_bytes()[0];
                let first_ok = if first < 128 {
                    ascii_mask[first as usize]
                } else {
                    allow_non_ascii
                };
                if !first_ok {
                    false
                } else {
                    let mut probe = self.clone();
                    probe.advance_checked(tok)
                }
            };
            if ok {
                allowed[i] = true;
                allowed_count += 1;
            }
        }

        // Only apply mask if at least one token remains valid (prevents sampling deadlocks).
        if allowed_count > 0 {
            for i in 0..n {
                if !allowed[i] {
                    logits[i] = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// Fast O(1) first-byte prefilter used by `mask_logits`.
    fn allowed_first_bytes(&self) -> ([bool; 128], bool) {
        let mut m = [false; 128];
        let mut non_ascii = false;
        match &self.state {
            ValueState::InString {
                escaped,
                unicode_hex_left,
                ..
            } => {
                if *unicode_hex_left > 0 {
                    for b in b'0'..=b'9' {
                        m[b as usize] = true;
                    }
                    for b in b'a'..=b'f' {
                        m[b as usize] = true;
                    }
                    for b in b'A'..=b'F' {
                        m[b as usize] = true;
                    }
                } else if *escaped {
                    for &b in b"\"\\/bfnrtu" {
                        m[b as usize] = true;
                    }
                } else {
                    for b in 0x20u8..128 {
                        m[b as usize] = true;
                    }
                    non_ascii = true;
                }
            }
            ValueState::InLiteral { target, matched } => {
                if let Some(&b) = target.as_bytes().get(*matched) {
                    if b < 128 {
                        m[b as usize] = true;
                    }
                }
            }
            ValueState::InNumber {
                integer_only,
                phase,
                ..
            } => {
                match phase {
                    NumPhase::AfterMinus | NumPhase::AfterDot | NumPhase::AfterExpSign => {
                        for b in b'0'..=b'9' {
                            m[b as usize] = true;
                        }
                    }
                    NumPhase::AfterExp => {
                        m[b'+' as usize] = true;
                        m[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            m[b as usize] = true;
                        }
                    }
                    NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits => {
                        if *phase != NumPhase::Zero {
                            for b in b'0'..=b'9' {
                                m[b as usize] = true;
                            }
                        }
                        if !*integer_only {
                            if matches!(phase, NumPhase::Zero | NumPhase::IntDigits) {
                                m[b'.' as usize] = true;
                            }
                            if matches!(phase, NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits) {
                                m[b'e' as usize] = true;
                                m[b'E' as usize] = true;
                            }
                        }
                        // Delimiters that can terminate a number
                        for &b in b" \t\n\r,}]" {
                            m[b as usize] = true;
                        }
                    }
                }
            }
            ValueState::ExpectValue => {
                if !self.frames.is_empty() && self.ws_run < 4 {
                    for &b in b" \t\n\r" {
                        m[b as usize] = true;
                    }
                }
                if let Some(frame) = self.frames.last() {
                    match frame {
                        Frame::Object { stage: ObjStage::Start, .. } => {
                            m[b'"' as usize] = true;
                            m[b'}' as usize] = true;
                            return (m, false);
                        }
                        Frame::Object { stage: ObjStage::AfterKey, .. } => {
                            m[b':' as usize] = true;
                            return (m, false);
                        }
                        Frame::Object { stage: ObjStage::AfterComma, .. } => {
                            m[b'"' as usize] = true;
                            return (m, false);
                        }
                        Frame::Array { stage: ArrStage::Start, .. } => {
                            m[b']' as usize] = true;
                        }
                        _ => {}
                    }
                }
                let schema = self.current_value_schema();
                if schema.allows_type(&SchemaType::Object) {
                    m[b'{' as usize] = true;
                }
                if schema.allows_type(&SchemaType::Array) {
                    m[b'[' as usize] = true;
                }
                if schema.allows_type(&SchemaType::String) {
                    m[b'"' as usize] = true;
                }
                if schema.allows_type(&SchemaType::Integer) || schema.allows_type(&SchemaType::Number) {
                    m[b'-' as usize] = true;
                    for b in b'0'..=b'9' {
                        m[b as usize] = true;
                    }
                }
                if schema.allows_type(&SchemaType::Boolean) {
                    m[b't' as usize] = true;
                    m[b'f' as usize] = true;
                }
                if schema.allows_type(&SchemaType::Null) {
                    m[b'n' as usize] = true;
                }
            }
            ValueState::AfterValue => {
                if !self.frames.is_empty() && self.ws_run < 4 {
                    for &b in b" \t\n\r" {
                        m[b as usize] = true;
                    }
                }
                if let Some(frame) = self.frames.last() {
                    match frame {
                        Frame::Object { .. } => {
                            m[b',' as usize] = true;
                            m[b'}' as usize] = true;
                        }
                        Frame::Array { .. } => {
                            m[b',' as usize] = true;
                            m[b']' as usize] = true;
                        }
                    }
                }
            }
        }
        (m, non_ascii)
    }

    fn current_value_schema(&self) -> JsonSchema {
        match self.frames.last() {
            None => self.root_schema.clone(),
            Some(Frame::Array { item_schema, .. }) => item_schema.clone(),
            Some(Frame::Object {
                schema,
                current_key,
                ..
            }) => {
                if let Some(k) = current_key {
                    schema
                        .properties
                        .get(k)
                        .cloned()
                        .unwrap_or_else(JsonSchema::any)
                } else {
                    JsonSchema::any()
                }
            }
        }
    }

    fn check_number_enum(&self, buf: &str) -> bool {
        let schema = self.current_value_schema();
        let Some(ref enums) = schema.enum_values else {
            return true;
        };
        let Ok(n) = buf.parse::<f64>() else {
            return false;
        };
        enums
            .iter()
            .any(|c| matches!(c, SchemaConst::Number(x) if (x - n).abs() <= 1e-12 || *x == n))
    }

    fn check_key_prefix(&self, prefix: &str, exact: bool) -> bool {
        let Some(Frame::Object {
            schema, seen_keys, ..
        }) = self.frames.last()
        else {
            return false;
        };
        if exact && seen_keys.iter().any(|k| k == prefix) {
            return false;
        }
        if schema.additional_properties {
            return true;
        }
        schema.properties.keys().any(|k| {
            !seen_keys.iter().any(|s| s == k)
                && if exact {
                    k == prefix
                } else {
                    k.starts_with(prefix)
                }
        })
    }

    fn check_string_value_enum(&self, val: &str, exact: bool) -> bool {
        let schema = self.current_value_schema();
        let Some(ref enums) = schema.enum_values else {
            return true;
        };
        enums.iter().any(|c| match c {
            SchemaConst::Str(s) => {
                if exact {
                    s == val
                } else {
                    s.starts_with(val)
                }
            }
            _ => false,
        })
    }

    fn check_literal_allowed(&self, lit: &'static str) -> bool {
        let schema = self.current_value_schema();
        match lit {
            "true" | "false" => {
                if !schema.allows_type(&SchemaType::Boolean) {
                    return false;
                }
                if let Some(ref enums) = schema.enum_values {
                    let b = lit == "true";
                    return enums.iter().any(|c| matches!(c, SchemaConst::Bool(x) if *x == b));
                }
                true
            }
            "null" => {
                if !schema.allows_type(&SchemaType::Null) {
                    return false;
                }
                if let Some(ref enums) = schema.enum_values {
                    return enums.iter().any(|c| matches!(c, SchemaConst::Null));
                }
                true
            }
            _ => false,
        }
    }

    fn finish_current_value(&mut self) {
        if let Some(frame) = self.frames.last_mut() {
            match frame {
                Frame::Object { stage, .. } => *stage = ObjStage::AfterValue,
                Frame::Array { stage, .. } => *stage = ArrStage::AfterValue,
            }
        }
        self.state = ValueState::AfterValue;
    }

    fn push_char(&mut self, ch: char) -> bool {
        match self.state.clone() {
            ValueState::InString {
                is_key,
                escaped,
                unicode_hex_left,
                mut buf,
            } => {
                if unicode_hex_left > 0 {
                    if ch.is_ascii_hexdigit() {
                        self.state = ValueState::InString {
                            is_key,
                            escaped: false,
                            unicode_hex_left: unicode_hex_left - 1,
                            buf,
                        };
                        return true;
                    }
                    return false;
                }
                if escaped {
                    let decoded = match ch {
                        '"' => Some('"'),
                        '\\' => Some('\\'),
                        '/' => Some('/'),
                        'b' => Some('\x08'),
                        'f' => Some('\x0c'),
                        'n' => Some('\n'),
                        'r' => Some('\r'),
                        't' => Some('\t'),
                        'u' => {
                            self.state = ValueState::InString {
                                is_key,
                                escaped: false,
                                unicode_hex_left: 4,
                                buf,
                            };
                            return true;
                        }
                        _ => None,
                    };
                    let Some(c) = decoded else {
                        return false;
                    };
                    buf.push(c);
                    let ok = if is_key {
                        self.check_key_prefix(&buf, false)
                    } else {
                        self.check_string_value_enum(&buf, false)
                    };
                    if !ok {
                        return false;
                    }
                    self.state = ValueState::InString {
                        is_key,
                        escaped: false,
                        unicode_hex_left: 0,
                        buf,
                    };
                    return true;
                }
                if ch == '"' {
                    if is_key {
                        if !self.check_key_prefix(&buf, true) {
                            return false;
                        }
                        if let Some(Frame::Object {
                            stage,
                            current_key,
                            seen_keys,
                            ..
                        }) = self.frames.last_mut()
                        {
                            seen_keys.push(buf.clone());
                            *current_key = Some(buf);
                            *stage = ObjStage::AfterKey;
                        }
                        self.state = ValueState::ExpectValue;
                    } else {
                        if !self.check_string_value_enum(&buf, true) {
                            return false;
                        }
                        self.finish_current_value();
                    }
                    return true;
                }
                if ch == '\\' {
                    self.state = ValueState::InString {
                        is_key,
                        escaped: true,
                        unicode_hex_left: 0,
                        buf,
                    };
                    return true;
                }
                if (ch as u32) < 0x20 {
                    return false;
                }
                buf.push(ch);
                let ok = if is_key {
                    self.check_key_prefix(&buf, false)
                } else {
                    self.check_string_value_enum(&buf, false)
                };
                if !ok {
                    return false;
                }
                self.state = ValueState::InString {
                    is_key,
                    escaped: false,
                    unicode_hex_left: 0,
                    buf,
                };
                true
            }

            ValueState::InLiteral { target, matched } => {
                let expected = target.as_bytes().get(matched).copied();
                if expected == Some(ch as u8) && ch.is_ascii() {
                    let next = matched + 1;
                    if next == target.len() {
                        self.finish_current_value();
                    } else {
                        self.state = ValueState::InLiteral {
                            target,
                            matched: next,
                        };
                    }
                    true
                } else {
                    false
                }
            }

            ValueState::InNumber {
                integer_only,
                phase,
                mut buf,
            } => {
                let next_phase = match (phase, ch) {
                    (NumPhase::AfterMinus, '0') => Some(NumPhase::Zero),
                    (NumPhase::AfterMinus, '1'..='9') => Some(NumPhase::IntDigits),
                    (NumPhase::IntDigits, '0'..='9') => Some(NumPhase::IntDigits),
                    (NumPhase::Zero | NumPhase::IntDigits, '.') if !integer_only => {
                        Some(NumPhase::AfterDot)
                    }
                    (NumPhase::AfterDot | NumPhase::FracDigits, '0'..='9') => {
                        Some(NumPhase::FracDigits)
                    }
                    (NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits, 'e' | 'E')
                        if !integer_only =>
                    {
                        Some(NumPhase::AfterExp)
                    }
                    (NumPhase::AfterExp, '+' | '-') => Some(NumPhase::AfterExpSign),
                    (NumPhase::AfterExp | NumPhase::AfterExpSign | NumPhase::ExpDigits, '0'..='9') => {
                        Some(NumPhase::ExpDigits)
                    }
                    _ => None,
                };
                if let Some(np) = next_phase {
                    buf.push(ch);
                    self.state = ValueState::InNumber {
                        integer_only,
                        phase: np,
                        buf,
                    };
                    return true;
                }
                // Otherwise, check if the number can terminate here and re-dispatch `ch`.
                if phase.is_terminal() && self.check_number_enum(&buf) {
                    self.finish_current_value();
                    return self.push_char(ch);
                }
                false
            }

            ValueState::ExpectValue => {
                if is_json_ws(ch) {
                    if self.frames.is_empty() || self.ws_run >= 4 {
                        return false;
                    }
                    self.ws_run += 1;
                    return true;
                }
                self.ws_run = 0;
                // Handle container-specific stages before starting a value.
                if let Some(frame) = self.frames.last() {
                    match frame {
                        Frame::Object {
                            schema,
                            seen_keys,
                            stage: ObjStage::Start,
                            ..
                        } => {
                            if ch == '}' {
                                let all_req = schema
                                    .required
                                    .iter()
                                    .all(|r| seen_keys.iter().any(|s| s == r));
                                if !all_req {
                                    return false;
                                }
                                self.frames.pop();
                                self.finish_current_value();
                                return true;
                            }
                            if ch == '"' {
                                let can_have_key =
                                    schema.additional_properties || !schema.properties.is_empty();
                                if !can_have_key {
                                    return false;
                                }
                                self.state = ValueState::InString {
                                    is_key: true,
                                    escaped: false,
                                    unicode_hex_left: 0,
                                    buf: String::new(),
                                };
                                return true;
                            }
                            return false;
                        }
                        Frame::Object {
                            stage: ObjStage::AfterKey,
                            ..
                        } => {
                            if ch == ':' {
                                if let Some(Frame::Object { stage, .. }) = self.frames.last_mut() {
                                    *stage = ObjStage::InValue;
                                }
                                return true;
                            }
                            return false;
                        }
                        Frame::Object {
                            stage: ObjStage::AfterComma,
                            ..
                        } => {
                            if ch == '"' {
                                self.state = ValueState::InString {
                                    is_key: true,
                                    escaped: false,
                                    unicode_hex_left: 0,
                                    buf: String::new(),
                                };
                                return true;
                            }
                            return false;
                        }
                        Frame::Array {
                            stage: ArrStage::Start,
                            ..
                        } => {
                            if ch == ']' {
                                self.frames.pop();
                                self.finish_current_value();
                                return true;
                            }
                            if let Some(Frame::Array { stage, .. }) = self.frames.last_mut() {
                                *stage = ArrStage::InValue;
                            }
                            // Fall through to start element value.
                        }
                        Frame::Array {
                            stage: ArrStage::AfterComma,
                            ..
                        } => {
                            if let Some(Frame::Array { stage, .. }) = self.frames.last_mut() {
                                *stage = ArrStage::InValue;
                            }
                            // Fall through to start element value.
                        }
                        _ => {}
                    }
                }

                // Now start a JSON value constrained by `current_value_schema`.
                let schema = self.current_value_schema();
                match ch {
                    '{' => {
                        if !schema.allows_type(&SchemaType::Object) {
                            return false;
                        }
                        self.frames.push(Frame::Object {
                            schema,
                            seen_keys: Vec::new(),
                            stage: ObjStage::Start,
                            current_key: None,
                        });
                        self.state = ValueState::ExpectValue;
                        true
                    }
                    '[' => {
                        if !schema.allows_type(&SchemaType::Array) {
                            return false;
                        }
                        let item_schema = schema
                            .items
                            .as_deref()
                            .cloned()
                            .unwrap_or_else(JsonSchema::any);
                        self.frames.push(Frame::Array {
                            item_schema,
                            stage: ArrStage::Start,
                        });
                        self.state = ValueState::ExpectValue;
                        true
                    }
                    '"' => {
                        if !schema.allows_type(&SchemaType::String) {
                            return false;
                        }
                        self.state = ValueState::InString {
                            is_key: false,
                            escaped: false,
                            unicode_hex_left: 0,
                            buf: String::new(),
                        };
                        true
                    }
                    '-' => {
                        if !schema.allows_type(&SchemaType::Integer)
                            && !schema.allows_type(&SchemaType::Number)
                        {
                            return false;
                        }
                        self.state = ValueState::InNumber {
                            integer_only: schema.is_integer_only(),
                            phase: NumPhase::AfterMinus,
                            buf: "-".to_string(),
                        };
                        true
                    }
                    '0' => {
                        if !schema.allows_type(&SchemaType::Integer)
                            && !schema.allows_type(&SchemaType::Number)
                        {
                            return false;
                        }
                        self.state = ValueState::InNumber {
                            integer_only: schema.is_integer_only(),
                            phase: NumPhase::Zero,
                            buf: "0".to_string(),
                        };
                        true
                    }
                    '1'..='9' => {
                        if !schema.allows_type(&SchemaType::Integer)
                            && !schema.allows_type(&SchemaType::Number)
                        {
                            return false;
                        }
                        self.state = ValueState::InNumber {
                            integer_only: schema.is_integer_only(),
                            phase: NumPhase::IntDigits,
                            buf: ch.to_string(),
                        };
                        true
                    }
                    't' => {
                        if !self.check_literal_allowed("true") {
                            return false;
                        }
                        self.state = ValueState::InLiteral {
                            target: "true",
                            matched: 1,
                        };
                        true
                    }
                    'f' => {
                        if !self.check_literal_allowed("false") {
                            return false;
                        }
                        self.state = ValueState::InLiteral {
                            target: "false",
                            matched: 1,
                        };
                        true
                    }
                    'n' => {
                        if !self.check_literal_allowed("null") {
                            return false;
                        }
                        self.state = ValueState::InLiteral {
                            target: "null",
                            matched: 1,
                        };
                        true
                    }
                    _ => false,
                }
            }

            ValueState::AfterValue => {
                if is_json_ws(ch) {
                    if self.frames.is_empty() || self.ws_run >= 4 {
                        return false;
                    }
                    self.ws_run += 1;
                    return true;
                }
                self.ws_run = 0;
                match self.frames.last() {
                    None => false, // Root JSON value already complete; no trailing non-ws allowed.
                    Some(Frame::Object {
                        schema, seen_keys, ..
                    }) => match ch {
                        ',' => {
                            let more_keys_possible = schema.additional_properties
                                || schema
                                    .properties
                                    .keys()
                                    .any(|k| !seen_keys.iter().any(|s| s == k));
                            if !more_keys_possible {
                                return false;
                            }
                            if let Some(Frame::Object {
                                stage, current_key, ..
                            }) = self.frames.last_mut()
                            {
                                *stage = ObjStage::AfterComma;
                                *current_key = None;
                            }
                            self.state = ValueState::ExpectValue;
                            true
                        }
                        '}' => {
                            let all_req = schema
                                .required
                                .iter()
                                .all(|r| seen_keys.iter().any(|s| s == r));
                            if !all_req {
                                return false;
                            }
                            self.frames.pop();
                            self.finish_current_value();
                            true
                        }
                        _ => false,
                    },
                    Some(Frame::Array { .. }) => match ch {
                        ',' => {
                            if let Some(Frame::Array { stage, .. }) = self.frames.last_mut() {
                                *stage = ArrStage::AfterComma;
                            }
                            self.state = ValueState::ExpectValue;
                            true
                        }
                        ']' => {
                            self.frames.pop();
                            self.finish_current_value();
                            true
                        }
                        _ => false,
                    },
                }
            }
        }
    }
}

fn is_json_ws(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
}

fn is_control_or_eos_token(tok: &str) -> bool {
    (tok.starts_with("<|") && tok.ends_with("|>"))
        || matches!(tok, "<s>" | "</s>" | "<eos>" | "<bos>" | "<pad>" | "<end_of_turn>")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_person_schema() -> JsonSchema {
        let j = parse_json(
            r#"{
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                    "active": {"type": "boolean"},
                    "role": {"type": "string", "enum": ["admin", "user"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "meta": {
                        "type": "object",
                        "properties": {
                            "score": {"type": "number"},
                            "note": {"type": ["string", "null"]}
                        },
                        "required": ["score"],
                        "additionalProperties": false
                    }
                },
                "required": ["name", "age"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();
        JsonSchema::from_json(&j).unwrap()
    }

    #[test]
    fn test_response_format_parsing() {
        let t = ResponseFormat::parse(&parse_json(r#"{"type":"text"}"#).unwrap()).unwrap();
        assert_eq!(t, ResponseFormat::Text);
        assert!(t.prompt_guidance().is_none());

        let o = ResponseFormat::parse(&parse_json(r#"{"type":"json_object"}"#).unwrap()).unwrap();
        assert_eq!(o, ResponseFormat::JsonObject);
        assert!(o.prompt_guidance().unwrap().contains("JSON object"));

        let s = ResponseFormat::parse(
            &parse_json(
                r#"{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}}}"#,
            )
            .unwrap(),
        )
        .unwrap();
        match &s {
            ResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            } => {
                assert_eq!(name, "person");
                assert!(*strict);
                assert_eq!(schema.required, vec!["x"]);
                assert!(!schema.additional_properties);
            }
            _ => panic!("expected JsonSchema"),
        }
        assert!(s.prompt_guidance().unwrap().contains("person"));

        // Invalid response_format
        assert!(ResponseFormat::parse(&parse_json(r#"{"type":"xml"}"#).unwrap()).is_err());
        assert!(
            ResponseFormat::parse(&parse_json(r#"{"type":"json_schema"}"#).unwrap()).is_err()
        );
    }

    #[test]
    fn test_validate_json_against_schema() {
        let schema = sample_person_schema();

        let valid = r#"{"name":"Alice","age":30,"active":true,"role":"admin","tags":["rust","ai"],"meta":{"score":9.5,"note":null}}"#;
        assert!(validate_json_against_schema(valid, &schema).is_ok());

        // Missing required key
        assert!(validate_json_against_schema(r#"{"name":"Alice"}"#, &schema).is_err());
        // Additional property rejected
        assert!(
            validate_json_against_schema(r#"{"name":"Alice","age":30,"extra":1}"#, &schema)
                .is_err()
        );
        // Float for integer rejected
        assert!(validate_json_against_schema(r#"{"name":"Alice","age":30.5}"#, &schema).is_err());
        // Invalid enum value rejected
        assert!(
            validate_json_against_schema(r#"{"name":"Alice","age":30,"role":"guest"}"#, &schema)
                .is_err()
        );
        // Invalid array element type rejected
        assert!(
            validate_json_against_schema(r#"{"name":"Alice","age":30,"tags":[123]}"#, &schema)
                .is_err()
        );
        // Nested missing required property rejected
        assert!(
            validate_json_against_schema(r#"{"name":"Alice","age":30,"meta":{"note":"hi"}}"#, &schema)
                .is_err()
        );
        // Trailing garbage rejected
        assert!(
            validate_json_against_schema(r#"{"name":"Alice","age":30} trailing"#, &schema).is_err()
        );
    }

    #[test]
    fn test_json_object_constraint_and_mask_logits() {
        let mut c = JsonConstraint::from_response_format(&ResponseFormat::JsonObject).unwrap();
        let vocab: Vec<String> = vec![
            "hello".into(),
            "{".into(),
            "[".into(),
            "\"k\"".into(),
            ":".into(),
            "123".into(),
            "}".into(),
            "<|eos|>".into(),
        ];

        // Initially only "{" should be allowed (not "hello", "[", "}", or EOS).
        let mut logits = vec![1.0f32; vocab.len()];
        c.mask_logits(&vocab, &mut logits);
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        assert!(logits[1].is_finite()); // "{"
        assert!(logits[2].is_infinite()); // "["
        assert!(logits[6].is_infinite()); // "}"
        assert!(logits[7].is_infinite()); // "<|eos|>"

        // Walk through {"k":123}
        c.advance("{");
        assert!(!c.is_complete());
        c.advance("\"k\"");
        c.advance(":");
        c.advance("123");
        assert!(!c.is_complete());
        c.advance("}");
        assert!(c.is_complete());

        // Now only EOS should be allowed among these tokens.
        let mut logits = vec![1.0f32; vocab.len()];
        c.mask_logits(&vocab, &mut logits);
        assert!(logits[7].is_finite()); // "<|eos|>"
        assert!(logits[0].is_infinite());
        assert!(logits[1].is_infinite());
    }

    #[test]
    fn test_typed_schema_incremental_and_masking() {
        let schema = sample_person_schema();
        let mut c = JsonConstraint::new(schema.clone());

        // Start object
        assert!(c.advance_checked("{"));
        // Required keys ("name", "age") not yet present -> "}" must be disallowed
        assert!(!c.allows_token("}"));
        // Unknown key prefix must be disallowed (additionalProperties: false)
        assert!(!c.allows_token("\"unknown\""));
        // Valid key prefix allowed
        assert!(c.allows_token("\"name\""));

        c.advance("\"name\":\"Ada\",");
        // Still missing "age"
        assert!(!c.allows_token("}"));
        // Duplicate key "name" disallowed
        assert!(!c.allows_token("\"name\""));

        c.advance("\"age\":");
        // Integer property: float, string, boolean must be masked out
        let val_vocab: Vec<String> = vec![
            "\"thirty\"".into(),
            "30.5".into(),
            "true".into(),
            "30".into(),
        ];
        let mut logits = vec![2.0f32; val_vocab.len()];
        c.mask_logits(&val_vocab, &mut logits);
        assert!(logits[0].is_infinite());
        assert!(logits[1].is_infinite());
        assert!(logits[2].is_infinite());
        assert!(logits[3].is_finite());

        c.advance("30,\"role\":");
        // Enum property: only "admin" or "user"
        let enum_vocab: Vec<String> = vec![
            "\"guest\"".into(),
            "\"admin\"".into(),
            "\"user\"".into(),
            "123".into(),
        ];
        let mut logits = vec![1.0f32; enum_vocab.len()];
        c.mask_logits(&enum_vocab, &mut logits);
        assert!(logits[0].is_infinite());
        assert!(logits[1].is_finite());
        assert!(logits[2].is_finite());
        assert!(logits[3].is_infinite());

        c.advance("\"admin\",\"active\":true,\"tags\":[\"a\",\"b\"],\"meta\":{\"score\":9.5,\"note\":null}");
        assert!(!c.is_complete());
        assert!(c.allows_token("}"));
        c.advance("}");
        assert!(c.is_complete());
        assert!(c.is_finished_delimited());
    }

    #[test]
    fn test_mask_logits_never_deadlocks() {
        let c = JsonConstraint::from_response_format(&ResponseFormat::JsonObject).unwrap();
        // Vocab contains ZERO valid starting tokens for a JSON object
        let vocab: Vec<String> = vec!["foo".into(), "bar".into(), "123".into()];
        let mut logits = vec![0.5, 1.5, -0.5];
        c.mask_logits(&vocab, &mut logits);
        // Must leave logits intact so sampling doesn't deadlock
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
