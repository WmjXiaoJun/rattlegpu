//! A tiny manual JSON writer. No serde, no dependencies: the Lab's report is
//! assembled as a [`J`] tree and serialized with explicit string escaping.
//!
//! The crate deliberately stays dependency-free so the wasm build is a single
//! `cargo build --target wasm32-unknown-unknown` with nothing to fetch.

/// A JSON value. Only the shapes the report needs: null, bool, integer,
/// string, array and object (preserving insertion order so the raw report is
/// pleasant to read).
#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    /// A JSON string.
    pub fn s(text: &str) -> J {
        J::Str(text.to_string())
    }

    /// A string or `null`.
    pub fn opt_s(text: Option<&str>) -> J {
        match text {
            Some(value) => J::Str(value.to_string()),
            None => J::Null,
        }
    }

    /// A non-negative integer.
    pub fn count(value: usize) -> J {
        J::Int(value as i64)
    }

    /// An optional non-negative integer.
    pub fn opt_count(value: Option<usize>) -> J {
        match value {
            Some(v) => J::Int(v as i64),
            None => J::Null,
        }
    }

    /// An optional `u32`.
    pub fn opt_u32(value: Option<u32>) -> J {
        match value {
            Some(v) => J::Int(v as i64),
            None => J::Null,
        }
    }

    /// Whether this value is `J::Null`.
    pub fn is_null(&self) -> bool {
        match self {
            J::Null => true,
            _ => false,
        }
    }

    /// Serialize to compact JSON text.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            J::Null => out.push_str("null"),
            J::Bool(true) => out.push_str("true"),
            J::Bool(false) => out.push_str("false"),
            J::Int(value) => out.push_str(&value.to_string()),
            J::Str(text) => write_string(out, text),
            J::Arr(items) => {
                out.push('[');
                let mut i = 0;
                while i < items.len() {
                    if i > 0 {
                        out.push(',');
                    }
                    items[i].write(out);
                    i += 1;
                }
                out.push(']');
            }
            J::Obj(pairs) => {
                out.push('{');
                let mut i = 0;
                while i < pairs.len() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_string(out, pairs[i].0.as_str());
                    out.push(':');
                    pairs[i].1.write(out);
                    i += 1;
                }
                out.push('}');
            }
        }
    }
}

/// Build a JSON object from `(key, value)` pairs, in order.
pub fn obj(pairs: Vec<(&str, J)>) -> J {
    let mut out: Vec<(String, J)> = Vec::with_capacity(pairs.len());
    let mut i = 0;
    while i < pairs.len() {
        out.push((pairs[i].0.to_string(), pairs[i].1.clone()));
        i += 1;
    }
    J::Obj(out)
}

/// Incremental builder for objects with many optional fields.
#[derive(Default)]
pub struct ObjBuilder {
    pairs: Vec<(String, J)>,
}

impl ObjBuilder {
    /// An empty object.
    pub fn new() -> ObjBuilder {
        ObjBuilder { pairs: Vec::new() }
    }

    /// Add a pre-built value.
    pub fn put(mut self, key: &str, value: J) -> ObjBuilder {
        self.pairs.push((key.to_string(), value));
        self
    }

    /// Add a string value.
    pub fn put_s(self, key: &str, value: &str) -> ObjBuilder {
        self.put(key, J::s(value))
    }

    /// Add a string value, or `null` when absent.
    pub fn put_opt_s(self, key: &str, value: Option<&str>) -> ObjBuilder {
        self.put(key, J::opt_s(value))
    }

    /// Add a non-negative integer.
    pub fn put_count(self, key: &str, value: usize) -> ObjBuilder {
        self.put(key, J::count(value))
    }

    /// Add a non-negative integer, or `null` when absent.
    pub fn put_opt_count(self, key: &str, value: Option<usize>) -> ObjBuilder {
        self.put(key, J::opt_count(value))
    }

    /// Add an optional `u32`.
    pub fn put_opt_u32(self, key: &str, value: Option<u32>) -> ObjBuilder {
        self.put(key, J::opt_u32(value))
    }

    /// Finish and return the object value.
    pub fn finish(self) -> J {
        J::Obj(self.pairs)
    }
}

/// Build a JSON array from string slices.
pub fn str_arr(items: &[String]) -> J {
    let mut out: Vec<J> = Vec::with_capacity(items.len());
    let mut i = 0;
    while i < items.len() {
        out.push(J::Str(items[i].clone()));
        i += 1;
    }
    J::Arr(out)
}

/// Build a JSON array from `u32`s.
pub fn u32_arr(items: &[u32]) -> J {
    let mut out: Vec<J> = Vec::with_capacity(items.len());
    let mut i = 0;
    while i < items.len() {
        out.push(J::Int(items[i] as i64));
        i += 1;
    }
    J::Arr(out)
}

fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || c == '\u{2028}' || c == '\u{2029}' => {
                let code = c as u32;
                out.push_str("\\u");
                let hex = b"0123456789abcdef";
                out.push(hex[((code >> 12) & 0xf) as usize] as char);
                out.push(hex[((code >> 8) & 0xf) as usize] as char);
                out.push(hex[((code >> 4) & 0xf) as usize] as char);
                out.push(hex[(code & 0xf) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
