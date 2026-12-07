//! `#if` / `#elif` expression evaluation. Ports `src/glsl/preprocessor/conditionals.ts`.
//!
//! All values are int32 as in the TS (`| 0`, `Math.imul`, `<<` / `>>` with the count masked to 5 bits).
use super::base::Preprocessor;
use super::lexer::{Kind, Tok};
use super::macros::{bin_prec, parse_int_literal, trim_ws, Stream};

/// Expression parser state (the TS closures' captured variables).
struct Eval {
    toks: Vec<Tok>,
    p: usize,
    line: i64,
    dir: String,
    depth: usize,
}

impl Eval {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.p)
    }
    fn take(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.p).cloned();
        self.p += 1;
        t
    }
}

fn is_p(t: Option<&Tok>, s: &str) -> bool {
    t.is_some_and(|t| t.is_punct(s))
}

impl<'a> Preprocessor<'a> {
    pub(crate) fn eval_if(&mut self, rest: &[Tok], line: i64, dir: &str) -> bool {
        let expanded = self.expand(&mut Stream::new(trim_ws(rest), None), true);
        let toks: Vec<Tok> = expanded.into_iter().filter(|t| t.kind != Kind::Ws).collect();
        if toks.is_empty() {
            self.error(line, &format!("'{dir}' : expected expression"));
            return false;
        }
        let mut st = Eval { toks, p: 0, line, dir: dir.to_string(), depth: 0 };
        let r = self.ternary(&mut st, true).and_then(|v| {
            if st.p < st.toks.len() {
                Err(format!("unexpected token '{}'", st.toks[st.p].text))
            } else {
                Ok(v != 0)
            }
        });
        match r {
            Ok(v) => v,
            Err(msg) => {
                self.error(line, &format!("'{dir}' : {msg}"));
                false
            }
        }
    }

    /// Nesting limit of parenthesized / unary / conditional operands (native recursion; the TS overflows its stack
    /// at about 1500 levels).
    const MAX_DEPTH: usize = 512;

    fn primary(&mut self, st: &mut Eval, ev: bool) -> Result<i32, String> {
        st.depth += 1;
        let r = if st.depth > Self::MAX_DEPTH { Err("expression nested too deeply".to_string()) } else { self.primary_inner(st, ev) };
        st.depth -= 1;
        r
    }

    fn primary_inner(&mut self, st: &mut Eval, ev: bool) -> Result<i32, String> {
        let Some(t) = st.take() else { return Err("unexpected end of expression".to_string()) };
        if t.kind == Kind::Num {
            return parse_int_literal(&t.text).ok_or_else(|| format!("invalid integer constant '{}'", t.text));
        }
        if t.kind == Kind::Id {
            if ev && !self.desktop() {
                let (l, d) = (st.line, st.dir.clone());
                self.error(l, &format!("'{d}' : undefined identifier '{}' in expression", t.text));
            }
            return Ok(0);
        }
        if t.is_punct("(") {
            let v = self.ternary(st, ev)?;
            let c = st.take();
            if !is_p(c.as_ref(), ")") {
                return Err("missing ')'".to_string());
            }
            return Ok(v);
        }
        if t.kind == Kind::Punct && ["+", "-", "~", "!"].contains(&t.text.as_str()) {
            let v = self.primary(st, ev)?;
            return Ok(match t.text.as_str() {
                "+" => v,
                "-" => v.wrapping_neg(),
                "~" => !v,
                _ => {
                    if v == 0 {
                        1
                    } else {
                        0
                    }
                }
            });
        }
        Err(format!("unexpected token '{}'", t.text))
    }

    fn binary(&mut self, st: &mut Eval, min_prec: u8, ev: bool) -> Result<i32, String> {
        let mut lhs = self.primary(st, ev)?;
        loop {
            let Some(op) = st.peek() else { break };
            if op.kind != Kind::Punct {
                break;
            }
            let op_text = op.text.clone();
            let Some(prec) = bin_prec(&op_text) else { break };
            if prec < min_prec {
                break;
            }
            st.p += 1;
            if op_text == "&&" {
                let rhs = self.binary(st, prec + 1, ev && lhs != 0)?;
                lhs = (lhs != 0 && rhs != 0) as i32;
                continue;
            }
            if op_text == "||" {
                let rhs = self.binary(st, prec + 1, ev && lhs == 0)?;
                lhs = (lhs != 0 || rhs != 0) as i32;
                continue;
            }
            let rhs = self.binary(st, prec + 1, ev)?;
            lhs = match op_text.as_str() {
                "|" => lhs | rhs,
                "^" => lhs ^ rhs,
                "&" => lhs & rhs,
                "==" => (lhs == rhs) as i32,
                "!=" => (lhs != rhs) as i32,
                "<" => (lhs < rhs) as i32,
                ">" => (lhs > rhs) as i32,
                "<=" => (lhs <= rhs) as i32,
                ">=" => (lhs >= rhs) as i32,
                "<<" => lhs.wrapping_shl((rhs & 31) as u32),
                ">>" => lhs.wrapping_shr((rhs & 31) as u32),
                "+" => lhs.wrapping_add(rhs),
                "-" => lhs.wrapping_sub(rhs),
                "*" => lhs.wrapping_mul(rhs),
                _ => {
                    // '/' and '%'
                    if rhs == 0 {
                        if ev {
                            let (l, d) = (st.line, st.dir.clone());
                            self.error(l, &format!("'{d}' : division by zero"));
                        }
                        0
                    } else if op_text == "/" {
                        lhs.wrapping_div(rhs)
                    } else {
                        lhs.wrapping_rem(rhs)
                    }
                }
            };
        }
        Ok(lhs)
    }

    fn ternary(&mut self, st: &mut Eval, ev: bool) -> Result<i32, String> {
        st.depth += 1;
        let r = if st.depth > Self::MAX_DEPTH { Err("expression nested too deeply".to_string()) } else { self.ternary_inner(st, ev) };
        st.depth -= 1;
        r
    }

    fn ternary_inner(&mut self, st: &mut Eval, ev: bool) -> Result<i32, String> {
        let c = self.binary(st, 1, ev)?;
        if !is_p(st.peek(), "?") {
            return Ok(c);
        }
        st.p += 1;
        let a = self.ternary(st, ev && c != 0)?;
        let colon = st.take();
        if !is_p(colon.as_ref(), ":") {
            return Err("missing ':' in conditional expression".to_string());
        }
        let b = self.ternary(st, ev && c == 0)?;
        Ok(if c != 0 { a } else { b })
    }
}
