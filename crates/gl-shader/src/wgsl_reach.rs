//! Reachability of WGSL statements, as WGSL defines it (the "behavior analysis" of the WGSL specification, section
//! "Statements Behavior Analysis"), to leave out what can never run.
//!
//! A WGSL compiler warns about every statement that follows one that cannot complete normally ("code is unreachable",
//! once per shader module, in the browser's console). The translator produced such statements in two ways: the
//! `return` it appends to a non-void function whose body seemed not to end in one (after an `if` whose branches all
//! return, which SPIR-V's structured control flow produces for every early return), and the source's own statements
//! after a `return`, `break` or `continue` (GLSL allows them; a GLSL compiler drops them silently). `strip` removes
//! them from a function body and says whether the end of the body can be reached, which is when a non-void function
//! needs that final `return`.
//!
//! The analysis works on the generated text: statements are found by WGSL's few statement forms and by brackets
//! (WGSL expressions contain no braces), and comments are skipped. Behaviors are sets of {Next, Return, Break,
//! Continue}. `discard` is {Next}: it demotes the invocation to a helper and execution goes on (as the specification
//! has it, and as the WGSL compiler sees it). Where the text is not understood the statement counts as {Next}, which
//! keeps code rather than removing it: the worst that does is a warning.

const NEXT: u8 = 1;
const RETURN: u8 = 2;
const BREAK: u8 = 4;
const CONTINUE: u8 = 8;

/// The body of a function without its unreachable statements, and whether its end can be reached.
pub fn strip(body: &str) -> (String, bool) {
    let mut p = Parser { s: body.as_bytes(), i: 0, cut: Vec::new(), failed: false };
    let b = p.list(false);
    // Anything left (an unbalanced `}`): leave the text alone.
    p.skip_ws();
    if p.failed || p.i != p.s.len() {
        return (body.to_string(), true);
    }
    if p.cut.is_empty() {
        return (body.to_string(), b & NEXT != 0);
    }
    let mut out = String::with_capacity(body.len());
    let mut at = 0;
    for &(a, z) in &p.cut {
        out.push_str(&body[at..a]);
        at = z;
    }
    out.push_str(&body[at..]);
    (out, b & NEXT != 0)
}

/// [`strip`] over the lines of a function body, as the translator holds them (each may span several lines).
pub fn strip_lines(lines: &[String]) -> (Vec<String>, bool) {
    let (text, next) = strip(&lines.join("\n"));
    let lines = if text.trim().is_empty() { Vec::new() } else { text.trim_end().split('\n').map(str::to_string).collect() };
    (lines, next)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    /// Byte ranges to remove (in order, not overlapping).
    cut: Vec<(usize, usize)>,
    /// Text it does not understand: then nothing is removed.
    failed: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        loop {
            while self.peek().is_some_and(|c| c.is_ascii_whitespace()) {
                self.i += 1;
            }
            if self.s[self.i..].starts_with(b"//") {
                while self.peek().is_some_and(|c| c != b'\n') {
                    self.i += 1;
                }
            } else if self.s[self.i..].starts_with(b"/*") {
                // Block comments nest in WGSL.
                let mut depth = 0;
                while self.i < self.s.len() {
                    if self.s[self.i..].starts_with(b"/*") {
                        depth += 1;
                        self.i += 2;
                    } else if self.s[self.i..].starts_with(b"*/") {
                        depth -= 1;
                        self.i += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        self.i += 1;
                    }
                }
            } else {
                return;
            }
        }
    }

    fn word(&self) -> &[u8] {
        let mut j = self.i;
        while j < self.s.len() && (self.s[j].is_ascii_alphanumeric() || self.s[j] == b'_') {
            j += 1;
        }
        &self.s[self.i..j]
    }

    /// Whether the next word is `w` (and consumes it).
    fn eat(&mut self, w: &str) -> bool {
        self.skip_ws();
        if self.word() == w.as_bytes() {
            self.i += w.len();
            true
        } else {
            false
        }
    }

    /// Skips to `stop` (`{` or `;`) outside brackets; consumes it. False at the end of the text or at an unmatched `}`.
    fn skip_to(&mut self, stop: u8) -> bool {
        let mut depth = 0i32;
        while let Some(c) = self.peek() {
            if c == b'/' && matches!(self.s.get(self.i + 1), Some(b'/' | b'*')) {
                self.skip_ws();
                continue;
            }
            match c {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'}' => return false,
                b'{' if stop != b'{' => return false,
                _ if c == stop && depth <= 0 => {
                    self.i += 1;
                    return true;
                }
                _ => {}
            }
            self.i += 1;
        }
        false
    }

    /// A `{ ... }` block (the `{` next); its behavior.
    fn block(&mut self, in_loop: bool) -> u8 {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return NEXT;
        }
        self.i += 1;
        let b = self.list(in_loop);
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
        }
        b
    }

    /// Statements up to a `}` (not consumed) or the end; removes those after one that cannot complete normally. In
    /// the body of a `loop`, `continuing` ends the list (it runs after `continue` too, so it is never unreachable).
    fn list(&mut self, in_loop: bool) -> u8 {
        let mut acc = NEXT;
        let mut dead_from: Option<usize> = None;
        loop {
            self.skip_ws();
            let start = self.i;
            match self.peek() {
                None | Some(b'}') => break,
                _ => {}
            }
            if in_loop && self.word() == b"continuing" {
                break;
            }
            let b = self.stmt();
            if self.i == start {
                self.failed = true;
                self.i = self.s.len();
                return NEXT;
            }
            if acc & NEXT != 0 {
                acc = (acc & !NEXT) | b;
            } else if dead_from.is_none() {
                dead_from = Some(start);
            }
        }
        if let Some(a) = dead_from {
            // From the first unreachable statement to the end of the last one (whitespace before the `}` stays).
            let mut z = self.i;
            while z > a && self.s[z - 1].is_ascii_whitespace() {
                z -= 1;
            }
            let mut a = a;
            while a > 0 && matches!(self.s[a - 1], b' ' | b'\t') {
                a -= 1;
            }
            if a > 0 && self.s[a - 1] == b'\n' {
                a -= 1;
            }
            // (Cuts are made inner lists first; an outer cut that covers inner ones replaces them.)
            self.cut.retain(|&(x, _)| x < a);
            self.cut.push((a, z));
        }
        acc
    }

    fn stmt(&mut self) -> u8 {
        self.skip_ws();
        // Attributes on a statement (`@diagnostic(...)`).
        while self.peek() == Some(b'@') {
            self.i += 1;
            let w = self.word().len();
            self.i += w;
            self.skip_ws();
            if self.peek() == Some(b'(') {
                let mut depth = 0;
                while let Some(c) = self.peek() {
                    self.i += 1;
                    if c == b'(' {
                        depth += 1;
                    } else if c == b')' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
            }
            self.skip_ws();
        }
        match self.peek() {
            Some(b'{') => return self.block(false),
            Some(b';') => {
                self.i += 1;
                return NEXT;
            }
            _ => {}
        }
        let w = self.word().to_vec();
        match w.as_slice() {
            b"return" => {
                self.skip_to(b';');
                RETURN
            }
            b"break" => {
                // (`break if` belongs to `continuing`, which is not analysed as a statement list.)
                self.skip_to(b';');
                BREAK
            }
            b"continue" => {
                self.i += w.len();
                self.skip_to(b';');
                CONTINUE
            }
            b"if" => {
                let mut b = 0;
                loop {
                    // `if` / `else if`: the condition, then the block.
                    if !self.skip_to(b'{') {
                        self.failed = true;
                        return NEXT;
                    }
                    self.i -= 1;
                    b |= self.block(false);
                    if !self.eat("else") {
                        return b | NEXT;
                    }
                    if self.eat("if") {
                        continue;
                    }
                    return b | self.block(false);
                }
            }
            b"switch" => {
                if !self.skip_to(b'{') {
                    return NEXT;
                }
                let mut b = 0;
                loop {
                    self.skip_ws();
                    match self.peek() {
                        Some(b'}') => {
                            self.i += 1;
                            break;
                        }
                        None => return NEXT,
                        _ => {}
                    }
                    if !(self.word() == b"case" || self.word() == b"default") || !self.skip_to(b'{') {
                        self.failed = true;
                        self.i = self.s.len();
                        return NEXT;
                    }
                    self.i -= 1;
                    b |= self.block(false);
                }
                if b & BREAK != 0 {
                    b = (b & !BREAK) | NEXT;
                }
                b
            }
            b"loop" => {
                self.i += w.len();
                self.skip_ws();
                if self.peek() != Some(b'{') {
                    return NEXT;
                }
                self.i += 1;
                let mut b = self.list(true);
                if self.eat("continuing") {
                    // A `break if` in it leaves the loop.
                    let from = self.i;
                    self.block(false);
                    let text = &self.s[from..self.i];
                    if text.windows(5).enumerate().any(|(k, x)| x == b"break" && (k + 5 >= text.len() || !text[k + 5].is_ascii_alphanumeric())) {
                        b |= BREAK;
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                }
                if b & BREAK != 0 {
                    (b & !(BREAK | CONTINUE)) | NEXT
                } else {
                    b & !(CONTINUE | NEXT)
                }
            }
            b"for" | b"while" => {
                // A `for` without a condition is a `loop`; the translator writes none, so both may end normally.
                let header_from = self.i;
                if !self.skip_to(b'{') {
                    return NEXT;
                }
                let header = &self.s[header_from..self.i];
                self.i -= 1;
                let b = self.block(false);
                let infinite = w == b"for" && {
                    let h = String::from_utf8_lossy(header);
                    let parts: Vec<&str> = h.trim_start_matches("for").trim().trim_start_matches('(').split(';').collect();
                    parts.len() == 3 && parts[1].trim().is_empty()
                };
                if infinite && b & BREAK == 0 {
                    b & !(CONTINUE | NEXT)
                } else {
                    (b & !(BREAK | CONTINUE)) | NEXT
                }
            }
            _ => {
                // Declarations, assignments, calls, `discard`, `const_assert`: up to the `;`.
                if !self.skip_to(b';') {
                    self.failed = true;
                }
                NEXT
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::strip;

    #[test]
    fn a_return_after_an_if_whose_branches_all_return_is_unreachable() {
        let body = "if (c) {\n  return 1.0f;\n} else {\n  return 2.0f;\n}";
        assert_eq!(strip(body), (body.to_string(), false));
        let (s, next) = strip(&format!("{body}\nreturn f32();"));
        assert_eq!(s, body);
        assert!(!next);
    }

    #[test]
    fn an_if_without_else_completes() {
        let body = "if (c) {\n  return 1.0f;\n}";
        assert_eq!(strip(body), (body.to_string(), true));
    }

    #[test]
    fn statements_after_a_return_are_removed_up_to_the_end_of_their_block() {
        let (s, next) = strip("var a = 1;\nif (c) {\n  x = 2;\n  return;\n  let b = 3;\n  x = b;\n}\ny = 4;\nreturn;\nvar z = 0;\nz = 1;");
        assert_eq!(s, "var a = 1;\nif (c) {\n  x = 2;\n  return;\n}\ny = 4;\nreturn;");
        assert!(!next);
    }

    #[test]
    fn discard_does_not_end_a_block() {
        let body = "if (c) {\n  discard;\n}\nfragColor = vec4<f32>(0.0f);\ndiscard;\nx = 1;";
        assert_eq!(strip(body), (body.to_string(), true));
    }

    #[test]
    fn break_and_continue_end_their_block_and_a_loop_ends_when_it_breaks() {
        let (s, next) = strip("loop {\n  if (a) { break; }\n  continue;\n  x = 1;\n  continuing {\n    i = i + 1;\n  }\n}\ny = 2;");
        assert_eq!(s, "loop {\n  if (a) { break; }\n  continue;\n  continuing {\n    i = i + 1;\n  }\n}\ny = 2;");
        assert!(next);
    }

    #[test]
    fn a_loop_that_never_breaks_does_not_complete() {
        let (s, next) = strip("loop {\n  if (a) { return 1; }\n}\nreturn 0;");
        assert_eq!(s, "loop {\n  if (a) { return 1; }\n}");
        assert!(!next);
        // `break if` in `continuing` leaves it.
        let body = "loop {\n  {\n    x = x + 1;\n  }\n  continuing {\n    break if !(x < 3);\n  }\n}\nreturn x;";
        assert_eq!(strip(body), (body.to_string(), false));
    }

    #[test]
    fn a_switch_completes_when_a_case_breaks_or_falls_off_its_end() {
        let all = "switch (i) {\n  case 0: {\n    return 1;\n  }\n  default: {\n    return 2;\n  }\n}\nreturn 3;";
        assert_eq!(strip(all).0, "switch (i) {\n  case 0: {\n    return 1;\n  }\n  default: {\n    return 2;\n  }\n}");
        let some = "switch (i) {\n  case 0, 1: {\n    x = 1;\n  }\n  default {\n    return 2;\n  }\n}\nreturn 3;";
        assert_eq!(strip(some), (some.to_string(), false));
        let breaks = "switch i {\n  default: {\n    if (a) { break; }\n    return 2;\n  }\n}\nreturn 3;";
        assert_eq!(strip(breaks), (breaks.to_string(), false));
    }

    #[test]
    fn for_and_while_loops_complete() {
        let body = "for (var i = 0; i < 4; i++) {\n  return 1;\n}\nwhile (a) {\n  return 2;\n}\nreturn 3;";
        assert_eq!(strip(body), (body.to_string(), false));
    }

    #[test]
    fn comments_and_brackets_do_not_confuse_it() {
        let body = "// return;\nlet a = array<f32, 2>(1.0f, 2.0f)[0]; /* } */\nif (f(a, (b))) { return a; } else if (c) { return b; } else { return 0.0f; }\nreturn 1.0f;";
        let (s, next) = strip(body);
        assert_eq!(s, "// return;\nlet a = array<f32, 2>(1.0f, 2.0f)[0]; /* } */\nif (f(a, (b))) { return a; } else if (c) { return b; } else { return 0.0f; }");
        assert!(!next);
    }

    #[test]
    fn text_it_does_not_understand_is_left_alone() {
        let body = "x = 1;\n}\nreturn;\ny = 2;";
        assert_eq!(strip(body), (body.to_string(), true));
    }
}
