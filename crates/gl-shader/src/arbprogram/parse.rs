//! Parser of ARB_vertex_program / ARB_fragment_program assembly ("!!ARBvp1.0" / "!!ARBfp1.0" programs), with the
//! validation rules of the specifications (and of Mesa's program_parse.y where the specifications are loose). The
//! result is a list of declarations and instructions whose operands are already resolved to GLSL expressions of the
//! compatibility built-in state (see glsl.rs, which turns a program into a GLSL shader). Ports
//! `src/gl/arbprogram/parse.ts`; the binding parsers (state / vertex / fragment / result bindings, parameters) are in
//! `parse_bindings.rs`.

use super::parse_tables::*;
use super::parse_types::*;
use crate::jsnum;
use indexmap::{IndexMap, IndexSet};
use regex::Regex;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

pub type PResult<T> = Result<T, ArbParseError>;

#[derive(Clone, Copy, Debug, Default)]
pub struct ParseOptions {
    /// ARB_fragment_program_shadow is supported (its OPTION and SHADOW targets).
    pub shadow: bool,
    /// NV_vertex_program2_option / NV_vertex_program3 / NV_fragment_program_option are supported (their OPTIONs).
    pub nv: bool,
}

static RE_OP_FP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([RHX])?(C[01]?)?(_SAT|_SSAT)?$").unwrap());
static RE_OP_VP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^()(C[01]?)?(_SAT|_SSAT)?$").unwrap());

pub fn parse_arb_program(src: &str, kind: ArbKind, opts: &ParseOptions) -> PResult<ArbProgram> {
    let header = if kind == ArbKind::Vp { "!!ARBvp1.0" } else { "!!ARBfp1.0" };
    let units = utf16(src);
    // White space may precede the header (as Mesa's lexer: piglit's generated asmparsertest programs start with blank lines).
    let start = units.iter().take_while(|&&c| matches!(c, 0x20 | 0x09 | 0x0d | 0x0a)).count();
    let hdr: Vec<u16> = header.encode_utf16().collect();
    if !units[start..].starts_with(&hdr) {
        return Err(ArbParseError::new(0, format!("the program does not start with {}", header)));
    }
    let toks = tokenize(&units, start + hdr.len())?;
    let mut p = Parser {
        kind,
        opts,
        toks,
        p: 0,
        syms: HashMap::new(),
        prog: ArbProgram {
            kind,
            options: IndexSet::new(),
            temps: vec![],
            addrs: vec![],
            outputs: IndexSet::new(),
            instrs: vec![],
            arrays: vec![],
            generic_attribs: IndexSet::new(),
            tex_units: IndexMap::new(),
            env_size: 0,
            local_size: 0,
            labels: IndexMap::new(),
            nv: NvMode::None,
            counts: ArbCounts { indirections: 1, ..Default::default() },
        },
        conventional: IndexSet::new(),
        generic: HashSet::new(),
        rel_arrays: vec![],
        attrib_keys: HashSet::new(),
        ops: merge_ops(&[if kind == ArbKind::Vp { VP_OPS } else { FP_OPS }]),
        nv: false,
        fog_opt: String::new(),
        prec_opt: String::new(),
    };
    p.run()?;
    Ok(p.prog)
}

pub(crate) struct Parser<'o> {
    pub(crate) kind: ArbKind,
    pub(crate) opts: &'o ParseOptions,
    pub(crate) toks: Vec<Tok>,
    pub(crate) p: usize,
    pub(crate) syms: HashMap<String, Sym>,
    pub(crate) prog: ArbProgram,
    pub(crate) conventional: IndexSet<String>,
    pub(crate) generic: HashSet<usize>,
    pub(crate) rel_arrays: Vec<ParamArrayRef>,
    pub(crate) attrib_keys: HashSet<String>,
    pub(crate) ops: OpTable,
    /// An NV option is active (condition codes, absolute values, the added instructions).
    pub(crate) nv: bool,
    pub(crate) fog_opt: String,
    pub(crate) prec_opt: String,
}

pub(crate) struct SplitOp {
    pub(crate) base: &'static str,
    pub(crate) cc: Option<usize>,
    pub(crate) sat: bool,
    pub(crate) ssat: bool,
}

pub(crate) fn xyzw_sets(kind: ArbKind) -> &'static [&'static str] {
    if kind == ArbKind::Fp {
        &["xyzw", "rgba"]
    } else {
        &["xyzw"]
    }
}

fn is_all_in(s: &str, set: &str) -> bool {
    s.chars().all(|c| set.contains(c))
}

impl<'o> Parser<'o> {
    // -- token helpers ---------------------------------------------------------
    pub(crate) fn peek(&self, o: usize) -> &Tok {
        &self.toks[(self.p + o).min(self.toks.len() - 1)]
    }
    pub(crate) fn next(&mut self) -> Tok {
        let t = self.peek(0).clone();
        self.p += 1;
        t
    }
    pub(crate) fn fail<T>(&self, msg: impl Into<String>, tok: &Tok) -> PResult<T> {
        Err(ArbParseError::new(tok.pos, msg))
    }
    /// `fail(msg)` at the current token.
    pub(crate) fn fail_here<T>(&self, msg: impl Into<String>) -> PResult<T> {
        Err(ArbParseError::new(self.peek(0).pos, msg))
    }
    pub(crate) fn is(&self, s: &str, o: usize) -> bool {
        let t = self.peek(o);
        t.t != TokKind::Eof && t.s == s
    }
    pub(crate) fn expect(&mut self, s: &str) -> PResult<Tok> {
        if self.is(s, 0) {
            Ok(self.next())
        } else {
            let found = self.peek(0).s.clone();
            self.fail_here(format!("expected '{}' but found '{}'", s, if found.is_empty() { "end of program" } else { &found }))
        }
    }
    pub(crate) fn ident(&mut self) -> PResult<Tok> {
        if self.peek(0).t == TokKind::Id {
            Ok(self.next())
        } else {
            let found = self.peek(0).s.clone();
            self.fail_here(format!("expected an identifier but found '{}'", found))
        }
    }
    pub(crate) fn int_tok(&mut self) -> PResult<f64> {
        let t = self.peek(0).clone();
        if t.t != TokKind::Num || !t.int {
            return self.fail_here("expected an integer");
        }
        self.next();
        Ok(t.v)
    }

    // -- operation table ---------------------------------------------------------
    /// `ops[name]` (the properties inherited from `Object.prototype` are defined too).
    pub(crate) fn op_class(&self, name: &str) -> Option<OpClass> {
        self.ops.get(name).copied().or_else(|| OBJECT_PROTO_NAMES.contains(&name).then_some(OpClass::Proto))
    }

    fn enable_nv(&mut self, o: &str) {
        self.nv = true;
        if o == "NV_fragment_program" {
            self.ops = merge_ops(&[FP_OPS, FPNV_OPS]);
            self.prog.nv = NvMode::Fp;
            return;
        }
        let vp3 = o == "NV_vertex_program3" || self.prog.nv == NvMode::Vp3;
        self.ops = if vp3 { merge_ops(&[VP_OPS, VP2_OPS, VP3_OPS]) } else { merge_ops(&[VP_OPS, VP2_OPS]) };
        if self.prog.nv != NvMode::Vp3 {
            self.prog.nv = if o == "NV_vertex_program3" { NvMode::Vp3 } else { NvMode::Vp2 };
        }
    }

    pub(crate) fn vp_nv(&self) -> bool {
        self.nv && self.kind == ArbKind::Vp
    }

    /// Splits an NV instruction name into its base and suffixes (precision R / H / X, condition update C[01], _SAT / _SSAT).
    pub(crate) fn split_op_name(&self, name: &str) -> Option<SplitOp> {
        let mut best: Option<SplitOp> = None;
        for &base in self.ops.keys() {
            if !name.starts_with(base) || best.as_ref().is_some_and(|b| b.base.len() >= base.len()) {
                continue;
            }
            let re: &Regex = if self.kind == ArbKind::Fp { &RE_OP_FP } else { &RE_OP_VP };
            let Some(m) = re.captures(&name[base.len()..]) else { continue };
            let cc = m.get(2).filter(|x| !x.as_str().is_empty()).map(|x| if x.as_str() == "C1" { 1 } else { 0 });
            let sfx = m.get(3).map_or("", |x| x.as_str());
            best = Some(SplitOp { base, cc, sat: sfx == "_SAT", ssat: sfx == "_SSAT" });
        }
        best
    }

    fn declare(&mut self, tok: &Tok, s: Sym) -> PResult<()> {
        let name = tok.s.as_str();
        let reserved = keywords(self.kind).contains(&name)
            || self.op_class(name).is_some()
            || (self.kind == ArbKind::Fp && name.ends_with("_SAT") && self.op_class(&name[..name.len() - 4]).is_some());
        if reserved {
            return self.fail(format!("'{}' is a reserved word", name), tok);
        }
        if self.syms.contains_key(name) {
            return self.fail(format!("redeclaration of '{}'", name), tok);
        }
        self.syms.insert(name.to_string(), s);
        Ok(())
    }

    pub(crate) fn note_param_value(&mut self, v: &ParamValue) {
        match v {
            ParamValue::Env(i) => self.prog.env_size = self.prog.env_size.max(i + 1),
            ParamValue::Local(i) => self.prog.local_size = self.prog.local_size.max(i + 1),
            _ => {}
        }
    }

    // -- operands -------------------------------------------------------------
    fn parse_swizzle(&mut self) -> PResult<Option<Vec<usize>>> {
        if !self.is(".", 0) {
            return Ok(None);
        }
        let dot = self.next();
        let t = self.peek(0).clone();
        if t.t != TokKind::Id {
            return self.fail("invalid swizzle", &dot);
        }
        self.next();
        let s = t.s.as_str();
        let set = xyzw_sets(self.kind).iter().find(|x| is_all_in(s, x));
        let Some(set) = set else { return self.fail(format!("invalid swizzle '{}'", s), &t) };
        if s.len() != 1 && s.len() != 4 {
            return self.fail(format!("invalid swizzle '{}'", s), &t);
        }
        Ok(Some(s.chars().map(|c| set.find(c).unwrap_or(0)).collect()))
    }

    fn operand(&mut self) -> PResult<Operand> {
        let t = self.peek(0).clone();
        if self.is("{", 0) {
            return Ok(Operand::Param(self.const_vector()?));
        }
        if t.t == TokKind::Num {
            self.next();
            return Ok(Operand::Param(ParamValue::Const([t.v; 4])));
        }
        if t.t != TokKind::Id {
            return self.fail_here(format!("invalid source operand '{}'", t.s));
        }
        if t.s == "vertex" || t.s == "fragment" {
            self.next();
            let (expr, key) = self.attrib_binding(&t)?;
            if !self.attrib_keys.contains(&key) {
                self.attrib_keys.insert(key.clone());
                self.prog.counts.attribs += 1;
            }
            return Ok(Operand::Attrib { expr, key });
        }
        if t.s == "state" {
            self.next();
            let v = self.state_binding(false)?;
            return Ok(Operand::Param(v.into_iter().next().unwrap_or(ParamValue::Const([0.0; 4]))));
        }
        if t.s == "program" {
            self.next();
            let v = self.program_params(false)?;
            return Ok(Operand::Param(v.into_iter().next().unwrap_or(ParamValue::Const([0.0; 4]))));
        }
        self.next();
        let Some(s) = self.syms.get(&t.s).cloned() else {
            return self.fail(format!("undefined variable '{}'", t.s), &t);
        };
        if self.is("[", 0) {
            let Sym::Array(arr) = &s else {
                return self.fail(format!("'{}' is not a parameter array", t.s), &t);
            };
            let arr = arr.clone();
            self.next();
            if self.peek(0).t == TokKind::Num {
                let it = self.peek(0).clone();
                let i = self.int_tok()?;
                if i >= arr.borrow().entries.len() as f64 {
                    return self.fail(format!("index {} out of bounds of '{}'", jsnum::fmt(i), t.s), &it);
                }
                self.expect("]")?;
                return Ok(Operand::Array { arr, index: i as usize });
            }
            if self.kind != ArbKind::Vp {
                return self.fail_here("relative addressing requires a vertex program");
            }
            let at = self.ident()?;
            let addr = match self.syms.get(&at.s) {
                Some(Sym::Addr(name)) => name.clone(),
                _ => return self.fail(format!("'{}' is not an address register", at.s), &at),
            };
            self.expect(".")?;
            let c = self.ident()?;
            // NV_vertex_program2: address registers have four components, any of which can index.
            if c.s != "x" && !(self.vp_nv() && matches!(c.s.as_str(), "y" | "z" | "w")) {
                return self.fail("relative addressing needs the .x component of the address register", &c);
            }
            let comp = "xyzw".find(c.s.as_str()).unwrap_or(0);
            let mut offset = 0i64;
            if self.is("+", 0) || self.is("-", 0) {
                let neg = self.next().s == "-";
                let ot = self.peek(0).clone();
                let o = self.int_tok()? * if neg { -1.0 } else { 1.0 };
                if !(-4096.0..=4095.0).contains(&o) {
                    return self.fail("relative offset out of range", &ot);
                }
                offset = o as i64;
            }
            self.expect("]")?;
            if !self.rel_arrays.iter().any(|a| Rc::ptr_eq(a, &arr)) {
                self.rel_arrays.push(arr.clone());
            }
            arr.borrow_mut().relative = true;
            return Ok(Operand::Rel { arr, addr, comp, offset });
        }
        match s {
            Sym::Temp(name) => Ok(Operand::Temp(name)),
            Sym::Attrib { expr, key } => Ok(Operand::Attrib { expr, key }),
            Sym::Param(v) => Ok(Operand::Param(v)),
            Sym::Array(_) => self.fail(format!("the parameter array '{}' needs an index", t.s), &t),
            Sym::Addr(_) => self.fail(format!("the address register '{}' cannot be a source", t.s), &t),
            Sym::Out(_) => self.fail(format!("the output '{}' cannot be a source", t.s), &t),
        }
    }

    pub(crate) fn src_operand(&mut self, scalar: bool) -> PResult<Src> {
        let mut neg = false;
        if self.is("-", 0) || self.is("+", 0) {
            neg = self.next().s == "-";
        }
        // NV options: |operand| (absolute value, applied before the negation).
        let mut abs = false;
        if self.is("|", 0) {
            if !self.nv {
                return self.fail_here("absolute value operands are not supported");
            }
            self.next();
            abs = true;
        }
        let at = self.peek(0).clone();
        let op = self.operand()?;
        match &op {
            Operand::Param(v) => self.note_param_value(v),
            Operand::Array { arr, .. } | Operand::Rel { arr, .. } => {
                let entries = arr.borrow().entries.clone();
                for e in &entries {
                    self.note_param_value(e);
                }
            }
            _ => {}
        }
        let sw = self.parse_swizzle()?;
        if abs {
            self.expect("|")?;
        }
        // NV options: a scalar constant is a scalar operand without a component selector.
        let scalar_const = self.nv
            && sw.is_none()
            && matches!(&op, Operand::Param(ParamValue::Const(v)) if v.iter().all(|&x| x == v[0]))
            && at.t == TokKind::Num;
        if scalar && sw.as_ref().is_none_or(|s| s.len() != 1) && !scalar_const {
            return self.fail("a scalar operand needs a single component selector", &at);
        }
        let swz = match sw {
            Some(s) if s.len() == 1 => vec![s[0]; 4],
            Some(s) => s,
            None => vec![0, 1, 2, 3],
        };
        Ok(Src { op, neg, swz, abs })
    }

    /// NV condition code test: EQ[0|1][.swizzle] (TR / FL / GE / GT / LE / LT / NE).
    pub(crate) fn is_cond_test(&self, o: usize) -> bool {
        let t = self.peek(o);
        t.t == TokKind::Id && CC_TESTS.contains(&strip_cc_digit(&t.s))
    }
    pub(crate) fn cond_test(&mut self) -> PResult<CondTest> {
        let t = self.ident()?;
        let test = strip_cc_digit(&t.s);
        if !CC_TESTS.contains(&test) {
            return self.fail(format!("invalid condition '{}'", t.s), &t);
        }
        let reg = if t.s.ends_with('1') { 1 } else { 0 };
        let mut swz = vec![0, 1, 2, 3];
        if self.is(".", 0) {
            self.next();
            let st = self.ident()?;
            let n = st.s.chars().count();
            if !is_all_in(&st.s, "xyzw") || (n != 1 && n != 4) {
                let rgba_ok = self.kind == ArbKind::Fp && is_all_in(&st.s, "rgba") && (n == 1 || n == 4);
                if !rgba_ok {
                    return self.fail(format!("invalid condition swizzle '{}'", st.s), &st);
                }
            }
            let set = if st.s.chars().next().is_some_and(|c| "xyzw".contains(c)) { "xyzw" } else { "rgba" };
            swz = st.s.chars().map(|c| set.find(c).unwrap_or(0)).collect();
            if swz.len() == 1 {
                swz = vec![swz[0]; 4];
            }
        }
        Ok(CondTest { test: test.to_string(), reg, swz })
    }
    /// Optional ( condition ) after a destination.
    pub(crate) fn cond_mask(&mut self) -> PResult<Option<CondTest>> {
        if !self.nv || !self.is("(", 0) {
            return Ok(None);
        }
        self.next();
        let c = self.cond_test()?;
        self.expect(")")?;
        Ok(Some(c))
    }

    fn parse_mask(&mut self) -> PResult<u32> {
        if !self.is(".", 0) {
            return Ok(0xf);
        }
        let dot = self.next();
        let t = self.peek(0).clone();
        if t.t != TokKind::Id {
            return self.fail("invalid write mask", &dot);
        }
        self.next();
        let set = xyzw_sets(self.kind).iter().find(|x| is_all_in(&t.s, x));
        let Some(set) = set else { return self.fail(format!("invalid write mask '{}'", t.s), &t) };
        let mut m = 0u32;
        let mut last: i32 = -1;
        for c in t.s.chars() {
            let i = set.find(c).map_or(-1, |i| i as i32);
            if i <= last {
                return self.fail(format!("invalid write mask '{}'", t.s), &t);
            }
            last = i;
            m |= 1 << i;
        }
        Ok(m)
    }

    pub(crate) fn dst_operand(&mut self) -> PResult<Dst> {
        let t = self.peek(0).clone();
        if t.t != TokKind::Id {
            return self.fail_here(format!("invalid destination '{}'", t.s));
        }
        self.next();
        let mut dst: Dst;
        let invariant = |s: &Self| s.prog.options.contains("ARB_position_invariant");
        if t.s == "result" {
            let g = self.result_binding()?;
            if g == "gl_Position" && invariant(self) {
                return self.fail("result.position cannot be written with ARB_position_invariant", &t);
            }
            dst = Dst { k: DstKind::Out, name: g, mask: 0xf };
        } else {
            let Some(s) = self.syms.get(&t.s).cloned() else {
                return self.fail(format!("undefined variable '{}'", t.s), &t);
            };
            dst = match s {
                Sym::Temp(name) => Dst { k: DstKind::Temp, name, mask: 0xf },
                Sym::Out(glsl) => {
                    if glsl == "gl_Position" && invariant(self) {
                        return self.fail("result.position cannot be written with ARB_position_invariant", &t);
                    }
                    Dst { k: DstKind::Out, name: glsl, mask: 0xf }
                }
                Sym::Addr(name) => Dst { k: DstKind::Addr, name, mask: 0xf },
                _ => return self.fail(format!("'{}' cannot be written", t.s), &t),
            };
        }
        dst.mask = self.parse_mask()?;
        if dst.k == DstKind::Out {
            self.prog.outputs.insert(dst.name.clone());
        }
        Ok(dst)
    }

    /// An address register operand without swizzle (ARA, PUSHA).
    pub(crate) fn addr_operand(&mut self, op_name: &str) -> PResult<Src> {
        let at = self.ident()?;
        let name = match self.syms.get(&at.s) {
            Some(Sym::Addr(name)) => name.clone(),
            _ => return self.fail(format!("'{}' is not an address register", at.s), &at),
        };
        if self.is(".", 0) {
            return self.fail_here(format!("{} takes an address register without swizzle", op_name));
        }
        Ok(Src { op: Operand::Addr(name), neg: false, swz: vec![0, 1, 2, 3], abs: false })
    }

    // -- statements -----------------------------------------------------------
    fn run(&mut self) -> PResult<()> {
        let mut saw_statement = false;
        let mut branch_refs: Vec<(String, Tok)> = Vec::new();
        loop {
            let t = self.peek(0).clone();
            if t.t == TokKind::Eof {
                return self.fail_here("missing END");
            }
            if t.t != TokKind::Id {
                return self.fail_here(format!("unexpected '{}'", t.s));
            }
            if t.s == "END" {
                self.next();
                break;
            }
            if t.s == "OPTION" {
                if saw_statement {
                    return self.fail("options must come before other statements", &t);
                }
                self.next();
                self.option_statement()?;
                continue;
            }
            saw_statement = true;
            // NV_vertex_program2 branch labels ("name:"), in their own name space.
            if self.vp_nv() && self.is(":", 1) {
                self.next();
                self.next();
                if self.prog.labels.contains_key(&t.s) {
                    return self.fail(format!("duplicate label '{}'", t.s), &t);
                }
                let at = self.prog.instrs.len();
                self.prog.labels.insert(t.s.clone(), at);
                continue;
            }
            // NV_fragment_program: SHORT / LONG precision of temporaries and outputs (no effect: all are 32-bit floats).
            if self.nv
                && self.kind == ArbKind::Fp
                && (t.s == "SHORT" || t.s == "LONG")
                && (self.peek(1).s == "TEMP" || self.peek(1).s == "OUTPUT")
            {
                self.next();
                continue;
            }
            match t.s.as_str() {
                "TEMP" | "ADDRESS" => self.temp_statement(&t)?,
                "ATTRIB" => self.attrib_statement()?,
                "PARAM" => self.param_statement()?,
                "OUTPUT" => {
                    self.next();
                    let n = self.ident()?;
                    self.expect("=")?;
                    let b = self.peek(0).clone();
                    if b.s != "result" {
                        return self.fail("invalid output binding", &b);
                    }
                    self.next();
                    let g = self.result_binding()?;
                    self.declare(&n, Sym::Out(g))?;
                    self.expect(";")?;
                }
                "ALIAS" => {
                    self.next();
                    let n = self.ident()?;
                    self.expect("=")?;
                    let target = self.ident()?;
                    let Some(s) = self.syms.get(&target.s).cloned() else {
                        return self.fail(format!("undefined variable '{}'", target.s), &target);
                    };
                    self.declare(&n, s)?;
                    self.expect(";")?;
                }
                _ => self.instruction(&t, &mut branch_refs)?,
            }
        }
        self.finish(&branch_refs)
    }

    fn option_statement(&mut self) -> PResult<()> {
        let o = self.ident()?;
        let mut allowed = options(self.kind).contains(&o.s.as_str()) && (o.s != "ARB_fragment_program_shadow" || self.opts.shadow);
        if o.s.starts_with("NV_") && !self.opts.nv {
            allowed = false;
        }
        // Shadow targets in vertex programs: with NV_vertex_program3 (vertex texture lookups).
        if self.kind == ArbKind::Vp && o.s == "ARB_fragment_program_shadow" && self.prog.nv != NvMode::Vp3 {
            allowed = false;
        }
        if !allowed {
            return self.fail(format!("unknown option '{}'", o.s), &o);
        }
        if o.s.starts_with("ARB_fog_") {
            if !self.fog_opt.is_empty() && self.fog_opt != o.s {
                return self.fail("conflicting fog options", &o);
            }
            self.fog_opt = o.s.clone();
        }
        if o.s.starts_with("ARB_precision_hint_") {
            if !self.prec_opt.is_empty() && self.prec_opt != o.s {
                return self.fail("conflicting precision hints", &o);
            }
            self.prec_opt = o.s.clone();
        }
        if o.s.starts_with("NV_") {
            self.enable_nv(&o.s);
        }
        // ATI_draw_buffers: the same option as ARB_draw_buffers.
        self.prog.options.insert(if o.s == "ATI_draw_buffers" { "ARB_draw_buffers".to_string() } else { o.s.clone() });
        self.expect(";")?;
        Ok(())
    }

    fn temp_statement(&mut self, t: &Tok) -> PResult<()> {
        self.next();
        let is_temp = t.s == "TEMP";
        if !is_temp && self.kind != ArbKind::Vp {
            return self.fail("ADDRESS registers exist only in vertex programs", t);
        }
        loop {
            let n = self.ident()?;
            self.declare(&n, if is_temp { Sym::Temp(n.s.clone()) } else { Sym::Addr(n.s.clone()) })?;
            if is_temp {
                self.prog.temps.push(n.s);
            } else {
                self.prog.addrs.push(n.s);
            }
            if self.is(",", 0) {
                self.next();
            } else {
                break;
            }
        }
        if self.prog.addrs.len() > ARB_LIMITS.max_address {
            return self.fail("too many address registers", t);
        }
        if self.prog.temps.len() > ARB_LIMITS.max_temps {
            return self.fail("too many temporaries", t);
        }
        self.expect(";")?;
        Ok(())
    }

    fn attrib_statement(&mut self) -> PResult<()> {
        self.next();
        let n = self.ident()?;
        self.expect("=")?;
        let b = self.peek(0).clone();
        if b.s != (if self.kind == ArbKind::Vp { "vertex" } else { "fragment" }) {
            return self.fail("invalid attribute binding", &b);
        }
        self.next();
        let (expr, key) = self.attrib_binding(&b)?;
        if !self.attrib_keys.contains(&key) {
            self.attrib_keys.insert(key.clone());
            self.prog.counts.attribs += 1;
        }
        self.declare(&n, Sym::Attrib { expr, key })?;
        self.expect(";")?;
        Ok(())
    }

    fn param_statement(&mut self) -> PResult<()> {
        self.next();
        let n = self.ident()?;
        if self.is("[", 0) {
            self.next();
            let mut size: Option<f64> = None;
            if !self.is("]", 0) {
                let st = self.peek(0).clone();
                let sz = self.int_tok()?;
                if sz <= 0.0 {
                    return self.fail("invalid parameter array size", &st);
                }
                size = Some(sz);
            }
            self.expect("]")?;
            self.expect("=")?;
            self.expect("{")?;
            let mut entries: Vec<ParamValue> = Vec::new();
            loop {
                entries.extend(self.param_items(true)?);
                if self.is(",", 0) {
                    self.next();
                } else {
                    break;
                }
            }
            let close = self.peek(0).clone();
            self.expect("}")?;
            if size.is_some_and(|s| s != entries.len() as f64) {
                return self.fail("parameter array size mismatch", &close);
            }
            let count = entries.len();
            let arr: ParamArrayRef = Rc::new(RefCell::new(ParamArray { name: n.s.clone(), entries, relative: false }));
            self.declare(&n, Sym::Array(arr.clone()))?;
            self.prog.arrays.push(arr);
            self.prog.counts.params += count;
        } else {
            self.expect("=")?;
            let v = self.param_items(false)?;
            let first = v.into_iter().next().unwrap_or(ParamValue::Const([0.0; 4]));
            self.declare(&n, Sym::Param(first))?;
            self.prog.counts.params += 1;
        }
        self.expect(";")?;
        Ok(())
    }

    /// Checks after the END statement.
    fn finish(&mut self, branch_refs: &[(String, Tok)]) -> PResult<()> {
        for (label, tok) in branch_refs {
            if !self.prog.labels.contains_key(label) {
                return self.fail(format!("undefined label '{}'", label), tok);
            }
        }
        let first = self.toks[0].clone();
        if self.kind == ArbKind::Vp {
            // A program may not bind a conventional attribute together with the generic attribute it may alias.
            for c in &self.conventional {
                let g = if let Some(rest) = c.strip_prefix("texcoord") {
                    Some(8 + jsnum::number(rest) as usize)
                } else {
                    aliased_generic(c)
                };
                if let Some(g) = g {
                    if self.generic.contains(&g) {
                        return self.fail(format!("vertex.{} and vertex.attrib[{}] may alias", c, g), &first);
                    }
                }
            }
        }
        // A relatively addressed array may not bind the same parameter twice.
        for arr in &self.rel_arrays {
            let arr = arr.borrow();
            let mut seen: HashSet<String> = HashSet::new();
            for e in &arr.entries {
                let key = match e {
                    ParamValue::Const(_) => continue,
                    ParamValue::State { key, .. } => format!("s:{}", key),
                    ParamValue::Env(i) => format!("env:{}", i),
                    ParamValue::Local(i) => format!("local:{}", i),
                };
                if !seen.insert(key) {
                    return self.fail(format!("'{}' binds a parameter more than once", arr.name), &first);
                }
            }
        }
        for ins in &self.prog.instrs {
            if ins.tex.is_some() {
                self.prog.counts.tex += 1;
            } else {
                self.prog.counts.alu += 1;
            }
        }
        self.prog.counts.instructions = self.prog.instrs.len();
        self.prog.counts.temps = self.prog.temps.len();
        self.prog.counts.address = self.prog.addrs.len();
        if self.prog.instrs.len() > ARB_LIMITS.max_instructions {
            return self.fail("too many instructions", &first);
        }
        if self.prog.counts.params > ARB_LIMITS.max_params {
            return self.fail("too many parameters", &first);
        }
        Ok(())
    }
}

/// `s.replace(/[01]$/, '')`.
fn strip_cc_digit(s: &str) -> &str {
    s.strip_suffix(['0', '1']).unwrap_or(s)
}
