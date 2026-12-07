//! Functions: function emission, hoisting, output helpers, structured control flow.
//! Ports `src/spirv/frontend/control-flow.ts`.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexMap;

use crate::error::CompileError;
use crate::spirv::spirv::{Instruction, Op, StorageClass as SC};
use crate::translator::symbols::Handle;
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    Break,
    Continue,
    LoopBreak,
}

impl Exit {
    fn as_str(self) -> &'static str {
        match self {
            Exit::Break => "break",
            Exit::Continue => "continue",
            Exit::LoopBreak => "loopbreak",
        }
    }
}

fn mark(
    id: u32,
    block: u32,
    depth: u32,
    def_block: &HashMap<u32, u32>,
    textual: &HashMap<u32, Instruction>,
    hoist: &mut HashSet<u32>,
) {
    let Some(d) = def_block.get(&id) else { return };
    if *d == block {
        return;
    }
    if let Some(tx) = textual.get(&id) {
        if depth > 32 {
            return;
        }
        for x in tx.w.sub(2) {
            mark(*x, block, depth + 1, def_block, textual, hoist);
        }
        return;
    }
    hoist.insert(id);
}

/// The most pairs of images and samplers, each indexed at run time by an index of its own, that a lookup chooses among.
const MAX_PAIRED_HANDLES: usize = 1024;

impl SpirvFrontend {
    // ===========================================================================
    // Functions

    pub(crate) fn emit_function(&mut self, f: &Rc<SpvFn>, is_main: bool) -> R<()> {
        let (name, binds) = match self.alias_variant_of.take() {
            Some((name, binds)) => (name, binds),
            None => (self.fn_name(f.id), Vec::new()),
        };
        self.cur = FnState {
            fn_: f.clone(),
            out: Vec::new(),
            depth: 1,
            hoist: HashSet::new(),
            hoist_decls: IndexMap::new(),
            loops: Vec::new(),
            breakables: Vec::new(),
            in_continuing: false,
            is_main,
            diverged: false,
            ret: f.ret,
            park: None,
            pred: self.sg_fns.contains(&f.id),
            pbreak: Vec::new(),
            plb: Vec::new(),
            pcont: Vec::new(),
        };
        self.values = self.global_vals.clone();
        self.compute_hoisting(f)?;
        let mut params: Vec<String> = Vec::new();
        for (k, (pid, ptype)) in f.params.iter().enumerate() {
            // (A parameter that is another parameter, or a module-scope variable, in the copy for a call with aliasing pointers.)
            match binds.get(k) {
                Some(super::alias_params::ParamBind::Same(j)) => {
                    if let Some(v) = f.params.get(*j).and_then(|p| self.values.get(&p.0)).cloned() {
                        self.values.insert(*pid, v);
                    }
                    continue;
                }
                Some(super::alias_params::ParamBind::Global(g)) => {
                    if let Some(v) = self.global_vals.get(g).cloned() {
                        self.values.insert(*pid, v);
                    }
                    continue;
                }
                _ => {}
            }
            let t = self.t(*ptype)?;
            let pn = format!("a{pid}");
            if let SType::Pointer { sc, pointee } = &t {
                if self.is_dyn_ptr_type(*ptype) {
                    params.push(format!("{pn}: u32"));
                    let p = self.vp_ptr(&pn, *ptype)?;
                    self.values.insert(*pid, Val::Ptr(p));
                    continue;
                }
                // (An untyped pointer is to the image or sampler the calls pass.)
                let pointee = &(if *pointee == UNTYPED && *sc == SC::UniformConstant { self.untyped_opaque_param(*pid).unwrap_or(*pointee) } else { *pointee });
                if self.is_opaque_type(*pointee) {
                    if let Some(p) = self.folded_param(*pid) {
                        self.values.insert(*pid, Val::Ptr(p));
                        continue;
                    }
                    if let Some(mut p) = self.folded_array_param(*pid, *ptype) {
                        params.push(format!("{pn}_i: i32"));
                        p.ty = *pointee;
                        p.dyn_ = Some(format!("{pn}_i"));
                        self.values.insert(*pid, Val::Ptr(p));
                        continue;
                    }
                    let (names, h) = self.opaque_param(*pid, *pointee)?;
                    params.extend(names);
                    let mut p = Ptr::new(PKind::Handles, "", rep_nat(), *pointee);
                    p.handles = Some(h.handles);
                    p.handle_type = Some(h.gt);
                    self.values.insert(*pid, Val::Ptr(p));
                    continue;
                }
                let as_ = match *sc {
                    SC::Function => "function",
                    SC::Private => "private",
                    SC::Workgroup => "workgroup",
                    SC::StorageBuffer => "storage, read_write",
                    SC::Uniform => "uniform",
                    _ => return fail("unsupported pointer parameter"),
                };
                params.push(format!("{pn}: ptr<{as_}, {}>", self.wt(*pointee)?));
                self.values.insert(*pid, Val::Ptr(Ptr::reference(format!("(*{pn})"), rep_nat(), *pointee)));
            } else if self.is_opaque_type(*ptype) {
                if let Some(Ptr { handle_type: Some(gt), handles: Some(handles), .. }) = self.folded_param(*pid) {
                    self.values.insert(*pid, Val::Handle(HandleVal { gt, handles, dyn_: None }));
                    continue;
                }
                if let Some(Ptr { handle_type: Some(gt), handles: Some(handles), .. }) = self.folded_array_param(*pid, *ptype) {
                    params.push(format!("{pn}_i: i32"));
                    self.values.insert(*pid, Val::Handle(HandleVal { gt, handles, dyn_: Some(format!("{pn}_i")) }));
                    continue;
                }
                let (names, h) = self.opaque_param(*pid, *ptype)?;
                params.extend(names);
                self.values.insert(*pid, Val::Handle(h));
            } else {
                params.push(format!("{pn}: {}", self.wt(*ptype)?));
                self.values.insert(*pid, Val::Expr(pn));
            }
        }
        // Function-scope variables.
        let mut var_lines: Vec<String> = Vec::new();
        for v in &f.vars {
            let pt = self.t(v.w[0])?;
            let vn = self.var_name(v.w[1], "v");
            // (`pt.pointee` of a non-pointer type is `undefined`)
            let SType::Pointer { pointee, .. } = pt else { return fail("unknown type id undefined") };
            let init = match v.w.get(3) {
                Some(i) if self.is_dyn_ptr_type(pointee) => format!(" = {}", self.vp_operand(*i)?),
                Some(i) => format!(" = {}", self.operand_code(*i)?),
                None => String::new(),
            };
            var_lines.push(format!("  var {vn}: {}{init};", self.wt(pointee)?));
            self.values.insert(v.w[1], Val::Ptr(Ptr::reference(vn, rep_nat(), pointee)));
        }
        let pred = self.cur.pred;
        let ret_void = matches!(self.t(f.ret)?, SType::Void);
        if pred {
            // (The invocations that run the function are those active at the call; a value returned is kept until the end.)
            self.tr.sg_pred_state();
            self.emit("let _wsg_e = _wsg_act;");
            if !ret_void {
                let t = self.wt(f.ret)?;
                self.cur.hoist_decls.insert("_wsg_rv".to_string(), format!("var _wsg_rv: {t};"));
            }
        }
        if let Some(b0) = f.blocks.first() {
            self.emit_from(b0.label, -1)?;
        }
        if pred {
            self.emit("_wsg_act = _wsg_e && !_wsg_dead;");
            if !ret_void {
                self.emit("return _wsg_rv;");
            }
        }
        let ret_t = if ret_void { String::new() } else { format!(" -> {}", self.wt(f.ret)?) };
        let pro: Vec<String> = if is_main { self.main_prologue.iter().map(|l| format!("  {l}")).collect() } else { Vec::new() };
        let mut lines: Vec<String> = vec![format!("fn {name}({}){ret_t} {{", params.join(", "))];
        lines.extend(var_lines);
        lines.extend(self.cur.hoist_decls.values().map(|d| format!("  {d}")));
        lines.extend(pro);
        // (Only a main with a barrier, its own or in a function it calls: nothing else needs uniform control flow.)
        let mut body: Vec<String> = Vec::new();
        let main_barriers = is_main && f.blocks.iter().any(|b| b.body.iter().any(|i| i.op == Op::ControlBarrier || i.op == Op::FunctionCall && self.barrier_fns.contains(&i.w[2])));
        if main_barriers && self.workgroup_uniform_inputs() {
            // The inputs that are the same in the whole workgroup (`WORKGROUP_UNIFORM_INPUTS`): main reads them from copies made
            // from the one load WGSL's analysis takes as uniform, where main begins (uniform control flow), so that a barrier
            // behind a condition on them is accepted (vkQuake's SSAO: `if (gl_SubgroupSize >= 16) { ... return; }` or a return
            // for the workgroups past the image's edge, before a barrier). (A built-in's pointer is made once for the module,
            // so the reads of main are renamed here; the other functions keep the private variables.)
            let mut renames: Vec<(String, String)> = Vec::new();
            for name in super::globals::WORKGROUP_UNIFORM_INPUTS {
                let decl = format!("var<private> {name}: ");
                let Some(wt) = self.global_decls.iter().find_map(|d| d.strip_prefix(decl.as_str()).and_then(|t| t.strip_suffix(';')).map(str::to_string)) else { continue };
                if !self.cur.out.iter().any(|l| rename_word(l, name, "\u{0}") != *l) {
                    continue;
                }
                let (w, u) = (format!("_wwgu_w_{name}"), format!("_wwgu_{name}"));
                self.global_decls.push(format!("var<workgroup> {w}: {wt};"));
                body.push(format!("  {w} = {name};"));
                body.push(format!("  var {u}: {wt} = workgroupUniformLoad(&{w});"));
                renames.push((name.to_string(), u));
            }
            body.extend(self.cur.out.iter().map(|l| renames.iter().fold(l.clone(), |l, (from, to)| rename_word(&l, from, to))));
        } else {
            body.extend(self.cur.out.iter().cloned());
        }
        // Without what can never run (a WGSL compiler warns about each such statement: the structured control flow of SPIR-V
        // leaves code after a selection whose branches all return), and a return at the end only where it can be reached.
        let (body, falls_through) = crate::wgsl_reach::strip_lines(&body);
        lines.extend(body);
        if !ret_t.is_empty() && falls_through {
            lines.push(format!("  return {}();", self.wt(f.ret)?));
        }
        lines.push("}".into());
        self.fn_texts.push(lines.join("\n"));
        Ok(())
    }

    pub(crate) fn compute_hoisting(&mut self, f: &Rc<SpvFn>) -> R<()> {
        // A block that holds a barrier a selection defers is more than one for the values it uses: what follows the barrier is emitted
        // after the selection (see `emit_parked_selection`), so a value of the part before it that the part after it uses is a variable.
        let split = self.parkable_barrier_blocks();
        let segment = |label: u32, n: u32| if split.contains(&label) { label | n.min(15) << 28 } else { label };
        let barriers: HashMap<u32, u32> = f.blocks.iter().map(|b| (b.label, b.body.iter().filter(|i| i.op == Op::ControlBarrier).count() as u32)).collect();
        let mut def_block: HashMap<u32, u32> = HashMap::new();
        let mut textual: HashMap<u32, Instruction> = HashMap::new();
        for b in &f.blocks {
            let mut met = 0;
            for i in b.phis.iter().chain(b.body.iter()) {
                if i.op == Op::ControlBarrier {
                    met += 1;
                }
                if !has_result(i.op) {
                    continue;
                }
                def_block.insert(i.w[1], segment(b.label, met));
                if self.is_textual_type(i.w[0]) && !self.is_vp_value_inst(i) {
                    textual.insert(i.w[1], i.clone());
                }
            }
        }
        let mut hoist = std::mem::take(&mut self.cur.hoist);
        for b in &f.blocks {
            for phi in &b.phis {
                let mut k = 2;
                while k + 1 < phi.w.len() {
                    // (A phi takes its value at the end of the block it comes from.)
                    mark(phi.w[k], segment(phi.w[k + 1], barriers.get(&phi.w[k + 1]).copied().unwrap_or(0)), 0, &def_block, &textual, &mut hoist);
                    k += 2;
                }
            }
            let mut met = 0;
            for i in &b.body {
                let start = if has_result(i.op) { 2 } else { 0 };
                for x in i.w.sub(start) {
                    mark(*x, segment(b.label, met), 0, &def_block, &textual, &mut hoist);
                }
                if i.op == Op::ControlBarrier {
                    met += 1;
                }
            }
            for x in b.term.w.iter() {
                mark(*x, segment(b.label, met), 0, &def_block, &textual, &mut hoist);
            }
            if let Some(m) = &b.merge {
                for x in m.w.iter() {
                    mark(*x, segment(b.label, met), 0, &def_block, &textual, &mut hoist);
                }
            }
        }
        self.cur.hoist = hoist;
        Ok(())
    }

    // -- output helpers -----------------------------------------------------------

    pub(crate) fn emit(&mut self, line: &str) {
        let pad = "  ".repeat(self.cur.depth);
        for l in line.split('\n') {
            self.cur.out.push(format!("{pad}{l}"));
        }
    }

    pub(crate) fn def(&mut self, id: u32, ty: u32, code: &str) -> R<()> {
        let name = format!("v{id}");
        let narrowed = if self.exact_result == Some(id) { code.to_string() } else { self.normalize_narrow(ty, code) };
        let narrowed = self.flush_denormals(ty, &narrowed);
        let code = narrowed.as_str();
        if self.cur.hoist.contains(&id) {
            if !self.cur.hoist_decls.contains_key(&name) {
                let d = format!("var {name}: {};", self.wt(ty)?);
                self.cur.hoist_decls.insert(name.clone(), d);
            }
            if self.cur.pred {
                // (An inactive invocation keeps the value it had: the code runs, the variable is not set.)
                let t = self.tr.fresh("sgd");
                self.emit(&format!("let {t} = {code};"));
                self.emit(&format!("if (_wsg_act) {{ {name} = {t}; }}"));
            } else {
                self.emit(&format!("{name} = {code};"));
            }
        } else {
            self.emit(&format!("let {name} = {code};"));
        }
        self.values.insert(id, Val::Expr(name));
        Ok(())
    }

    pub(crate) fn operand_code(&mut self, id: u32) -> R<String> {
        if let Some(v) = self.values.get(&id) {
            return match v {
                Val::Expr(c) => Ok(c.clone()),
                // A pointer stored in a composite or passed as a value is its encoding.
                Val::Ptr(p) if self.result_types.get(&id).is_some_and(|t| self.is_dyn_ptr_type(*t)) => {
                    let p = p.clone();
                    self.vp_enc(&p)
                }
                _ => fail(format!("id {id} is not a value")),
            };
        }
        if self.consts.contains_key(&id) {
            return self.const_code(id);
        }
        if let Some(u) = self.undefs.get(&id).copied() {
            if !self.has_value_form(u) {
                return fail(format!("id {id} is undefined, and its type cannot be held in a value"));
            }
            return Ok(format!("{}()", self.wt(u)?));
        }
        fail(format!("use of undefined id {id}"))
    }

    /// A `return` that leaves the current function whatever it returns (a function with a value returns the zero value).
    pub(crate) fn emit_default_return(&mut self) -> R<()> {
        let ret = self.cur.ret;
        if matches!(self.t(ret)?, SType::Void) {
            self.emit("return;");
        } else {
            let v = self.wt(ret)?;
            self.emit(&format!("return {v}();"));
        }
        Ok(())
    }

    pub(crate) fn type_of(&self, id: u32) -> R<u32> {
        match self.result_types.get(&id) {
            Some(t) => Ok(*t),
            None => fail(format!("unknown type of id {id}")),
        }
    }

    pub(crate) fn ptr_of(&self, id: u32) -> R<Ptr> {
        match self.values.get(&id) {
            Some(Val::Ptr(p)) => Ok(p.clone()),
            _ => fail(format!("id {id} is not a pointer")),
        }
    }

    /// The texture of `img` with the sampler of `smp`: a sampled image made of a separate image and sampler. An array
    /// of either pairs with the other's one element (or an array of the same length, indexed alike).
    pub(crate) fn pair_handles(&mut self, img: &HandleVal, smp: &HandleVal) -> R<HandleVal> {
        if img.handles.first().is_some_and(|x| x.is_bindless()) {
            return self.bindless_pair(img, smp);
        }
        // Both indexed at run time, by different indices: every image with every sampler, the index of the pair `image * samplers
        // + sampler`.
        if let (Some(a), Some(b)) = (&img.dyn_, &smp.dyn_) {
            if a != b {
                let (n, m) = (img.handles.len(), smp.handles.len());
                if n * m > MAX_PAIRED_HANDLES {
                    return fail("an image and a sampler indexed dynamically by different indices have too many combinations");
                }
                let handles = (0..n * m).map(|k| Handle { tex: img.handles[k / m].tex.clone(), smp: smp.handles[k % m].smp.clone(), layer: img.handles[k / m].layer }).collect();
                return Ok(HandleVal { gt: img.gt.clone(), handles, dyn_: Some(format!("(({a}) * {m}i + ({b}))")) });
            }
        }
        let n = img.handles.len().max(smp.handles.len());
        let pick = |hs: &[Handle], i: usize| if hs.len() == 1 { hs[0].clone() } else { hs[i].clone() };
        if (img.handles.len() != 1 && img.handles.len() != n) || (smp.handles.len() != 1 && smp.handles.len() != n) {
            return fail("an image array and a sampler array of different lengths cannot be combined");
        }
        let dyn_ = match (&img.dyn_, &smp.dyn_) {
            (Some(a), _) | (_, Some(a)) => Some(a.clone()),
            _ => None,
        };
        let handles = (0..n).map(|i| Handle { tex: pick(&img.handles, i).tex, smp: pick(&smp.handles, i).smp, layer: pick(&img.handles, i).layer }).collect();
        Ok(HandleVal { gt: img.gt.clone(), handles, dyn_ })
    }

    pub(crate) fn handle_of(&self, id: u32) -> R<HandleVal> {
        match self.values.get(&id) {
            Some(Val::Handle(h)) => Ok(h.clone()),
            _ => fail(format!("id {id} is not an image/sampler")),
        }
    }

    /// Value of `id` reinterpreted with scalar kind `k` (int <-> uint bitcast). TS `as`.
    pub(crate) fn as_kind(&mut self, id: u32, k: ScalarKind) -> R<String> {
        self.as_kind_opt(id, Some(k))
    }

    /// `as(id, k)` where `k` may be `null` (`scalarKindOf(..)!` of an unknown type): the value unchanged.
    pub(crate) fn as_kind_opt(&mut self, id: u32, k: Option<ScalarKind>) -> R<String> {
        let code = self.operand_code(id)?;
        let t = self.type_of(id)?;
        let sk = self.scalar_kind_of(t);
        if sk == k || sk.is_none() {
            return Ok(code);
        }
        let is_int = |x: Option<ScalarKind>| x == Some(ScalarKind::Int) || x == Some(ScalarKind::Uint);
        if is_int(sk) && is_int(k) {
            // A narrow integer read with the other signedness is widened that way.
            if let Some(c) = self.narrow_reinterpret(&code, t, k.unwrap_or(ScalarKind::Uint)) {
                return Ok(c);
            }
            return Ok(format!("bitcast<{}>({code})", self.wt_kind(t, k.unwrap_or(ScalarKind::Float))?));
        }
        Ok(code)
    }

    /// WGSL type with the shape of `t` and scalar kind `k`.
    pub(crate) fn wt_kind(&self, t: u32, k: ScalarKind) -> R<String> {
        let s = match k {
            ScalarKind::Float => "f32",
            ScalarKind::Int => "i32",
            ScalarKind::Uint => "u32",
            _ => "bool",
        };
        let n = self.comp_count(t)?;
        Ok(if n == 1 { s.to_string() } else { format!("vec{n}<{s}>") })
    }

    /// Convert `code` of kind `from` to the result type (bitcast between int and uint).
    pub(crate) fn to_result(&mut self, code: &str, from: ScalarKind, rt: u32) -> R<String> {
        self.to_result_opt(code, Some(from), rt)
    }

    /// `toResult(code, from, rt)` where `from` may be `null`.
    pub(crate) fn to_result_opt(&mut self, code: &str, from: Option<ScalarKind>, rt: u32) -> R<String> {
        let k = self.scalar_kind_of(rt);
        if k == from || k.is_none() {
            return Ok(code.to_string());
        }
        let is_int = |x: Option<ScalarKind>| x == Some(ScalarKind::Int) || x == Some(ScalarKind::Uint);
        if is_int(k) && is_int(from) {
            return Ok(format!("bitcast<{}>({code})", self.wt(rt)?));
        }
        Ok(format!("{}({code})", self.wt(rt)?))
    }

    // -- structured control flow ------------------------------------------------------

    pub(crate) fn block(&self, label: u32) -> R<Rc<Block>> {
        match self.cur.fn_.by_label.get(&label) {
            Some(b) => Ok(b.clone()),
            None => fail(format!("missing block {label}")),
        }
    }

    pub(crate) fn exit_to(&self, label: u32) -> Option<Exit> {
        let st = &self.cur;
        let b = st.breakables.last();
        if let Some(b) = b {
            if b.kind == BKind::Switch && label == b.merge {
                return Some(Exit::Break);
            }
        }
        if let Some(l) = st.loops.last() {
            if !st.in_continuing {
                if label == l.cont {
                    return Some(Exit::Continue);
                }
                if label == l.merge {
                    return Some(if matches!(b, Some(b) if b.kind == BKind::Loop) { Exit::Break } else { Exit::LoopBreak });
                }
            }
        }
        None
    }

    pub(crate) fn emit_exit(&mut self, x: Exit) -> R<()> {
        if self.cur.pred {
            // The invocation leaves the construct: it is inactive up to where the construct ends, which takes it back.
            let flag = match x {
                Exit::Continue => self.cur.pcont.last(),
                Exit::LoopBreak => self.cur.plb.last(),
                Exit::Break => self.cur.pbreak.last(),
            };
            let Some(flag) = flag.cloned() else { return fail("internal: a predicated exit outside of its construct") };
            self.emit(&format!("{flag} = {flag} || _wsg_act;"));
            self.emit("_wsg_act = false;");
            return Ok(());
        }
        if x == Exit::LoopBreak {
            let fresh_needed = match self.cur.breakables.last() {
                Some(b) if b.kind == BKind::Switch => b.flag.is_none(),
                _ => return fail("internal: loop break outside of a switch"),
            };
            if fresh_needed {
                let f = self.tr.fresh("brk");
                if let Some(b) = self.cur.breakables.last_mut() {
                    b.flag = Some(f);
                }
            }
            let flag = self.cur.breakables.last().and_then(|b| b.flag.clone()).unwrap_or_default();
            self.emit(&format!("{flag} = true;"));
            self.emit("break;");
            return Ok(());
        }
        self.emit(&format!("{};", x.as_str()));
        Ok(())
    }

    pub(crate) fn emit_from(&mut self, label: u32, stop: i64) -> R<()> {
        let mut cur: Option<u32> = Some(label);
        let mut guard = 0;
        while let Some(c) = cur {
            if c as i64 == stop {
                break;
            }
            guard += 1;
            if guard > 100000 {
                return fail("control flow too complex");
            }
            if let Some(x) = self.exit_to(c) {
                self.emit_exit(x)?;
                return Ok(());
            }
            let b = self.block(c)?;
            if matches!(&b.merge, Some(m) if m.op == Op::LoopMerge) {
                cur = Some(self.emit_loop(&b)?);
                continue;
            }
            cur = self.emit_block(&b, stop)?;
        }
        Ok(())
    }

    pub(crate) fn emit_loop(&mut self, b: &Rc<Block>) -> R<u32> {
        self.enter()?;
        let r = if self.cur.pred { self.pred_loop(b) } else { self.emit_loop_inner(b) };
        self.leave();
        r
    }

    fn emit_loop_inner(&mut self, b: &Rc<Block>) -> R<u32> {
        let m = b.merge.as_ref().unwrap();
        let merge = m.w[0];
        let cont = m.w[1];
        self.emit("loop {");
        self.cur.depth += 1;
        // The shader clock moves with the work: each iteration is a tick of the invocation's count.
        if self.clock_used {
            let _ = self.tr.clock_function()?;
            self.emit("_w_clock_ticks = _w_clock_ticks + 1u;");
        }
        let saved = self.cur.in_continuing;
        self.cur.in_continuing = false;
        self.cur.loops.push(LoopInfo { header: b.label, merge, cont });
        self.cur.breakables.push(Breakable { kind: BKind::Loop, merge, flag: None });
        // WGSL refuses a loop that does not exit, and SPIR-V has them: no branch leads to the merge block of the loop. It
        // never leaves by this break.
        if !self.is_branch_target(merge) {
            self.emit("if (false) { break; }");
        }
        // The driver's compiler takes a long chain of loops nested in each other with constant bounds for a nest to unroll
        // and compiles it for minutes (35 loops of one pass each): a bound it cannot see breaks the chain every 8 loops. (The
        // first integer comparison of the loop is its condition, in the header block or in the one the header branches to.)
        self.opaque_bound = self.cur.loops.len() % 8 == 0;
        let next = self.emit_block(b, cont as i64)?;
        if let Some(n) = next {
            if n != cont {
                self.emit_from(n, cont as i64)?;
            }
        }
        if cont != b.label {
            self.emit("continuing {");
            self.cur.depth += 1;
            self.cur.in_continuing = true;
            self.emit_from(cont, b.label as i64)?;
            self.cur.in_continuing = false;
            self.cur.depth -= 1;
            self.emit("}");
        }
        self.opaque_bound = false;
        self.cur.loops.pop();
        self.cur.breakables.pop();
        self.cur.in_continuing = saved;
        self.cur.depth -= 1;
        self.emit("}");
        Ok(merge)
    }

    /// Whether a branch of the function leads to the block `label`.
    fn is_branch_target(&self, label: u32) -> bool {
        self.cur.fn_.blocks.iter().any(|b| {
            let w = &b.term.w;
            match b.term.op {
                Op::Branch => w[0] == label,
                Op::BranchConditional => w[1] == label || w[2] == label,
                Op::Switch => {
                    let wide = self.type_of(w[0]).is_ok_and(|t| self.is_int64(t));
                    w[1] == label || w.iter().skip(2 + if wide { 2 } else { 1 }).step_by(if wide { 3 } else { 2 }).any(|l| *l == label)
                }
                _ => false,
            }
        })
    }

    /// Finds the functions of `fns` that meet a barrier.
    pub(crate) fn find_barriers(&mut self, fns: &[Rc<SpvFn>]) {
        let mut found: HashSet<u32> = fns.iter().filter(|f| f.blocks.iter().any(|b| b.body.iter().any(|i| i.op == Op::ControlBarrier))).map(|f| f.id).collect();
        loop {
            let before = found.len();
            for f in fns {
                if !found.contains(&f.id) && f.blocks.iter().any(|b| b.body.iter().any(|i| i.op == Op::FunctionCall && found.contains(&i.w[2]))) {
                    found.insert(f.id);
                }
            }
            if found.len() == before {
                break;
            }
        }
        self.barrier_fns = found;
    }

    /// The blocks control that goes on from one of the blocks `arms` comes to before the merge `stop` (the exits of the loops and
    /// switches around lead out of the construct, and are left alone when `exits`).
    fn region(&self, arms: &[u32], stop: u32, exits: bool) -> Vec<Rc<Block>> {
        let mut out = Vec::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let mut todo: Vec<u32> = arms.to_vec();
        while let Some(l) = todo.pop() {
            if l == stop || exits && self.exit_to(l).is_some() || !seen.insert(l) {
                continue;
            }
            let Some(b) = self.cur.fn_.by_label.get(&l) else { continue };
            out.push(b.clone());
            let w = &b.term.w;
            match b.term.op {
                Op::Branch => todo.push(w[0]),
                Op::BranchConditional => todo.extend([w[1], w[2]]),
                Op::Switch => {
                    let wide = self.type_of(w[0]).is_ok_and(|t| self.is_int64(t));
                    todo.push(w[1]);
                    todo.extend(w.iter().skip(2 + if wide { 2 } else { 1 }).step_by(if wide { 3 } else { 2 }).copied());
                }
                _ => {}
            }
        }
        out
    }

    /// Whether control that goes on from one of the blocks `arms` meets a barrier before the merge `stop`.
    fn arms_meet_barrier(&self, arms: &[u32], stop: u32) -> bool {
        self.tr.barrier_stage()
            && self.region(arms, stop, true).iter().any(|b| b.body.iter().any(|i| i.op == Op::ControlBarrier || i.op == Op::FunctionCall && self.barrier_fns.contains(&i.w[2])))
    }

    /// Whether the barriers in the arms of a selection can follow it (see [`Self::emit_parked_selection`]): there are some, they are
    /// instructions of this function, and no loop or switch lies between the selection and them.
    fn parkable(&self, arms: &[u32], merge: u32) -> bool {
        if !self.tr.barrier_stage() {
            return false;
        }
        let mut found = false;
        for b in self.region(arms, merge, true) {
            if matches!(&b.merge, Some(m) if m.op == Op::LoopMerge) || b.term.op == Op::Switch {
                return false;
            }
            for i in &b.body {
                if i.op == Op::FunctionCall && self.barrier_fns.contains(&i.w[2]) {
                    return false;
                }
                found |= i.op == Op::ControlBarrier;
            }
        }
        found
    }

    /// The blocks of the function with a barrier that a selection may defer (the blocks the arms of a selection come to, whatever
    /// the loops around it: more than `parkable` takes).
    fn parkable_barrier_blocks(&self) -> HashSet<u32> {
        let mut out = HashSet::new();
        if !self.tr.barrier_stage() {
            return out;
        }
        for h in &self.cur.fn_.blocks {
            if matches!(&h.merge, Some(m) if m.op == Op::SelectionMerge) && h.term.op == Op::BranchConditional {
                let merge = h.merge.as_ref().map_or(0, |m| m.w[0]);
                for b in self.region(&[h.term.w[1], h.term.w[2]], merge, false) {
                    if b.body.iter().any(|i| i.op == Op::ControlBarrier) {
                        out.insert(b.label);
                    }
                }
            }
        }
        out
    }

    /// The condition of a selection with a barrier in an arm. SPIR-V has it the same in every invocation of the workgroup, which
    /// WGSL cannot see (it refuses a barrier behind a condition that may differ): it goes through the one load that is uniform.
    fn cond_before_barrier(&mut self, c: String, arms: &[u32], merge: u32) -> String {
        if !self.arms_meet_barrier(arms, merge) {
            return c;
        }
        let mut pre = Vec::new();
        let u = self.tr.uniform_cond(&c, &mut pre);
        for l in &pre {
            self.emit(l);
        }
        u
    }

    /// Phi copies for the edge from -> to (in a predicated function, made by the active invocations).
    pub(crate) fn emit_edge(&mut self, from: u32, to: u32) -> R<()> {
        if !self.cur.pred {
            return self.emit_edge_copies(from, to);
        }
        let mark = self.cur.out.len();
        self.cur.depth += 1;
        let r = self.emit_edge_copies(from, to);
        self.cur.depth -= 1;
        r?;
        if self.cur.out.len() > mark {
            let pad = "  ".repeat(self.cur.depth);
            self.cur.out.insert(mark, format!("{pad}if (_wsg_act) {{"));
            self.emit("}");
        }
        Ok(())
    }

    fn emit_edge_copies(&mut self, from: u32, to: u32) -> R<()> {
        let Some(tb) = self.cur.fn_.by_label.get(&to).cloned() else { return Ok(()) };
        if tb.phis.is_empty() {
            return Ok(());
        }
        struct Copy {
            phi: u32,
            ty: u32,
            val: u32,
        }
        let mut copies: Vec<Copy> = Vec::new();
        for phi in &tb.phis {
            let mut k = 2;
            while k + 1 < phi.w.len() {
                if phi.w[k + 1] == from {
                    copies.push(Copy { phi: phi.w[1], ty: phi.w[0], val: phi.w[k] });
                }
                k += 2;
            }
        }
        if copies.len() == 1 {
            let n = self.declare_phi(copies[0].phi, copies[0].ty)?;
            let v = self.phi_operand(copies[0].val, copies[0].ty)?;
            self.emit(&format!("{n} = {v};"));
            return Ok(());
        }
        let mut tmps = Vec::new();
        for c in &copies {
            let t = self.tr.fresh("e");
            let v = self.phi_operand(c.val, c.ty)?;
            self.emit(&format!("let {t} = {v};"));
            tmps.push(t);
        }
        for (i, c) in copies.iter().enumerate() {
            let n = self.declare_phi(c.phi, c.ty)?;
            self.emit(&format!("{n} = {};", tmps[i]));
        }
        Ok(())
    }

    /// The value a phi takes from `id`: a variable pointer is its encoding.
    fn phi_operand(&mut self, id: u32, ty: u32) -> R<String> {
        if self.is_dyn_ptr_type(ty) {
            self.vp_operand(id)
        } else {
            self.operand_code(id)
        }
    }

    fn declare_phi(&mut self, phi: u32, ty: u32) -> R<String> {
        let n = format!("ph{phi}");
        if !self.cur.hoist_decls.contains_key(&n) {
            let d = format!("var {n}: {};", self.wt(ty)?);
            self.cur.hoist_decls.insert(n.clone(), d);
        }
        Ok(n)
    }

    pub(crate) fn is_exit(&self, label: u32, stop: i64) -> bool {
        label as i64 == stop || self.exit_to(label).is_some()
    }

    pub(crate) fn emit_exit_or_stop(&mut self, label: u32, stop: i64) -> R<()> {
        if label as i64 == stop {
            return Ok(());
        }
        if let Some(x) = self.exit_to(label) {
            self.emit_exit(x)?;
        }
        Ok(())
    }

    pub(crate) fn emit_arm(&mut self, from: u32, target: u32, merge: u32) -> R<()> {
        self.emit_edge(from, target)?;
        if target != merge {
            self.emit_from(target, merge as i64)?;
        }
        Ok(())
    }

    /// Emit a block's instructions and terminator. Returns the label where control continues linearly, or None.
    /// `if (c) { arm } else { arm }` of the selection `b` ends, with the phi copies of the edges.
    fn emit_selection(&mut self, b: &Rc<Block>, c: &str, arms: [u32; 2], merge: u32) -> R<()> {
        self.emit(&format!("if ({c}) {{"));
        self.cur.depth += 1;
        self.emit_arm(b.label, arms[0], merge)?;
        self.cur.depth -= 1;
        let mark = self.cur.out.len();
        self.emit("} else {");
        self.cur.depth += 1;
        self.emit_arm(b.label, arms[1], merge)?;
        self.cur.depth -= 1;
        if self.cur.out.len() == mark + 1 {
            self.cur.out.pop();
        }
        self.emit("}");
        Ok(())
    }

    /// A selection with barriers in its arms. The barriers have to be in control flow that WGSL sees as the same for the whole
    /// workgroup, and a condition of the selection that differs between invocations (that no invocation reaches the barrier
    /// that way is what SPIR-V needs: all of them do, or none) is not one. The selection is emitted with its own conditions,
    /// then: an invocation that meets a barrier sets a flag and leaves the arm (also the code after the selections it is in), and
    /// after the selection the flag, through the one load that is uniform, tells whether the workgroup goes on to the barrier,
    /// where the invocations that parked do the rest of the arm.
    fn emit_parked_selection(&mut self, b: &Rc<Block>, c: &str, arms: [u32; 2], merge: u32) -> R<Option<u32>> {
        self.cur.park = Some(Park { merges: vec![merge], sites: Vec::new() });
        let r = self.emit_selection(b, c, arms, merge);
        let Some(park) = self.cur.park.take() else { return fail("internal: the barriers of a selection are lost") };
        r?;
        for site in park.sites {
            let mut pre = Vec::new();
            let word = self.tr.uniform_word(&format!("select(0u, 1u, {})", site.flag), &mut pre);
            for l in &pre {
                self.emit(l);
            }
            self.emit(&format!("if ({word} != 0u) {{"));
            self.cur.depth += 1;
            self.emit_inst_leader(&site.block.body[site.at].clone())?;
            // The rest of the block, then what follows each selection it was in, up to the end of the arm of the first.
            let rest = Rc::new(Block {
                label: site.block.label,
                phis: Vec::new(),
                body: site.block.body[site.at + 1..].to_vec(),
                merge: site.block.merge.clone(),
                term: site.block.term.clone(),
            });
            let innermost = site.merges.last().copied().unwrap_or(merge);
            if let Some(next) = self.emit_block(&rest, innermost as i64)? {
                self.emit_from(next, innermost as i64)?;
            }
            for j in (1..site.merges.len()).rev() {
                self.emit_from(site.merges[j], site.merges[j - 1] as i64)?;
            }
            self.cur.depth -= 1;
            self.emit("}");
            self.emit(&format!("{} = false;", site.flag));
        }
        Ok(Some(merge))
    }

    pub(crate) fn emit_block(&mut self, b: &Rc<Block>, stop: i64) -> R<Option<u32>> {
        // (A cyclic region the structurizer follows forever overflows the JS stack.)
        self.enter()?;
        let r = self.emit_block_inner(b, stop);
        self.leave();
        r
    }

    fn emit_block_inner(&mut self, b: &Rc<Block>, stop: i64) -> R<Option<u32>> {
        for phi in &b.phis {
            let n = format!("ph{}", phi.w[1]);
            if !self.cur.hoist_decls.contains_key(&n) {
                let d = format!("var {n}: {};", self.wt(phi.w[0])?);
                self.cur.hoist_decls.insert(n.clone(), d);
            }
            if self.is_dyn_ptr_type(phi.w[0]) {
                self.vp_define(phi.w[1], phi.w[0], &n)?;
            } else {
                self.def(phi.w[1], phi.w[0], &n)?;
            }
        }
        for (at, ins) in b.body.iter().enumerate() {
            if ins.op == Op::ControlBarrier && self.cur.park.is_some() {
                // (The invocation leaves the arm; the barrier and the rest of the arm follow the selection.)
                let flag = self.tr.fresh("park");
                self.cur.hoist_decls.insert(flag.clone(), format!("var {flag}: bool;"));
                self.emit(&format!("{flag} = true;"));
                if let Some(park) = self.cur.park.as_mut() {
                    if park.merges.last().map(|m| *m as i64) != Some(stop) {
                        return fail("a barrier in a selection that is not structured");
                    }
                    let merges = park.merges.clone();
                    park.sites.push(ParkSite { flag, block: b.clone(), at, merges });
                }
                return Ok(None);
            }
            self.emit_inst_leader(ins)?;
        }
        if self.cur.pred {
            return self.pred_terminator(b, stop);
        }
        let t = &b.term;
        let w = &t.w;
        match t.op {
            Op::Branch => {
                self.emit_edge(b.label, w[0])?;
                Ok(Some(w[0]))
            }
            Op::BranchConditional => {
                let c = self.operand_code(w[0])?;
                let (tt, ff) = (w[1], w[2]);
                let l = self.cur.loops.last().copied();
                if let Some(l) = l {
                    if self.cur.in_continuing
                        && b.merge.is_none()
                        && ((tt == l.header && ff == l.merge) || (ff == l.header && tt == l.merge))
                    {
                        self.emit_edge(b.label, l.header)?;
                        self.emit_edge(b.label, l.merge)?;
                        self.emit(&format!("break if {};", if tt == l.header { format!("!({c})") } else { c }));
                        return Ok(None);
                    }
                }
                if let Some(m) = &b.merge {
                    if m.op == Op::SelectionMerge {
                        let mm = m.w[0];
                        if self.cur.park.is_none() && self.parkable(&[tt, ff], mm) {
                            return self.emit_parked_selection(b, &c, [tt, ff], mm);
                        }
                        // (The condition of a selection inside the arms of one that defers its barriers is its own: the barriers are not here.)
                        let c = if self.cur.park.is_some() { c } else { self.cond_before_barrier(c, &[tt, ff], mm) };
                        let sites = self.cur.park.as_mut().map(|p| {
                            p.merges.push(mm);
                            p.sites.len()
                        });
                        self.emit_selection(b, &c, [tt, ff], mm)?;
                        let Some(first) = sites else { return Ok(Some(mm)) };
                        let Some(park) = self.cur.park.as_mut() else { return Ok(Some(mm)) };
                        park.merges.pop();
                        if park.sites.len() == first {
                            return Ok(Some(mm));
                        }
                        // An invocation that parked in an arm is done with what follows up to the end of the arm it is in: that comes
                        // after the barrier.
                        let parked = park.sites[first..].iter().map(|s| s.flag.as_str()).collect::<Vec<_>>().join(" || ");
                        self.emit(&format!("if (!({parked})) {{"));
                        let mark = self.cur.out.len();
                        self.cur.depth += 1;
                        self.emit_from(mm, stop)?;
                        self.cur.depth -= 1;
                        if self.cur.out.len() == mark {
                            self.cur.out.pop();
                        } else {
                            self.emit("}");
                        }
                        return Ok(None);
                    }
                }
                if tt == ff {
                    self.emit_edge(b.label, tt)?;
                    return Ok(Some(tt));
                }
                let xt = self.is_exit(tt, stop);
                let xf = self.is_exit(ff, stop);
                if !xt && !xf {
                    return fail("unstructured conditional branch");
                }
                if xt && xf {
                    self.emit(&format!("if ({c}) {{"));
                    self.cur.depth += 1;
                    self.emit_edge(b.label, tt)?;
                    self.emit_exit_or_stop(tt, stop)?;
                    self.cur.depth -= 1;
                    self.emit("} else {");
                    self.cur.depth += 1;
                    self.emit_edge(b.label, ff)?;
                    self.emit_exit_or_stop(ff, stop)?;
                    self.cur.depth -= 1;
                    self.emit("}");
                    return Ok(None);
                }
                let (x, n, cond) = if xt { (tt, ff, c) } else { (ff, tt, format!("!({c})")) };
                if x as i64 == stop {
                    // Continue with N only when the condition selects it; otherwise fall to the region end.
                    self.emit(&format!("if (!({cond})) {{"));
                    self.cur.depth += 1;
                    self.emit_edge(b.label, n)?;
                    self.emit_from(n, stop)?;
                    self.cur.depth -= 1;
                    self.emit("} else {");
                    self.cur.depth += 1;
                    self.emit_edge(b.label, x)?;
                    self.cur.depth -= 1;
                    self.emit("}");
                    return Ok(None);
                }
                self.emit(&format!("if ({cond}) {{"));
                self.cur.depth += 1;
                self.emit_edge(b.label, x)?;
                self.emit_exit_or_stop(x, stop)?;
                self.cur.depth -= 1;
                self.emit("}");
                self.emit_edge(b.label, n)?;
                Ok(Some(n))
            }
            Op::Switch => {
                let Some(m) = b.merge.as_ref().filter(|m| m.op == Op::SelectionMerge) else { return fail("OpSwitch without OpSelectionMerge") };
                let mm = m.w[0];
                let sel_t = self.type_of(w[0])?;
                let signed = self.scalar_kind_of(sel_t) == Some(ScalarKind::Int);
                // (The literals of a 64-bit selector take two words, and WGSL cannot switch on its two-word emulation.)
                let wide = self.is_int64(sel_t);
                let step = if wide { 3 } else { 2 };
                let def = w[1];
                let mut groups: IndexMap<u32, Vec<String>> = IndexMap::new();
                let mut k = 2;
                while k + step - 1 < w.len() {
                    let lit = if wide {
                        format!("vec2<u32>({}u, {}u)", w[k], w[k + 1])
                    } else if signed {
                        format!("{}i", w[k] as i32)
                    } else {
                        format!("{}u", w[k])
                    };
                    groups.entry(w[k + step - 1]).or_default().push(lit);
                    k += step;
                }
                groups.entry(def).or_default();
                let targets: Vec<u32> = groups.keys().copied().collect();
                let flag_idx = self.cur.out.len();
                let mut sel = self.operand_code(w[0])?;
                if wide {
                    // The switch is on the number of the arm the selector's value takes.
                    let arm = format!("_sw{}", b.label);
                    let default_arm = groups.get_index_of(&def).unwrap_or(0);
                    self.emit(&format!("var {arm} = {default_arm}u;"));
                    for (n, lits) in groups.values().enumerate() {
                        for lit in lits {
                            self.emit(&format!("if (all({sel} == {lit})) {{ {arm} = {n}u; }}"));
                        }
                    }
                    sel = arm;
                }
                if self.arms_meet_barrier(&targets, mm) {
                    // (A signed selector goes through the word as its bits.)
                    let mut pre = Vec::new();
                    let signed_sel = signed && !wide;
                    let word = self.tr.uniform_word(&if signed_sel { format!("bitcast<u32>({sel})") } else { sel.clone() }, &mut pre);
                    for l in &pre {
                        self.emit(l);
                    }
                    sel = if signed_sel { format!("bitcast<i32>({word})") } else { word };
                }
                self.emit(&format!("switch ({sel}) {{"));
                self.cur.depth += 1;
                self.cur.breakables.push(Breakable { kind: BKind::Switch, merge: mm, flag: None });
                for (n, (target, lits)) in groups.iter().enumerate() {
                    let mut sels = if wide { vec![format!("{n}u")] } else { lits.clone() };
                    if *target == def {
                        sels.push("default".into());
                    }
                    self.emit(&format!("case {}: {{", sels.join(", ")));
                    self.cur.depth += 1;
                    self.emit_arm(b.label, *target, mm)?;
                    self.cur.depth -= 1;
                    self.emit("}");
                }
                let sw = self.cur.breakables.pop().unwrap();
                self.cur.depth -= 1;
                self.emit("}");
                if let Some(flag) = sw.flag {
                    let pad = "  ".repeat(self.cur.depth);
                    self.cur.out.insert(flag_idx, format!("{pad}var {flag} = false;"));
                    self.emit(&format!("if ({flag}) {{"));
                    self.cur.depth += 1;
                    let Some(l) = self.cur.loops.last().copied() else {
                        return Err(CompileError::internal("Cannot read properties of undefined (reading 'merge')"));
                    };
                    let x = self.exit_to(l.merge).unwrap_or(Exit::Break);
                    self.emit_exit(x)?;
                    self.cur.depth -= 1;
                    self.emit("}");
                }
                Ok(Some(mm))
            }
            Op::Return => {
                self.cur.diverged |= self.cur.depth > 1;
                self.emit("return;");
                Ok(None)
            }
            Op::ReturnValue => {
                self.cur.diverged |= self.cur.depth > 1;
                let v = if self.is_dyn_ptr_type(self.cur.ret) { self.vp_operand(w[0])? } else { self.operand_code(w[0])? };
                self.emit(&format!("return {v};"));
                Ok(None)
            }
            Op::Kill | Op::TerminateInvocation => {
                self.cur.diverged = true;
                self.enables.insert("_discards".to_string());
                // (In a function a predicated one calls: the invocation is inactive in the caller from here on.)
                if !self.sg_fns.is_empty() {
                    self.tr.sg_pred_state();
                    self.emit("_wsg_dead = true;");
                    self.emit("_wsg_live = false;");
                }
                if self.fragment_rate() {
                    // (A fragment of several pixels is killed by the invocation that shades it: the others only stop.)
                    self.emit("if (_wfsr_lead) { _wfsr_killed = true; discard; }");
                } else {
                    self.emit("discard;");
                }
                self.emit_default_return()?;
                Ok(None)
            }
            Op::AbortKHR => {
                self.cur.diverged = true;
                self.emit_abort(w[0], w[1])?;
                self.emit_default_return()?;
                Ok(None)
            }
            Op::EmitMeshTasksEXT => {
                self.cur.diverged |= self.cur.depth > 1;
                self.emit_mesh_tasks(w)?;
                self.emit_default_return()?;
                Ok(None)
            }
            Op::Unreachable => Ok(None),
            o => fail(format!("unsupported terminator {o}")),
        }
    }
}

/// `line` with the identifier `from` (as a whole word) replaced by `to`.
fn rename_word(line: &str, from: &str, to: &str) -> String {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(i) = rest.find(from) {
        let before = rest[..i].chars().next_back();
        let after = rest[i + from.len()..].chars().next();
        out.push_str(&rest[..i]);
        out.push_str(if before.is_some_and(ident) || after.is_some_and(ident) { from } else { to });
        rest = &rest[i + from.len()..];
    }
    out.push_str(rest);
    out
}
