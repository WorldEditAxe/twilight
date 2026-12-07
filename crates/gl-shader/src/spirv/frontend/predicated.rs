//! Predicated functions: the control flow of the functions that run emulated subgroup operations (see `gl_shader::subgroup_emu`).
//!
//! The invocations of a subgroup exchange their values at every operation, so they must all reach it, whatever path each one
//! takes in the program. A predicated function has no control flow that differs between invocations: the private `_wsg_act`
//! says whether the invocation runs the code where it is, and
//!
//! - a selection runs both arms, each for the invocations whose condition takes it (the mask of the arm), and the invocations
//!   that reach the merge from either arm are active after it;
//! - a loop iterates as long as an invocation of the workgroup (of the quad, in a fragment shader) is in it (the uniform condition
//!   of `_wsg_any`); an invocation that breaks out of it, continues it or returns is inactive (a flag of the loop remembers the
//!   first two) until the loop's continue construct (continue) or its end (break);
//! - a switch runs every case, each for the invocations whose selector chooses it;
//! - a return, a kill or a terminate makes the invocation inactive up to the end of the function (the value returned is kept
//!   in a variable); a killed one stays inactive after it;
//! - every instruction with an effect (stores, atomics, image writes, calls of functions that are not predicated, vertex
//!   emission, ...) is made by the active invocations only, and so are the copies of the phis and the values that are variables
//!   (a value an inactive invocation computes from what it has is never seen).
//!
//! Where the constructs of the program merge, so do the masks: the invocations that are together at an operation in the program
//! are together at it here (maximal reconvergence).
//!
//! WGSL's subgroups (native ones) give no reconvergence at all: what the GPU's compiler makes of divergent control flow decides
//! which invocations are together at an operation. A module whose entry point has `MaximallyReconvergesKHR` is therefore emitted
//! predicated on them too: a loop then iterates as long as an invocation of the *subgroup* is in it (`subgroupAny`), so that the
//! control flow is the same for the whole subgroup, and every operation leaves out the inactive invocations (see
//! `gl_shader::subgroup`'s `excluded`).
use std::collections::HashSet;
use std::rc::Rc;

use indexmap::IndexMap;

use crate::spirv::spirv::{Instruction, Op};
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;

/// SPIR-V's scope of a subgroup.
const SCOPE_SUBGROUP: f64 = 3.0;

impl SpirvFrontend {
    /// Whether `i` is a subgroup operation (or a barrier of the subgroup).
    fn is_subgroup_inst(&self, i: &Instruction) -> bool {
        let op = i.op;
        (op >= Op::GroupNonUniformElect && op <= Op::GroupNonUniformQuadSwap)
            || op == Op::GroupNonUniformPartitionNV
            || op == Op::GroupNonUniformRotateKHR
            || (Op::GroupIAddNonUniformAMD..=Op::GroupSMaxNonUniformAMD).contains(&op)
            || super::instructions::is_khr_subgroup_op(op)
            || (op == Op::ControlBarrier && i.w.first().is_some_and(|&s| self.const_int(s).ok() == Some(SCOPE_SUBGROUP)))
            || (op == Op::ExtInst && i.w.get(2).and_then(|x| self.ext_imports.get(x)).is_some_and(|s| s == "SPV_AMD_shader_ballot"))
    }

    /// Finds the functions of `fns` emitted predicated (emulated subgroups, and native ones in a module that reconverges maximally):
    /// those with a subgroup operation and those that call one of them (and, in a module that has any, those that meet a barrier).
    pub(crate) fn find_sg_fns(&mut self, fns: &[Rc<SpvFn>]) {
        if !self.tr.sg_emulated() && !self.tr.sg_native_predicated() {
            return;
        }
        let mut found: HashSet<u32> =
            fns.iter().filter(|f| f.blocks.iter().any(|b| b.body.iter().any(|i| self.is_subgroup_inst(i)))).map(|f| f.id).collect();
        // (A function with a barrier that a predicated one calls runs for every invocation of the workgroup too.)
        if !found.is_empty() {
            found.extend(self.barrier_fns.iter().copied());
        }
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
        if !found.is_empty() && self.tr.sg_native_predicated() {
            self.tr.sg_predicated_lib();
        }
        self.sg_fns = found;
    }

    /// A function-scope flag of the predicated function, false where it is emitted.
    fn pred_flag(&mut self, hint: &str) -> String {
        let f = self.tr.fresh(hint);
        self.cur.hoist_decls.insert(f.clone(), format!("var {f}: bool;"));
        self.emit(&format!("{f} = false;"));
        f
    }

    /// The mask of the invocations active here, as a `let`.
    fn pred_mask(&mut self) -> String {
        let m = self.tr.fresh("sgm");
        self.emit(&format!("let {m} = _wsg_act;"));
        m
    }

    /// The loop whose header is `b`, predicated; returns its merge block.
    pub(crate) fn pred_loop(&mut self, b: &Rc<Block>) -> R<u32> {
        let m = b.merge.as_ref().unwrap();
        let merge = m.w[0];
        let cont = m.w[1];
        let lb = self.pred_flag("sglb");
        let lc = self.pred_flag("sglc");
        self.emit("loop {");
        self.cur.depth += 1;
        let any = self.tr.sg_any("_wsg_act");
        self.emit(&format!("if (!{any}) {{ break; }}"));
        if self.clock_used {
            let _ = self.tr.clock_function()?;
            self.emit("_w_clock_ticks = _w_clock_ticks + u32(_wsg_act);");
        }
        let saved = self.cur.in_continuing;
        self.cur.in_continuing = false;
        self.cur.loops.push(LoopInfo { header: b.label, merge, cont });
        self.cur.breakables.push(Breakable { kind: BKind::Loop, merge, flag: None });
        self.cur.pbreak.push(lb.clone());
        self.cur.plb.push(lb.clone());
        self.cur.pcont.push(lc.clone());
        let next = self.emit_block(b, cont as i64)?;
        if let Some(n) = next {
            if n != cont {
                self.emit_from(n, cont as i64)?;
            }
        }
        // The invocations that went on to the next iteration are back at the continue construct.
        self.emit("continuing {");
        self.cur.depth += 1;
        self.emit(&format!("_wsg_act = _wsg_act || {lc};"));
        self.emit(&format!("{lc} = false;"));
        if cont != b.label {
            self.cur.in_continuing = true;
            self.emit_from(cont, b.label as i64)?;
            self.cur.in_continuing = false;
        }
        self.cur.depth -= 1;
        self.emit("}");
        self.cur.loops.pop();
        self.cur.breakables.pop();
        self.cur.pbreak.pop();
        self.cur.plb.pop();
        self.cur.pcont.pop();
        self.cur.in_continuing = saved;
        self.cur.depth -= 1;
        self.emit("}");
        // (The invocations that broke out of it are those after it.)
        self.emit(&format!("_wsg_act = {lb};"));
        Ok(merge)
    }

    /// `arm`, from the block `from`, for the invocations of the mask `mask` (a WGSL bool expression), in a block of its own.
    fn pred_arm(&mut self, mask: &str, from: u32, target: u32, merge: u32) -> R<()> {
        self.emit(&format!("_wsg_act = {mask};"));
        self.emit("{");
        self.cur.depth += 1;
        self.emit_arm(from, target, merge)?;
        self.cur.depth -= 1;
        self.emit("}");
        Ok(())
    }

    /// The selection of `b` on the condition `c` (a `let`), predicated.
    fn pred_selection(&mut self, b: &Rc<Block>, c: &str, arms: [u32; 2], merge: u32) -> R<()> {
        let m0 = self.pred_mask();
        self.pred_arm(&format!("{m0} && {c}"), b.label, arms[0], merge)?;
        let m1 = self.pred_mask();
        self.pred_arm(&format!("{m0} && !{c}"), b.label, arms[1], merge)?;
        self.emit(&format!("_wsg_act = _wsg_act || {m1};"));
        Ok(())
    }

    /// The switch of `b`, predicated: every case for the invocations whose selector chooses it.
    fn pred_switch(&mut self, b: &Rc<Block>) -> R<Option<u32>> {
        let w = b.term.w.clone();
        let Some(m) = b.merge.as_ref().filter(|m| m.op == Op::SelectionMerge) else { return fail("OpSwitch without OpSelectionMerge") };
        let mm = m.w[0];
        let sel_t = self.type_of(w[0])?;
        let signed = self.scalar_kind_of(sel_t) == Some(ScalarKind::Int);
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
        let sel = self.tr.fresh("sgs");
        let code = self.operand_code(w[0])?;
        self.emit(&format!("let {sel} = {code};"));
        let matches = |lit: &str| if wide { format!("all({sel} == {lit})") } else { format!("({sel} == {lit})") };
        let others: Vec<String> = groups.iter().filter(|(t, _)| **t != def).flat_map(|(_, lits)| lits.iter().map(|l| matches(l))).collect();
        let m0 = self.pred_mask();
        let sb = self.pred_flag("sgsb");
        let so = self.pred_flag("sgso");
        self.cur.breakables.push(Breakable { kind: BKind::Switch, merge: mm, flag: None });
        self.cur.pbreak.push(sb.clone());
        let entries: Vec<(u32, Vec<String>)> = groups.iter().map(|(t, l)| (*t, l.clone())).collect();
        for (target, lits) in entries {
            let cond = if target == def {
                if others.is_empty() { "true".to_string() } else { format!("!({})", others.join(" || ")) }
            } else {
                lits.iter().map(|l| matches(l)).collect::<Vec<_>>().join(" || ")
            };
            self.pred_arm(&format!("{m0} && ({cond})"), b.label, target, mm)?;
            self.emit(&format!("{so} = {so} || _wsg_act;"));
        }
        self.cur.breakables.pop();
        self.cur.pbreak.pop();
        self.emit(&format!("_wsg_act = {so} || {sb};"));
        Ok(Some(mm))
    }

    /// The instructions of `body` (lines emitted one level deeper) for the active invocations only.
    fn pred_guard(&mut self, body: impl FnOnce(&mut Self) -> R<()>) -> R<()> {
        let mark = self.cur.out.len();
        self.cur.depth += 1;
        let r = body(self);
        self.cur.depth -= 1;
        r?;
        if self.cur.out.len() > mark {
            let pad = "  ".repeat(self.cur.depth);
            self.cur.out.insert(mark, format!("{pad}if (_wsg_act) {{"));
            self.emit("}");
        }
        Ok(())
    }

    /// The terminator of `b` in a predicated function (see `emit_block`).
    pub(crate) fn pred_terminator(&mut self, b: &Rc<Block>, stop: i64) -> R<Option<u32>> {
        let t = b.term.clone();
        let w = &t.w;
        match t.op {
            Op::Branch => {
                self.emit_edge(b.label, w[0])?;
                Ok(Some(w[0]))
            }
            Op::BranchConditional => {
                let c0 = self.operand_code(w[0])?;
                let c = self.tr.fresh("sgc");
                self.emit(&format!("let {c} = {c0};"));
                let (tt, ff) = (w[1], w[2]);
                if let Some(l) = self.cur.loops.last().copied() {
                    if self.cur.in_continuing && b.merge.is_none() && ((tt == l.header && ff == l.merge) || (ff == l.header && tt == l.merge)) {
                        // The back edge: the invocations for which it leaves have broken out of the loop.
                        let leave = if tt == l.merge { c.clone() } else { format!("!{c}") };
                        let lb = self.cur.plb.last().cloned().unwrap_or_default();
                        let m0 = self.pred_mask();
                        self.emit(&format!("_wsg_act = {m0} && {leave};"));
                        self.emit_edge(b.label, l.merge)?;
                        self.emit(&format!("{lb} = {lb} || _wsg_act;"));
                        self.emit(&format!("_wsg_act = {m0} && !({leave});"));
                        self.emit_edge(b.label, l.header)?;
                        return Ok(None);
                    }
                }
                if let Some(m) = &b.merge {
                    if m.op == Op::SelectionMerge {
                        let mm = m.w[0];
                        self.pred_selection(b, &c, [tt, ff], mm)?;
                        return Ok(Some(mm));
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
                let m0 = self.pred_mask();
                if xt && xf {
                    self.emit(&format!("_wsg_act = {m0} && {c};"));
                    self.emit_edge(b.label, tt)?;
                    self.emit_exit_or_stop(tt, stop)?;
                    let m1 = self.pred_mask();
                    self.emit(&format!("_wsg_act = {m0} && !{c};"));
                    self.emit_edge(b.label, ff)?;
                    self.emit_exit_or_stop(ff, stop)?;
                    self.emit(&format!("_wsg_act = _wsg_act || {m1};"));
                    return Ok(None);
                }
                let (x, n, cond) = if xt { (tt, ff, c.clone()) } else { (ff, tt, format!("!{c}")) };
                if x as i64 == stop {
                    // (The invocations that go on to `n` get to the end of the region too.)
                    self.emit(&format!("_wsg_act = {m0} && !({cond});"));
                    self.emit_edge(b.label, n)?;
                    self.emit_from(n, stop)?;
                    let m1 = self.pred_mask();
                    self.emit(&format!("_wsg_act = {m0} && ({cond});"));
                    self.emit_edge(b.label, x)?;
                    self.emit(&format!("_wsg_act = _wsg_act || {m1};"));
                    return Ok(None);
                }
                self.emit(&format!("_wsg_act = {m0} && ({cond});"));
                self.emit_edge(b.label, x)?;
                self.emit_exit_or_stop(x, stop)?;
                self.emit(&format!("_wsg_act = {m0} && !({cond});"));
                self.emit_edge(b.label, n)?;
                Ok(Some(n))
            }
            Op::Switch => self.pred_switch(b),
            Op::Return => {
                self.cur.diverged = true;
                self.emit("_wsg_act = false;");
                Ok(None)
            }
            Op::ReturnValue => {
                self.cur.diverged = true;
                let v = if self.is_dyn_ptr_type(self.cur.ret) { self.vp_operand(w[0])? } else { self.operand_code(w[0])? };
                self.emit(&format!("if (_wsg_act) {{ _wsg_rv = {v}; }}"));
                self.emit("_wsg_act = false;");
                Ok(None)
            }
            Op::Kill | Op::TerminateInvocation => {
                self.cur.diverged = true;
                self.enables.insert("_discards".to_string());
                // (The invocation is a helper from here on: it runs the code, for the derivatives of its quad, and takes no part.)
                let rate = self.fragment_rate();
                self.pred_guard(|s| {
                    s.emit("_wsg_dead = true;");
                    s.emit("_wsg_live = false;");
                    if rate {
                        s.emit("if (_wfsr_lead) { _wfsr_killed = true; discard; }");
                    } else {
                        s.emit("discard;");
                    }
                    Ok(())
                })?;
                self.emit("_wsg_act = false;");
                Ok(None)
            }
            Op::AbortKHR => {
                self.cur.diverged = true;
                let (a, m) = (w[0], w[1]);
                self.pred_guard(|s| s.emit_abort(a, m))?;
                self.emit("_wsg_act = false;");
                Ok(None)
            }
            Op::EmitMeshTasksEXT => {
                self.cur.diverged = true;
                let words = w.to_vec();
                self.pred_guard(|s| s.emit_mesh_tasks(&words))?;
                self.emit("_wsg_act = false;");
                Ok(None)
            }
            Op::Unreachable => {
                self.emit("_wsg_act = false;");
                Ok(None)
            }
            o => fail(format!("unsupported terminator {o}")),
        }
    }
}
