//! Instruction statements of the ARB assembly parser (operand classes, SWZ, texture instructions). Part of
//! `src/gl/arbprogram/parse.ts` (split out of `parse.rs`).

use super::parse::{xyzw_sets, PResult, Parser};
use super::parse_tables::*;
use super::parse_types::*;

impl<'o> Parser<'o> {
    pub(crate) fn instruction(&mut self, t: &Tok, branch_refs: &mut Vec<(String, Tok)>) -> PResult<()> {
        let mut op_name = t.s.clone();
        let mut sat = false;
        let mut ssat = false;
        let mut cc: Option<usize> = None;
        if self.nv {
            let Some(sp) = self.split_op_name(&t.s) else {
                return self.fail(format!("unknown instruction '{}'", t.s), t);
            };
            op_name = sp.base.to_string();
            sat = sp.sat;
            ssat = sp.ssat;
            cc = sp.cc;
        } else if self.kind == ArbKind::Fp && op_name.ends_with("_SAT") {
            sat = true;
            op_name.truncate(op_name.len() - 4);
        }
        let Some(cls) = self.op_class(&op_name) else {
            return self.fail(format!("unknown instruction '{}'", t.s), t);
        };
        use OpClass::*;
        if (sat || ssat) && matches!(cls, Kil | Bra | Ret | Pusha | Popa | Ara | Arl) {
            return self.fail(format!("{} has no _SAT form", op_name), t);
        }
        if cc.is_some() && matches!(cls, Kil | Bra | Ret | Pusha | Popa) {
            return self.fail(format!("{} cannot update condition codes", op_name), t);
        }
        self.next();
        let mut ins = Instr { op: op_name.clone(), sat, dst: None, srcs: vec![], ext: None, tex: None, cc, cond: None, ssat, label: None };
        match cls {
            Kil => {
                // NV_fragment_program: KIL with a condition code test instead of an operand.
                if self.nv && self.is_cond_test(0) && !self.syms.contains_key(&self.peek(0).s) {
                    ins.cond = Some(self.cond_test()?);
                } else {
                    let s = self.src_operand(false)?;
                    ins.srcs.push(s);
                }
            }
            Bra => {
                let lt = self.ident()?;
                ins.label = Some(lt.s.clone());
                branch_refs.push((lt.s.clone(), lt));
                if self.is("(", 0) {
                    self.next();
                    ins.cond = Some(self.cond_test()?);
                    self.expect(")")?;
                }
            }
            Ret => {
                if self.is("(", 0) {
                    self.next();
                    ins.cond = Some(self.cond_test()?);
                    self.expect(")")?;
                }
            }
            Pusha => {
                let s = self.addr_operand(&op_name)?;
                ins.srcs.push(s);
            }
            _ => {
                let dt = self.peek(0).clone();
                let dst = self.dst_operand()?;
                let (dk, dm) = (dst.k, dst.mask);
                ins.dst = Some(dst);
                if cls == Popa {
                    if dk != DstKind::Addr || dm != 0xf {
                        return self.fail("POPA needs an address register with the .xyzw write mask", &dt);
                    }
                } else if cls == Arl || cls == Ara {
                    if dk != DstKind::Addr || (!self.vp_nv() && dm != 1) {
                        let sfx = if self.vp_nv() { "" } else { " with the .x write mask" };
                        return self.fail(format!("{} needs an address register{}", op_name, sfx), &dt);
                    }
                } else if dk == DstKind::Addr {
                    return self.fail("only ARL can write an address register", &dt);
                }
                ins.cond = self.cond_mask()?;
                if cls == Popa {
                    self.expect(";")?;
                    self.prog.instrs.push(ins);
                    return Ok(());
                }
                self.expect(",")?;
                self.instruction_operands(cls, &op_name, &mut ins)?;
            }
        }
        self.expect(";")?;
        self.prog.instrs.push(ins);
        Ok(())
    }

    fn instruction_operands(&mut self, cls: OpClass, op_name: &str, ins: &mut Instr) -> PResult<()> {
        use OpClass::*;
        match cls {
            V => ins.srcs.push(self.src_operand(false)?),
            S => ins.srcs.push(self.src_operand(true)?),
            // NV_vertex_program2: ARL / ARR take a vector (each component converted).
            Arl => {
                let sc = !self.vp_nv();
                ins.srcs.push(self.src_operand(sc)?)
            }
            Ara => ins.srcs.push(self.addr_operand(op_name)?),
            VV | SS | VVV => {
                let n = if cls == VVV { 3 } else { 2 };
                for k in 0..n {
                    if k > 0 {
                        self.expect(",")?;
                    }
                    ins.srcs.push(self.src_operand(cls == SS)?);
                }
            }
            Swz => {
                let st = self.peek(0).clone();
                let s = self.src_operand(false)?;
                if s.swz != [0, 1, 2, 3] {
                    return self.fail("SWZ takes a source without swizzle", &st);
                }
                ins.srcs.push(s);
                let mut ext = Vec::new();
                let sets = xyzw_sets(self.kind);
                let mut used: Option<&str> = None;
                for _ in 0..4 {
                    self.expect(",")?;
                    let mut neg = false;
                    if self.is("-", 0) || self.is("+", 0) {
                        neg = self.next().s == "-";
                    }
                    let c = self.peek(0).clone();
                    let v: usize;
                    if c.t == TokKind::Num && (c.s == "0" || c.s == "1") {
                        self.next();
                        v = if c.s == "0" { 4 } else { 5 };
                    } else if c.t == TokKind::Id && c.s.len() == 1 && sets.iter().any(|x| x.contains(c.s.as_str())) {
                        let set = *sets.iter().find(|x| x.contains(c.s.as_str())).unwrap_or(&"xyzw");
                        if used.is_some_and(|u| u != set) {
                            return self.fail(format!("invalid extended swizzle selector '{}'", c.s), &c);
                        }
                        used = Some(set);
                        v = set.find(c.s.as_str()).unwrap_or(0);
                        self.next();
                    } else {
                        return self.fail(format!("invalid extended swizzle selector '{}'", c.s), &c);
                    }
                    ext.push(ExtSwz { c: v, neg });
                }
                ins.ext = Some(ext);
            }
            Tex | Txd => {
                ins.srcs.push(self.src_operand(false)?);
                // TXD: the coordinates and their x / y derivatives.
                if cls == Txd {
                    self.expect(",")?;
                    ins.srcs.push(self.src_operand(false)?);
                    self.expect(",")?;
                    ins.srcs.push(self.src_operand(false)?);
                }
                self.expect(",")?;
                let tu = self.peek(0).clone();
                if tu.s != "texture" {
                    return self.fail(format!("expected 'texture' but found '{}'", tu.s), &tu);
                }
                self.next();
                let unit = self.opt_index(ARB_LIMITS.max_tex_units, "texture", Some(0))?;
                self.expect(",")?;
                let tt = self.peek(0).clone();
                let Some(target) = TexTarget::from_name(&tt.s) else {
                    return self.fail(format!("invalid texture target '{}'", tt.s), &tt);
                };
                self.next();
                if target.is_shadow() && !self.prog.options.contains("ARB_fragment_program_shadow") {
                    return self.fail("shadow targets require OPTION ARB_fragment_program_shadow", &tt);
                }
                if self.prog.tex_units.get(&unit).is_some_and(|&prev| prev != target) {
                    return self.fail(format!("texture unit {} is used with different targets", unit), &tt);
                }
                self.prog.tex_units.insert(unit, target);
                ins.tex = Some(TexRef { unit, target });
            }
            _ => {}
        }
        Ok(())
    }
}
