//! Instructions: the main per-instruction emitter (emitInst). Ports `src/spirv/frontend/instructions.ts`.
use crate::builtins::calls::mul_extended_helper;
use crate::error::CompileError;
use crate::spirv::spirv::{Decoration, Instruction, Op};
use crate::translator::stage_types::{DescriptorKind, SpirvEnv};
use crate::types::{GType, ScalarKind};

use super::base::{ConstEntry, SpirvFrontend};
use super::calls_atomics::SEMANTICS_FENCE;
use super::ir::*;
use super::memory::Idx;
use super::subgroup_int64::wrap_err;

/// SPV_KHR_float_controls2: the capability, and the bits of FPFastMathMode that decide what the compiler may do to an operation.
pub(crate) const CAP_FLOAT_CONTROLS2: u32 = 6029;
const FM_FAST: u32 = 0x10;
const FM_ALLOW_CONTRACT: u32 = 0x10000;
const FM_ALLOW_REASSOC: u32 = 0x20000;
pub(crate) const FM_NOT_NAN: u32 = 0x1;
pub(crate) const FM_NOT_INF: u32 = 0x2;

/// The operations of SPV_KHR_shader_ballot and SPV_KHR_subgroup_vote (they have no execution scope operand).
pub(crate) fn is_khr_subgroup_op(op: u32) -> bool {
    matches!(
        op,
        Op::GroupNonUniformQuadAllKHR | Op::GroupNonUniformQuadAnyKHR | Op::SubgroupBallotKHR | Op::SubgroupFirstInvocationKHR | Op::SubgroupAllKHR | Op::SubgroupAnyKHR | Op::SubgroupAllEqualKHR | Op::SubgroupReadInvocationKHR
    )
}

impl SpirvFrontend {
    /// `scalarKindOf(rt)!` (`null` for an unknown type).
    pub(crate) fn rk(&self, rt: u32) -> Option<ScalarKind> {
        self.scalar_kind_of(rt)
    }

    fn bin(&mut self, w: &crate::spirv::spirv::Words, id: u32, rt: u32, sym: &str, k: Option<ScalarKind>) -> R<()> {
        let x = self.as_kind_opt(w[2], k)?;
        let y = self.as_kind_opt(w[3], k)?;
        let code = self.to_result_opt(&format!("({x} {sym} {y})"), k, rt)?;
        self.def(id, rt, &code)
    }

    fn cmp(&mut self, w: &crate::spirv::spirv::Words, id: u32, rt: u32, sym: &str, k: Option<ScalarKind>) -> R<()> {
        let mut x = self.as_kind_opt(w[2], k)?;
        let mut y = self.as_kind_opt(w[3], k)?;
        if std::mem::take(&mut self.opaque_bound) {
            for (code, op) in [(&mut x, w[2]), (&mut y, w[3])] {
                if let (true, Some((ok, n))) = (self.consts.contains_key(&op), self.type_of(op).ok().and_then(|t| self.word_shape(t))) {
                    *code = self.opaque_word(code, k.filter(|k| matches!(k, ScalarKind::Int | ScalarKind::Uint)).unwrap_or(ok), n);
                }
            }
        }
        self.def(id, rt, &format!("({x} {sym} {y})"))
    }

    /// The `spvOpq` function for floats of the shape of `rt` (a float or a float vector of at most 32 bits), declared on the
    /// first call: it mixes a zero that only the run knows into the bits of its argument (`_w_fsrc()`, see
    /// `memory_fence_decls`), which leaves them as they are. The driver's compiler folds constants and may assume that no
    /// infinity or NaN occurs (nothing in the SPIR-V Tint writes says they are preserved): it turns `inf * 0` into
    /// whatever it likes, `x * 0.0` into `0.0` and `(a + b) - a` into `b`. A value that went through the call is one only
    /// the run knows. WGSL also evaluates an expression of two literals when the module is created and refuses a result
    /// that is infinite or NaN (`0.0 / 0.0`, the way a shader makes a NaN).
    pub(crate) fn opaque_fn(&mut self, rt: u32) -> Option<String> {
        let (f, n) = self.opaque_name(rt)?;
        if self.struct_done.insert(f.clone()) {
            let t = if n == 1 { "f32".to_string() } else { format!("vec{n}<f32>") };
            let body = if n == 1 {
                "bitcast<f32>(bitcast<u32>(x) | _w_fsrc())".to_string()
            } else {
                format!("bitcast<{t}>(bitcast<vec{n}<u32>>(x) | vec{n}<u32>(_w_fsrc()))")
            };
            self.struct_defs.push(format!("fn {f}(x: {t}) -> {t} {{ return {body}; }}"));
        }
        Some(f)
    }

    /// The kind and the number of components of the integers of the type `rt` (a 32-bit or narrower integer, or a vector of
    /// them: the values WGSL holds as `i32` or `u32`).
    pub(crate) fn word_shape(&self, rt: u32) -> Option<(ScalarKind, i64)> {
        let (comp, n) = match self.t(rt) {
            Ok(SType::Vector { n, comp }) => (comp, n),
            Ok(_) => (rt, 1),
            Err(_) => return None,
        };
        match (self.t(comp), self.scalar_kind_of(comp)) {
            (Ok(SType::Int { width, .. }), Some(k @ (ScalarKind::Int | ScalarKind::Uint))) if width <= 32 => Some((k, n)),
            _ => None,
        }
    }

    /// `code`, `n` integers of the kind `k` (`word_shape`), as the value of a call that mixes the zero only the run knows
    /// into their bits, which leaves them as they are (see `opaque_fn`). WGSL evaluates an operation or a call on constants
    /// when the module is created and refuses what SPIR-V leaves undefined or wraps: a sum past the range, a shift by 32 or
    /// more, a bit field past the end of the word.
    pub(crate) fn opaque_word(&mut self, code: &str, k: ScalarKind, n: i64) -> String {
        let signed = k == ScalarKind::Int;
        let f = format!("spvOpq{}{}", if signed { "I" } else { "U" }, if n > 1 { format!("v{n}") } else { String::new() });
        if self.struct_done.insert(f.clone()) {
            let (t, u, zero) = if n > 1 {
                (format!("vec{n}<{}>", if signed { "i32" } else { "u32" }), format!("vec{n}<u32>"), format!("vec{n}<u32>(_w_fsrc())"))
            } else {
                ((if signed { "i32" } else { "u32" }).to_string(), "u32".to_string(), "_w_fsrc()".to_string())
            };
            let body = if signed { format!("bitcast<{t}>(bitcast<{u}>(x) | {zero})") } else { format!("x | {zero}") };
            self.struct_defs.push(format!("fn {f}(x: {t}) -> {t} {{ return {body}; }}"));
        }
        format!("{f}({code})")
    }

    /// The offset and the count of a bit field operation. A field that ends past the 32 bits is undefined in SPIR-V, and WGSL
    /// refuses it while it creates the module when both are constants: they take the opaque call then.
    fn bit_field_operands(&mut self, offset: u32, count: u32) -> R<(String, String)> {
        let (mut o, mut c) = (self.operand_code(offset)?, self.operand_code(count)?);
        let (no, nc) = (self.const_numbers(offset), self.const_numbers(count));
        if let (Some(no), Some(nc)) = (no, nc) {
            // (A negative number is a large unsigned one.)
            let end = |a: f64, b: f64| (a as i64 as u32 as u64) + (b as i64 as u32 as u64);
            if no.iter().zip(&nc).any(|(a, b)| end(*a, *b) > 32) {
                for (code, id) in [(&mut o, offset), (&mut c, count)] {
                    if let Some((k, n)) = self.type_of(id).ok().and_then(|t| self.word_shape(t)) {
                        *code = self.opaque_word(code, k, n);
                    }
                }
            }
        }
        Ok((o, c))
    }

    /// The numbers of the constant `id` (the components of a vector), `None` for an id that is no constant.
    pub(crate) fn const_numbers(&self, id: u32) -> Option<Vec<f64>> {
        fn flat(v: &CVal, out: &mut Vec<f64>) {
            match v {
                CVal::A(items) => items.iter().for_each(|i| flat(i, out)),
                s => out.push(super::types::cval_number(s)),
            }
        }
        let mut out = Vec::new();
        flat(&self.consts.get(&id)?.v, &mut out);
        Some(out)
    }

    /// Whether the constant `id` is an infinity or a NaN, or has one among its components.
    fn has_non_finite(&self, id: u32) -> bool {
        fn any(v: &CVal) -> bool {
            match v {
                CVal::A(items) => items.iter().any(any),
                s => !super::types::cval_number(s).is_finite(),
            }
        }
        self.consts.get(&id).is_some_and(|c| any(&c.v))
    }

    /// The name of the opaque call for values of type `rt` and the number of their components, without declaring it (a
    /// module that does not call it has no use for the fence word it reads).
    fn opaque_name(&self, rt: u32) -> Option<(String, i64)> {
        let n = match self.t(rt) {
            Ok(SType::Float { width }) if width <= 32 => 1,
            Ok(SType::Vector { n, comp }) if matches!(self.t(comp), Ok(SType::Float { width }) if width <= 32) => n,
            _ => return None,
        };
        Some((if n == 1 { "spvOpq".to_string() } else { format!("spvOpqv{n}") }, n))
    }

    /// SPV_KHR_float_controls2: the fast-math flags of the instruction `id` that gives a value of type `rt` (`None` in a module
    /// without the capability, which does not say what the compiler may not do to its instructions).
    pub(crate) fn fast_math(&self, id: u32, rt: u32) -> Option<u32> {
        if !self.caps.contains(&CAP_FLOAT_CONTROLS2) {
            return None;
        }
        let decorated = self.decos.get(&id).and_then(|d| d.get(&Decoration::FPFastMathMode)).and_then(|a| a.first()).copied();
        let flags = decorated.unwrap_or_else(|| {
            let comp = match self.t(rt) {
                Ok(SType::Vector { comp, .. }) => comp,
                _ => rt,
            };
            self.fm_defaults.get(&comp).copied().unwrap_or(0)
        });
        Some(if flags & FM_FAST != 0 { u32::MAX } else { flags })
    }

    fn fcmp(&mut self, w: &crate::spirv::spirv::Words, id: u32, rt: u32, sym: &str) -> R<()> {
        let mut x = self.operand_code(w[2])?;
        let mut y = self.operand_code(w[3])?;
        // NoContraction: the operation is not fused with another one. A sum does not take a product (the compiler would make a fused
        // multiply-add of the two), and a product is a value the compiler cannot look into when a sum takes it.
        let no_contraction = self.decos.get(&id).is_some_and(|d| d.contains_key(&Decoration::NoContraction));
        let mut opaque_result = None;
        if let Some((f, _)) = self.opaque_name(rt) {
            let mut wrap = (false, false);
            if no_contraction {
                if sym == "+" || sym == "-" {
                    wrap = (self.fm_producers.get(&w[2]) == Some(&1), self.fm_producers.get(&w[3]) == Some(&1));
                } else if sym == "*" {
                    self.opaque_fn(rt);
                    opaque_result = Some(f.clone());
                }
            }
            // Both operands of an operation on two constants go through the call: with a literal left the compiler simplifies
            // `x * 0.0` to `0.0` (no NaN, no signed zero), where two values of the run are multiplied by the hardware.
            if self.consts.contains_key(&w[2]) && self.consts.contains_key(&w[3]) {
                wrap = (true, true);
            }
            // An infinity or a NaN among the constants is hidden from the compiler too, the other operand being a value of the run
            // or not: `inf + x` came out of one adapter's compiler as garbage.
            wrap.0 |= self.has_non_finite(w[2]);
            wrap.1 |= self.has_non_finite(w[3]);
            // An operation that does not allow contraction (reassociation) must not be fused with (rewritten through) the
            // product (the sum) it takes: the result of the call is one the compiler cannot look into.
            if let Some(flags) = self.fast_math(id, rt) {
                let hides = |s: &Self, operand: u32| match s.fm_producers.get(&operand) {
                    Some(1) => flags & FM_ALLOW_CONTRACT == 0 || flags & FM_ALLOW_REASSOC == 0,
                    Some(_) => flags & FM_ALLOW_REASSOC == 0,
                    None => false,
                };
                wrap.0 |= hides(self, w[2]);
                wrap.1 |= hides(self, w[3]);
            }
            if wrap.0 || wrap.1 {
                self.opaque_fn(rt);
            }
            if wrap.0 && !x.starts_with(&f) {
                x = format!("{f}({x})");
            }
            if wrap.1 && !y.starts_with(&f) {
                y = format!("{f}({y})");
            }
        }
        match sym {
            "*" => {
                self.fm_producers.insert(id, 1);
            }
            "+" | "-" => {
                self.fm_producers.insert(id, 2);
            }
            _ => {}
        }
        match opaque_result {
            Some(f) => self.def(id, rt, &format!("{f}({x} {sym} {y})")),
            None => self.def(id, rt, &format!("({x} {sym} {y})")),
        }
    }

    fn nan_test(&mut self, w: &crate::spirv::spirv::Words) -> R<(String, String, String)> {
        let x = self.tr.fresh("f");
        let y = self.tr.fresh("f");
        let a2 = self.operand_code(w[2])?;
        self.emit(&format!("let {x} = {a2};"));
        let a3 = self.operand_code(w[3])?;
        self.emit(&format!("let {y} = {a3};"));
        let n = self.comp_count(self.type_of(w[2])?)?;
        let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
        let is_nan = |v: &str| format!("((bitcast<{u}>({v}) & {u}(0x7fffffffu)) > {u}(0x7f800000u))");
        let nan = format!("({} | {})", is_nan(&x), is_nan(&y));
        Ok((x, y, nan))
    }

    fn ordered(&mut self, w: &crate::spirv::spirv::Words, id: u32, rt: u32, sym: &str) -> R<()> {
        let (x, y, nan) = self.nan_test(w)?;
        self.def(id, rt, &format!("(({x} {sym} {y}) & !{nan})"))
    }

    fn unordered(&mut self, w: &crate::spirv::spirv::Words, id: u32, rt: u32, sym: &str) -> R<()> {
        let (x, y, nan) = self.nan_test(w)?;
        self.def(id, rt, &format!("(({x} {sym} {y}) | {nan})"))
    }

    fn call1(&mut self, id: u32, rt: u32, f: &str, args: &[String]) -> R<()> {
        self.def(id, rt, &format!("{f}({})", args.join(", ")))
    }

    // -- instructions -----------------------------------------------------------------

    /// The fragment shader shades fragments of several pixels (`VK_KHR_fragment_shading_rate`): see `TranslateFeatures::fragment_rate`.
    pub(crate) fn fragment_rate(&self) -> bool {
        self.features.fragment_rate && self.stage == crate::translator::stage_types::ShaderStage::Fragment
    }

    /// The fragment shader runs once per sample of a multisampled image, though a fragment is shaded once: see `TranslateFeatures::ms_once`.
    pub(crate) fn ms_once(&self) -> bool {
        self.features.ms_once && self.stage == crate::translator::stage_types::ShaderStage::Fragment
    }

    /// Whether `ins` changes memory a fragment of several pixels must change once (not once per pixel): a store or an atomic
    /// operation on a buffer or an image.
    fn is_memory_effect(&self, ins: &Instruction) -> bool {
        use crate::spirv::spirv::StorageClass as SC;
        let w = &ins.w;
        let memory = |ptr: u32| -> bool {
            let Some(SType::Pointer { sc, .. }) = self.type_of(ptr).ok().and_then(|t| self.types.get(&t)) else { return false };
            matches!(*sc, SC::StorageBuffer | SC::Uniform | SC::PhysicalStorageBuffer | SC::Image | SC::UniformConstant)
        };
        match ins.op {
            Op::ImageWrite => true,
            Op::Store | Op::CopyMemory | Op::CopyMemorySized => w.first().is_some_and(|&p| memory(p)),
            Op::AtomicStore => true,
            Op::AtomicLoad => false,
            Op::AtomicExchange | Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak | Op::AtomicIIncrement | Op::AtomicIDecrement
            | Op::AtomicIAdd | Op::AtomicISub | Op::AtomicSMin | Op::AtomicUMin | Op::AtomicSMax | Op::AtomicUMax | Op::AtomicAnd
            | Op::AtomicOr | Op::AtomicXor | Op::AtomicFMinEXT | Op::AtomicFMaxEXT | Op::AtomicFAddEXT => true,
            _ => false,
        }
    }

    /// `emit_inst`, with the memory effects of a fragment of several pixels made by one invocation of it: the lines of a store
    /// or an atomic operation run only on the invocation that shades the fragment (`_wfsr_lead`), and the result of an atomic
    /// operation is a variable the others leave as it is.
    ///
    /// The samples of a multisampled image are drawn one at a time (`ms_once`): the invocation that shades a fragment first
    /// (`vk_ms_lead`) makes the effects and keeps the results of its atomic operations, and the later invocations of the
    /// fragment take those results (in the order the operations ran) instead.
    pub(crate) fn emit_inst_leader(&mut self, ins: &Instruction) -> R<()> {
        // (A predicated function: an instruction with effects is made by the active invocations only, its result a variable.)
        if self.cur.pred && self.pred_guarded(ins) {
            if has_result(ins.op) {
                self.cur.hoist.insert(ins.w[1]);
            }
            let mark = self.cur.out.len();
            self.cur.depth += 1;
            let r = self.emit_inst_effects(ins);
            self.cur.depth -= 1;
            r?;
            let body = self.cur.out.split_off(mark);
            if !body.is_empty() {
                self.emit("if (_wsg_act) {");
                self.cur.out.extend(body);
                self.emit("}");
            }
            // (A function that is not predicated may kill the invocation.)
            if ins.op == Op::FunctionCall && self.stage == crate::translator::stage_types::ShaderStage::Fragment {
                self.emit("_wsg_act = _wsg_act && !_wsg_dead;");
            }
            return Ok(());
        }
        self.emit_inst_effects(ins)
    }

    /// Whether `ins` has effects that only the active invocations of a predicated function make.
    fn pred_guarded(&self, ins: &Instruction) -> bool {
        match ins.op {
            Op::Store | Op::CopyMemory | Op::CopyMemorySized | Op::ImageWrite | Op::AtomicLoad | Op::AtomicStore | Op::AtomicExchange
            | Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak | Op::AtomicIIncrement | Op::AtomicIDecrement | Op::AtomicIAdd
            | Op::AtomicISub | Op::AtomicSMin | Op::AtomicUMin | Op::AtomicSMax | Op::AtomicUMax | Op::AtomicAnd | Op::AtomicOr
            | Op::AtomicXor | Op::AtomicFMinEXT | Op::AtomicFMaxEXT | Op::AtomicFAddEXT | Op::EmitVertex | Op::EndPrimitive
            | Op::EmitStreamVertex | Op::EndStreamPrimitive | Op::CooperativeMatrixStoreKHR | Op::CooperativeMatrixStoreNV
            | Op::DemoteToHelperInvocation | Op::SetMeshOutputsEXT => true,
            Op::FunctionCall => !self.sg_fns.contains(&ins.w[2]),
            Op::ExtInst => self.ext_imports.get(&ins.w[2]).is_none_or(|s| s != "GLSL.std.450"),
            _ => false,
        }
    }

    fn emit_inst_effects(&mut self, ins: &Instruction) -> R<()> {
        let (rate, once) = (self.fragment_rate(), self.ms_once());
        // (A fragment shader with effects on memory makes them for the fragments the early tests would have stopped.)
        if self.stage == crate::translator::stage_types::ShaderStage::Fragment && self.is_memory_effect(ins) {
            self.enables.insert("_effects".to_string());
        }
        if !(rate || once) || !self.is_memory_effect(ins) {
            return self.emit_inst(ins);
        }
        let result = has_result(ins.op);
        if result {
            self.cur.hoist.insert(ins.w[1]);
        }
        let mark = self.cur.out.len();
        self.cur.depth += 1;
        let r = self.emit_inst(ins);
        self.cur.depth -= 1;
        r?;
        let body = self.cur.out.split_off(mark);
        if body.is_empty() {
            return Ok(());
        }
        // (The type of a result is kept as the word it is in the cache.)
        let kept = if once && result { self.wt(ins.w[0]).ok().filter(|t| matches!(t.as_str(), "u32" | "i32" | "f32")) } else { None };
        if once {
            self.enables.insert("_ms_once".to_string());
        }
        let lead = match (rate, once) {
            (true, true) => "_wfsr_lead && vk_ms_lead",
            (true, false) => "_wfsr_lead",
            _ => "vk_ms_lead",
        };
        self.emit(&format!("if ({lead}) {{"));
        self.cur.out.extend(body);
        if let Some(t) = &kept {
            let v = format!("v{}", ins.w[1]);
            self.emit(&format!("  vk_ms_put({});", if t == "u32" { v } else { format!("bitcast<u32>({v})") }));
        }
        if let Some(t) = &kept {
            let v = format!("v{}", ins.w[1]);
            let own = if rate { "_wfsr_lead" } else { "true" };
            self.emit(&format!("}} else if ({own}) {{"));
            self.emit(&format!("  {v} = {};", if t == "u32" { "vk_ms_take()".to_string() } else { format!("bitcast<{t}>(vk_ms_take())") }));
        }
        self.emit("}");
        Ok(())
    }

    /// Whether the result of `ins`, an instruction that defines a narrow value, is one of the values it was given: the operands are
    /// narrow values already (every instruction rounds or wraps its result, a load decodes the bits it reads, a constant is exact),
    /// so a selection, a rearrangement, a sign change, a choice between two of them or a rounding to an integer that a half
    /// represents makes no value that needs rounding. A load from a variable of the shader (function, private or workgroup memory)
    /// reads what a store of such a value wrote.
    fn keeps_narrow_values(&self, ins: &Instruction) -> bool {
        use crate::spirv::spirv::{GLSLstd450 as X, StorageClass};
        let w = &ins.w;
        match ins.op {
            Op::CopyObject | Op::CopyLogical | Op::CompositeConstruct | Op::CompositeExtract | Op::CompositeInsert | Op::VectorShuffle | Op::Select => true,
            Op::FNegate => true,
            Op::Load => match self.type_of(w[2]).ok().and_then(|t| self.types.get(&t)) {
                Some(SType::Pointer { sc, .. }) => matches!(*sc, StorageClass::Function | StorageClass::Private | StorageClass::Workgroup),
                _ => false,
            },
            Op::ExtInst => {
                let glsl = self.ext_imports.get(&w[2]).is_some_and(|s| s == "GLSL.std.450");
                glsl && self.narrow_of(w[0]).is_some_and(|n| n.0.float_bits().is_some())
                    && matches!(w[3], X::FAbs | X::FMin | X::FMax | X::FClamp | X::NMin | X::NMax | X::NClamp | X::Floor | X::Ceil | X::Trunc | X::Round | X::RoundEven | X::FSign)
            }
            _ => false,
        }
    }

    pub(crate) fn emit_inst(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let rt = w[0];
        let id = w[1];
        self.exact_result = (has_result(op) && self.narrow_of(rt).is_some() && self.keeps_narrow_values(ins)).then_some(id);
        if self.emit_lane_loop(ins)? {
            return Ok(());
        }
        if self.psb_convert(ins)? {
            return Ok(());
        }
        if self.emit_untyped(ins)? {
            return Ok(());
        }
        if self.emit_double(ins)? {
            return Ok(());
        }
        if self.emit_int64(ins)? {
            return Ok(());
        }
        if self.emit_coopmat(ins)? {
            return Ok(());
        }
        if self.emit_coopvec(ins)? {
            return Ok(());
        }
        if self.emit_tensor(ins)? {
            return Ok(());
        }
        if self.emit_qcom_image(ins)? {
            return Ok(());
        }
        match op {
            Op::Nop | Op::Line | Op::NoLine | Op::LifetimeStart | Op::LifetimeStop | Op::ModuleProcessed | Op::AssumeTrueKHR => return Ok(()),
            // (The critical section is exclusive and ordered because the embedder draws the primitives one at a time.)
            Op::BeginInvocationInterlockEXT | Op::EndInvocationInterlockEXT => {
                self.interlock = true;
                return Ok(());
            }
            Op::Undef => {
                // (A value WGSL cannot hold has no code: it is defined, and an instruction that uses it fails in `operand_code`.)
                if !self.has_value_form(rt) {
                    self.undefs.insert(id, rt);
                    return Ok(());
                }
                let c = format!("{}()", self.wt(rt)?);
                return self.def(id, rt, &c);
            }
            // -- memory
            Op::Load => {
                let p = self.ptr_for(w[2], rt)?;
                // A tensor is used through the pointer (see `tensors.rs`).
                if matches!(self.t(rt), Ok(SType::Tensor { .. })) {
                    self.values.insert(id, Val::Ptr(p));
                    return Ok(());
                }
                if p.kind == PKind::Sel && self.is_opaque_type(p.ty) {
                    let h = self.select_handles(&p)?;
                    self.values.insert(id, Val::Handle(HandleVal { gt: h.0, handles: h.1, dyn_: Some(h.2) }));
                    return Ok(());
                }
                if p.kind == PKind::Handles {
                    let gt = p.handle_type.clone().ok_or_else(|| CompileError::internal("Cannot read properties of undefined"))?;
                    let hs = p.handles.clone().unwrap_or_default();
                    if hs.len() != 1 && p.dyn_.is_none() {
                        return fail("cannot load an array of samplers as a value");
                    }
                    self.values.insert(id, Val::Handle(HandleVal { gt, handles: hs, dyn_: p.dyn_.clone() }));
                    return Ok(());
                }
                let l = self.load(&p)?;
                // A variable holding a pointer (Function-scope variables of pointer type with variable pointers).
                if self.is_dyn_ptr_type(rt) {
                    return self.vp_define(id, rt, &l);
                }
                return self.def(id, rt, &l);
            }
            // (A structure without members has no bytes: storing it leaves the memory at its place as it was.)
            Op::Store if self.value_type(w[1]).is_ok_and(|t| self.is_empty_struct(t)) => return Ok(()),
            Op::CopyMemory if self.copy_type(w[0], w[1]).is_ok_and(|t| self.is_empty_struct(t)) => return Ok(()),
            Op::Store => {
                let p = match self.value_type(w[1]) {
                    Ok(vt) => self.ptr_for(w[0], vt)?,
                    Err(_) => self.ptr_of(w[0])?,
                };
                let v = if self.type_of(w[1]).is_ok_and(|t| self.is_dyn_ptr_type(t)) { self.vp_operand(w[1])? } else { self.operand_code(w[1])? };
                for l in self.store(&p, &v)? {
                    self.emit(&l);
                }
                return Ok(());
            }
            Op::CopyMemory => {
                // (The type it copies is the pointee of whichever pointer is typed.)
                let (dst, src) = match self.copy_type(w[0], w[1]) {
                    Ok(t) if self.untyped_mode() => (self.ptr_for(w[0], t)?, self.ptr_for(w[1], t)?),
                    _ => (self.ptr_of(w[0])?, self.ptr_of(w[1])?),
                };
                let v = self.load(&src)?;
                for l in self.store(&dst, &v)? {
                    self.emit(&l);
                }
                return Ok(());
            }
            Op::AccessChain | Op::InBoundsAccessChain => {
                let mut p = self.ptr_of(w[2])?;
                for ix in w.sub(3) {
                    // A 64-bit integer constant (ConstScalar::Big) indexes like any other.
                    let idx = self.index_idx(*ix)?;
                    p = self.step(&p, &idx)?;
                }
                self.values.insert(id, Val::Ptr(p));
                return Ok(());
            }
            Op::RawAccessChainNV => return self.raw_access_chain(ins),
            Op::PtrAccessChain | Op::InBoundsPtrAccessChain => return self.vp_ptr_access_chain(ins),
            Op::PtrEqual | Op::PtrNotEqual | Op::PtrDiff => return self.vp_compare(ins),
            Op::ImageTexelPointer => {
                let img = self.ptr_of(w[2])?;
                if img.kind != PKind::Handles {
                    return fail("OpImageTexelPointer requires an image variable");
                }
                if img.handles.as_ref().is_some_and(|h| h.first().is_some_and(|x| x.is_bindless())) {
                    return self.bindless_texel_pointer(&img, id, rt, w[3], w[4]);
                }
                // (No pointee type: the atomic instruction's result type is used.)
                let mut p = Ptr::new(PKind::Texel, "", rep_nat(), 0);
                p.texel = Some(Box::new(TexelPtr { img, coord: w[3], sample: w[4] }));
                self.values.insert(id, Val::Ptr(p));
                return Ok(());
            }
            Op::ArrayLength => {
                let p = self.ptr_of(w[2])?;
                if p.kind == PKind::Raw {
                    // (A 64-bit result is the whole count, `SPV_EXT_shader_64bit_indexing`.)
                    let code = if self.is_int64(rt) {
                        self.raw_array_length64(&p, w[3])?
                    } else {
                        let n = self.raw_array_length(&p, w[3])?;
                        self.to_result(&n, ScalarKind::Uint, rt)?
                    };
                    return self.def(id, rt, &code);
                }
                self.t(p.ty)?;
                let f = match &*p.rep {
                    Rep::Struct { names, .. } => names.get(w[3] as usize).cloned(),
                    _ => self.field_names(p.ty)?.get(w[3] as usize).cloned(),
                }
                .unwrap_or_else(|| "undefined".into());
                let code = self.to_result(&format!("arrayLength(&{}.{f})", p.ref_), ScalarKind::Uint, rt)?;
                return self.def(id, rt, &code);
            }
            // The copy of a constant array that WGSL cannot hold is the same constant under the other type.
            Op::CopyLogical | Op::CopyObject if self.is_big_const(w[2]) => {
                let (v, spec) = (self.consts[&w[2]].v.clone(), self.consts[&w[2]].spec);
                self.consts.insert(id, ConstEntry { ty: rt, v, spec });
                return Ok(());
            }
            // (SPV_KHR_expect_assume: the expected value is a hint only.)
            // A logical copy between two types of equal shape (their layouts differ): the WGSL structures are distinct types.
            Op::CopyLogical if self.type_of(w[2]).is_ok_and(|s| s != rt) && !self.is_textual_type(rt) => {
                let src = self.type_of(w[2])?;
                let a = self.operand_code(w[2])?;
                let code = self.logical_copy(&a, src, rt)?;
                return self.def(id, rt, &code);
            }
            Op::CopyObject | Op::CopyLogical | Op::ExpectKHR => {
                if let Some(v) = self.values.get(&w[2]) {
                    if !matches!(v, Val::Expr(_)) {
                        let v = v.clone();
                        self.values.insert(id, v);
                        return Ok(());
                    }
                }
                let c = self.operand_code(w[2])?;
                return self.def(id, rt, &c);
            }
            Op::Variable => return fail("internal: function variable outside the entry block"),
            Op::FunctionCall => return self.emit_call(ins),
            // -- conversions
            Op::ConvertFToU | Op::ConvertFToS => {
                let h = self.wt(rt)?;
                let a = self.operand_code(w[2])?;
                let top = match self.t(rt)? {
                    SType::Vector { comp, .. } => self.t(comp)?,
                    t => t,
                };
                // WGSL clamps to the largest single below 2^31 (2^32): past the range the result is the integer type's largest value.
                let c = match top {
                    SType::Int { width: 32, signed } => {
                        let n = self.comp_count(rt)?;
                        let x = self.tr.fresh("fi");
                        self.emit(&format!("let {x} = {a};"));
                        let (limit, max) = if signed { ("2147483648.0", "2147483647i") } else { ("4294967296.0", "4294967295u") };
                        let f = if n > 1 { format!("vec{n}<f32>") } else { "f32".to_string() };
                        format!("select({h}({x}), {h}({max}), {x} >= {f}({limit}))")
                    }
                    _ => format!("{h}({a})"),
                };
                return self.def(id, rt, &c);
            }
            Op::ConvertSToF | Op::ConvertUToF => {
                let h = self.wt(rt)?;
                let from = if op == Op::ConvertSToF { ScalarKind::Int } else { ScalarKind::Uint };
                let mut c = format!("{h}({})", self.as_kind(w[2], from)?);
                // (An integer beyond the largest finite float8 value converts to it when the instruction says so.)
                if self.deco(id, crate::spirv::spirv::Decoration::SaturatedToLargestFloat8NormalConversionEXT).is_some() {
                    c = self.float8_saturate(rt, &c);
                }
                return self.def(id, rt, &c);
            }
            Op::UConvert | Op::SConvert => {
                // The operand is read as the instruction says (sign- or zero-extended when narrow), then given the
                // result's signedness.
                let from = if op == Op::SConvert { ScalarKind::Int } else { ScalarKind::Uint };
                let mut c = self.as_kind(w[2], from)?;
                if let Some(k) = self.rk(rt).filter(|k| *k != from && matches!(k, ScalarKind::Int | ScalarKind::Uint)) {
                    c = format!("bitcast<{}>({c})", self.wt_kind(rt, k)?);
                }
                return self.def(id, rt, &c);
            }
            Op::BitcastExtractEXT => return self.emit_bitcast_extract(ins),
            Op::FConvert => {
                // (A microscaling format is converted from its bits.)
                let mut c = match self.mx_decode(w[2])? {
                    Some(d) => d,
                    None => self.operand_code(w[2])?,
                };
                // Rounding toward zero (the default is to nearest even, which the result's normalization applies).
                if self.deco0(id, crate::spirv::spirv::Decoration::FPRoundingMode) == Some(1) && self.narrow_of(rt).is_some_and(|n| n.0 == super::narrow::Narrow::F16) {
                    c = self.f16_toward_zero(rt, &c);
                }
                // SaturatedToLargestFloat8NormalConversionEXT: an overflow converts to the largest finite value.
                if self.deco(id, crate::spirv::spirv::Decoration::SaturatedToLargestFloat8NormalConversionEXT).is_some() {
                    c = self.float8_saturate(rt, &c);
                }
                return self.def(id, rt, &c);
            }
            Op::QuantizeToF16 => {
                let a = self.operand_code(w[2])?;
                let c = self.quantize_to_f16(rt, &a);
                return self.def(id, rt, &c);
            }
            Op::Bitcast => {
                let src = self.type_of(w[2])?;
                let from = self.wt(src)?;
                let to = self.wt(rt)?;
                let a = self.operand_code(w[2])?;
                if let Some(c) = self.mx_bitcast(&a, src, rt)? {
                    return self.def(id, rt, &c);
                }
                if let Some(c) = self.narrow_bitcast(&a, src, rt)? {
                    return self.def(id, rt, &c);
                }
                // The bits of a constant may be those of an infinity or a NaN, and WGSL refuses such a float made at module creation.
                let a = match self.word_shape(src) {
                    Some((k, n)) if self.consts.contains_key(&w[2]) && to.contains("f32") => self.opaque_word(&a, k, n),
                    _ => a,
                };
                return self.def(id, rt, &if from == to { a } else { format!("bitcast<{to}>({a})") });
            }
            // -- arithmetic
            Op::SNegate => {
                let a = self.as_kind(w[2], ScalarKind::Int)?;
                let c = self.to_result(&format!("(-{a})"), ScalarKind::Int, rt)?;
                return self.def(id, rt, &c);
            }
            Op::FNegate => {
                let a = self.operand_code(w[2])?;
                return self.def(id, rt, &format!("(-{a})"));
            }
            Op::IAdd => {
                let k = self.rk(rt);
                return self.bin(w, id, rt, "+", k);
            }
            Op::ISub => {
                let k = self.rk(rt);
                return self.bin(w, id, rt, "-", k);
            }
            Op::IMul => {
                let k = self.rk(rt);
                return self.bin(w, id, rt, "*", k);
            }
            Op::UDiv => return self.bin(w, id, rt, "/", Some(ScalarKind::Uint)),
            Op::SDiv => return self.bin(w, id, rt, "/", Some(ScalarKind::Int)),
            Op::UMod => return self.bin(w, id, rt, "%", Some(ScalarKind::Uint)),
            Op::SRem => return self.bin(w, id, rt, "%", Some(ScalarKind::Int)),
            Op::SMod => {
                let x = self.as_kind(w[2], ScalarKind::Int)?;
                let y = self.as_kind(w[3], ScalarKind::Int)?;
                let it = self.wt_kind(rt, ScalarKind::Int)?;
                let r = self.tr.fresh("m");
                let yv = self.tr.fresh("m");
                self.emit(&format!("let {yv}: {it} = {y};"));
                self.emit(&format!("let {r}: {it} = {x} % {yv};"));
                let zero = format!("{it}(0)");
                let c = self.to_result(
                    &format!("select({r}, {r} + {yv}, ({r} != {zero}) & (({r} < {zero}) != ({yv} < {zero})))"),
                    ScalarKind::Int,
                    rt,
                )?;
                return self.def(id, rt, &c);
            }
            Op::FAdd => return self.fcmp(w, id, rt, "+"),
            Op::FSub => return self.fcmp(w, id, rt, "-"),
            Op::FMul => return self.fcmp(w, id, rt, "*"),
            Op::FDiv => return self.fcmp(w, id, rt, "/"),
            Op::FRem => return self.fcmp(w, id, rt, "%"),
            Op::FMod => {
                let x = self.tr.fresh("m");
                let y = self.tr.fresh("m");
                let a2 = self.operand_code(w[2])?;
                self.emit(&format!("let {x} = {a2};"));
                let a3 = self.operand_code(w[3])?;
                self.emit(&format!("let {y} = {a3};"));
                return self.def(id, rt, &format!("({x} - {y} * floor({x} / {y}))"));
            }
            Op::VectorTimesScalar | Op::MatrixTimesScalar | Op::VectorTimesMatrix | Op::MatrixTimesVector | Op::MatrixTimesMatrix => {
                return self.fcmp(w, id, rt, "*")
            }
            Op::OuterProduct => {
                let cols = self.comp_count(self.type_of(w[3])?)?;
                let x = self.tr.fresh("o");
                let y = self.tr.fresh("o");
                let a2 = self.operand_code(w[2])?;
                self.emit(&format!("let {x} = {a2};"));
                let a3 = self.operand_code(w[3])?;
                self.emit(&format!("let {y} = {a3};"));
                let head = self.wt(rt)?;
                let parts: Vec<String> = (0..cols).map(|i| format!("{x} * {y}.{}", swz(i as usize))).collect();
                return self.def(id, rt, &format!("{head}({})", parts.join(", ")));
            }
            Op::SDot | Op::UDot | Op::SUDot | Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat => return self.emit_dot_product(ins),
            Op::Dot => {
                let (a, b) = (self.operand_code(w[2])?, self.operand_code(w[3])?);
                return self.call1(id, rt, "dot", &[a, b]);
            }
            Op::Transpose => {
                let a = self.operand_code(w[2])?;
                return self.call1(id, rt, "transpose", &[a]);
            }
            Op::IAddCarry | Op::ISubBorrow => {
                let x = self.tr.fresh("c");
                let y = self.tr.fresh("c");
                let r = self.tr.fresh("c");
                let SType::Struct { members } = self.t(rt)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'members')")) };
                let ut = self.wt(members[0])?;
                let a2 = self.as_kind(w[2], ScalarKind::Uint)?;
                self.emit(&format!("let {x} = {a2};"));
                let a3 = self.as_kind(w[3], ScalarKind::Uint)?;
                self.emit(&format!("let {y} = {a3};"));
                self.emit(&format!("let {r} = {x} {} {y};", if op == Op::IAddCarry { "+" } else { "-" }));
                let flag = if op == Op::IAddCarry { format!("{r} < {x}") } else { format!("{x} < {y}") };
                let head = self.wt(rt)?;
                return self.def(id, rt, &format!("{head}({r}, select({ut}(0u), {ut}(1u), {flag}))"));
            }
            Op::UMulExtended | Op::SMulExtended => {
                // Result { low bits, high bits } through the GLSL umulExtended / imulExtended helper.
                let signed = op == Op::SMulExtended;
                let k = if signed { ScalarKind::Int } else { ScalarKind::Uint };
                let t = self.type_of(w[2])?;
                let n = self.comp_count(t)?;
                if let Some(bits) = self.narrow_bits(t) {
                    // The product of two integers of 8 or 16 bits fits the 32 of their operands: its low bits are the low half, the bits
                    // above them the high one.
                    let (a, b) = (self.as_kind(w[2], k)?, self.as_kind(w[3], k)?);
                    let p = self.tr.fresh("mx");
                    self.emit(&format!("let {p} = ({a} * {b});"));
                    let amount = if n > 1 { format!("vec{n}<u32>({bits}u)") } else { format!("{bits}u") };
                    let SType::Struct { members: sm } = self.t(rt)? else { return fail("the result of OpUMulExtended is not a structure") };
                    let head = self.wt(rt)?;
                    let (lo, hi) = (self.normalize_narrow(sm[0], &p), self.normalize_narrow(sm[1], &format!("({p} >> {amount})")));
                    let (lo_c, hi_c) = (self.to_result(&lo, k, sm[0])?, self.to_result(&hi, k, sm[1])?);
                    return self.def(id, rt, &format!("{head}({lo_c}, {hi_c})"));
                }
                let f = mul_extended_helper(&mut self.tr, signed)?;
                let x = self.tr.fresh("mx");
                let y = self.tr.fresh("mx");
                let hi = self.tr.fresh("mx");
                let lo = self.tr.fresh("mx");
                let wk = self.wt_kind(t, k)?;
                let a2 = self.as_kind(w[2], k)?;
                self.emit(&format!("let {x} = {a2};"));
                let a3 = self.as_kind(w[3], k)?;
                self.emit(&format!("let {y} = {a3};"));
                self.emit(&format!("var {hi}: {wk};"));
                self.emit(&format!("var {lo}: {wk};"));
                if n == 1 {
                    self.emit(&format!("{f}({x}, {y}, &{hi}, &{lo});"));
                } else {
                    let st = if signed { "i32" } else { "u32" };
                    for i in 0..n {
                        let h = self.tr.fresh("mx");
                        let l = self.tr.fresh("mx");
                        self.emit(&format!("var {h}: {st};"));
                        self.emit(&format!("var {l}: {st};"));
                        self.emit(&format!("{f}({x}[{i}], {y}[{i}], &{h}, &{l});"));
                        self.emit(&format!("{hi}[{i}] = {h};"));
                        self.emit(&format!("{lo}[{i}] = {l};"));
                    }
                }
                let SType::Struct { members: sm } = self.t(rt)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'members')")) };
                let head = self.wt(rt)?;
                let lo_c = self.to_result(&lo, k, sm[0])?;
                let hi_c = self.to_result(&hi, k, sm[1])?;
                return self.def(id, rt, &format!("{head}({lo_c}, {hi_c})"));
            }
            // -- logical / comparison
            Op::Any => {
                let a = self.operand_code(w[2])?;
                return self.call1(id, rt, "any", &[a]);
            }
            Op::All => {
                let a = self.operand_code(w[2])?;
                return self.call1(id, rt, "all", &[a]);
            }
            Op::IsNan | Op::IsInf | Op::IsFinite => {
                let n = self.comp_count(self.type_of(w[2])?)?;
                let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
                let a = self.operand_code(w[2])?;
                let bits = format!("(bitcast<{u}>({a}) & {u}(0x7fffffffu))");
                let inf = format!("{u}(0x7f800000u)");
                let c = if op == Op::IsNan {
                    format!("({bits} > {inf})")
                } else if op == Op::IsInf {
                    format!("({bits} == {inf})")
                } else {
                    format!("({bits} < {inf})")
                };
                return self.def(id, rt, &c);
            }
            Op::SignBitSet => {
                let n = self.comp_count(self.type_of(w[2])?)?;
                let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
                let a = self.operand_code(w[2])?;
                return self.def(id, rt, &format!("((bitcast<{u}>({a}) >> {u}(31u)) != {u}(0u))"));
            }
            Op::LogicalEqual => return self.fcmp(w, id, rt, "=="),
            Op::LogicalNotEqual => return self.fcmp(w, id, rt, "!="),
            Op::LogicalOr => return self.fcmp(w, id, rt, "|"),
            Op::LogicalAnd => return self.fcmp(w, id, rt, "&"),
            Op::LogicalNot => {
                let a = self.operand_code(w[2])?;
                return self.def(id, rt, &format!("!({a})"));
            }
            Op::Select => {
                let t = self.t(rt)?;
                if matches!(t, SType::Bool | SType::Int { .. } | SType::Float { .. } | SType::Vector { .. }) {
                    let (a4, a3, a2) = (self.operand_code(w[4])?, self.operand_code(w[3])?, self.operand_code(w[2])?);
                    return self.def(id, rt, &format!("select({a4}, {a3}, {a2})"));
                }
                if self.is_dyn_ptr_type(rt) {
                    let c = self.operand_code(w[2])?;
                    let (a, b) = (self.vp_operand(w[3])?, self.vp_operand(w[4])?);
                    return self.vp_define(id, rt, &format!("select({b}, {a}, {c})"));
                }
                if self.is_textual_type(rt) {
                    return fail("selecting between pointers or images is not supported");
                }
                let tmp = self.tr.fresh("sel");
                let wt = self.wt(rt)?;
                self.emit(&format!("var {tmp}: {wt};"));
                let (a2, a3, a4) = (self.operand_code(w[2])?, self.operand_code(w[3])?, self.operand_code(w[4])?);
                self.emit(&format!("if ({a2}) {{ {tmp} = {a3}; }} else {{ {tmp} = {a4}; }}"));
                return self.def(id, rt, &tmp);
            }
            Op::IEqual | Op::INotEqual => {
                let t = self.type_of(w[2])?;
                let k = self.rk(t);
                return self.cmp(w, id, rt, if op == Op::IEqual { "==" } else { "!=" }, k);
            }
            Op::UGreaterThan => return self.cmp(w, id, rt, ">", Some(ScalarKind::Uint)),
            Op::SGreaterThan => return self.cmp(w, id, rt, ">", Some(ScalarKind::Int)),
            Op::UGreaterThanEqual => return self.cmp(w, id, rt, ">=", Some(ScalarKind::Uint)),
            Op::SGreaterThanEqual => return self.cmp(w, id, rt, ">=", Some(ScalarKind::Int)),
            Op::ULessThan => return self.cmp(w, id, rt, "<", Some(ScalarKind::Uint)),
            Op::SLessThan => return self.cmp(w, id, rt, "<", Some(ScalarKind::Int)),
            Op::ULessThanEqual => return self.cmp(w, id, rt, "<=", Some(ScalarKind::Uint)),
            Op::SLessThanEqual => return self.cmp(w, id, rt, "<=", Some(ScalarKind::Int)),
            // Ordered / unordered comparisons decide NaN operands from their bits (drivers may assume no NaNs).
            Op::FOrdEqual => return self.ordered(w, id, rt, "=="),
            Op::FOrdNotEqual => return self.ordered(w, id, rt, "!="),
            Op::FOrdLessThan => return self.ordered(w, id, rt, "<"),
            Op::FOrdGreaterThan => return self.ordered(w, id, rt, ">"),
            Op::FOrdLessThanEqual => return self.ordered(w, id, rt, "<="),
            Op::FOrdGreaterThanEqual => return self.ordered(w, id, rt, ">="),
            Op::FUnordEqual => return self.unordered(w, id, rt, "=="),
            Op::FUnordNotEqual => return self.unordered(w, id, rt, "!="),
            Op::FUnordLessThan => return self.unordered(w, id, rt, "<"),
            Op::FUnordGreaterThan => return self.unordered(w, id, rt, ">"),
            Op::FUnordLessThanEqual => return self.unordered(w, id, rt, "<="),
            Op::FUnordGreaterThanEqual => return self.unordered(w, id, rt, ">="),
            // -- bits
            Op::ShiftRightLogical | Op::ShiftRightArithmetic | Op::ShiftLeftLogical => {
                let k = if op == Op::ShiftRightLogical {
                    Some(ScalarKind::Uint)
                } else if op == Op::ShiftRightArithmetic {
                    Some(ScalarKind::Int)
                } else {
                    self.rk(rt)
                };
                let sym = if op == Op::ShiftLeftLogical { "<<" } else { ">>" };
                let mut sh = self.as_kind(w[3], ScalarKind::Uint)?;
                // (A constant count of 32 or more is undefined in SPIR-V and refused by WGSL.)
                if let (Some(c), Some((_, n))) = (self.const_numbers(w[3]), self.type_of(w[3]).ok().and_then(|t| self.word_shape(t))) {
                    if c.iter().any(|c| !(0.0..32.0).contains(c)) {
                        sh = self.opaque_word(&sh, ScalarKind::Uint, n);
                    }
                }
                let x = self.as_kind_opt(w[2], k)?;
                let c = self.to_result_opt(&format!("({x} {sym} {sh})"), k, rt)?;
                return self.def(id, rt, &c);
            }
            Op::BitwiseOr => {
                let k = self.rk(rt);
                return self.bin(w, id, rt, "|", k);
            }
            Op::BitwiseXor => {
                let k = self.rk(rt);
                return self.bin(w, id, rt, "^", k);
            }
            Op::BitwiseAnd => {
                let k = self.rk(rt);
                return self.bin(w, id, rt, "&", k);
            }
            Op::Not => {
                let k = self.rk(rt);
                let a = self.as_kind_opt(w[2], k)?;
                return self.def(id, rt, &format!("(~{a})"));
            }
            Op::BitFieldInsert => {
                let k = self.rk(rt);
                let (a2, a3) = (self.as_kind_opt(w[2], k)?, self.as_kind_opt(w[3], k)?);
                let (a4, a5) = self.bit_field_operands(w[4], w[5])?;
                return self.def(id, rt, &format!("insertBits({a2}, {a3}, u32({a4}), u32({a5}))"));
            }
            Op::BitFieldSExtract => {
                let a2 = self.as_kind(w[2], ScalarKind::Int)?;
                let (a3, a4) = self.bit_field_operands(w[3], w[4])?;
                let c = self.to_result(&format!("extractBits({a2}, u32({a3}), u32({a4}))"), ScalarKind::Int, rt)?;
                return self.def(id, rt, &c);
            }
            Op::BitFieldUExtract => {
                let a2 = self.as_kind(w[2], ScalarKind::Uint)?;
                let (a3, a4) = self.bit_field_operands(w[3], w[4])?;
                let c = self.to_result(&format!("extractBits({a2}, u32({a3}), u32({a4}))"), ScalarKind::Uint, rt)?;
                return self.def(id, rt, &c);
            }
            Op::BitReverse => {
                if let Some(bits) = self.narrow_bits(rt) {
                    // The narrow bits reversed in their own width.
                    let a = self.as_kind(w[2], ScalarKind::Uint)?;
                    let n = self.comp_count(rt)?;
                    let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
                    let c = self.to_result(&format!("(reverseBits({a}) >> {u}({}u))", 32 - bits), ScalarKind::Uint, rt)?;
                    return self.def(id, rt, &c);
                }
                let k = self.rk(rt);
                let a = self.as_kind_opt(w[2], k)?;
                return self.def(id, rt, &format!("reverseBits({a})"));
            }
            Op::BitCount => {
                let t = self.type_of(w[2])?;
                if self.narrow_bits(t).is_some() {
                    // Only the narrow bits count.
                    let a = self.as_kind(w[2], ScalarKind::Uint)?;
                    let c = self.to_result(&format!("countOneBits({a})"), ScalarKind::Uint, rt)?;
                    return self.def(id, rt, &c);
                }
                let k = self.rk(t);
                let a = self.operand_code(w[2])?;
                let c = self.to_result_opt(&format!("countOneBits({a})"), k, rt)?;
                return self.def(id, rt, &c);
            }
            // -- derivatives
            Op::DPdx | Op::DPdy | Op::Fwidth | Op::DPdxFine | Op::DPdyFine | Op::FwidthFine | Op::DPdxCoarse | Op::DPdyCoarse
            | Op::FwidthCoarse => {
                if self.stage == crate::translator::stage_types::ShaderStage::Compute && self.tr.derivative_group.is_some() {
                    // SPV_KHR_compute_shader_derivatives: the quad of the derivative group exchanges the values.
                    let a = self.operand_code(w[2])?;
                    let t = self.gtype(self.type_of(w[2])?)?;
                    let coarse = matches!(op, Op::DPdxCoarse | Op::DPdyCoarse | Op::FwidthCoarse);
                    let mut pre: Vec<String> = Vec::new();
                    let code = if matches!(op, Op::Fwidth | Op::FwidthFine | Op::FwidthCoarse) {
                        let dx = self.tr.compute_derivative_of(&a, &t, 'x', coarse, &mut pre).map_err(|e| wrap_err("fwidth", e))?.code;
                        let dy = self.tr.compute_derivative_of(&a, &t, 'y', coarse, &mut pre).map_err(|e| wrap_err("fwidth", e))?.code;
                        format!("(abs({dx}) + abs({dy}))")
                    } else {
                        let axis = if matches!(op, Op::DPdx | Op::DPdxFine | Op::DPdxCoarse) { 'x' } else { 'y' };
                        self.tr.compute_derivative_of(&a, &t, axis, coarse, &mut pre).map_err(|e| wrap_err("derivative", e))?.code
                    };
                    for l in &pre {
                        self.emit(l);
                    }
                    return self.def(id, rt, &code);
                }
                if self.stage != crate::translator::stage_types::ShaderStage::Fragment {
                    let c = format!("{}()", self.wt(rt)?);
                    return self.def(id, rt, &c);
                }
                let f = match op {
                    Op::DPdx => "dpdx",
                    Op::DPdy => "dpdy",
                    Op::Fwidth => "fwidth",
                    Op::DPdxFine => "dpdxFine",
                    Op::DPdyFine => "dpdyFine",
                    Op::FwidthFine => "fwidthFine",
                    Op::DPdxCoarse => "dpdxCoarse",
                    Op::DPdyCoarse => "dpdyCoarse",
                    _ => "fwidthCoarse",
                };
                let a = self.operand_code(w[2])?;
                return self.call1(id, rt, f, &[a]);
            }
            // -- composites
            Op::CompositeConstruct => {
                let t = self.t(rt)?;
                let mut parts = Vec::new();
                for x in w.sub(2) {
                    parts.push(self.operand_code(*x)?);
                }
                if matches!(t, SType::Vector { .. }) && parts.len() == 1 {
                    self.comp_count(self.type_of(w[2])?)?;
                }
                let head = self.wt(rt)?;
                return self.def(id, rt, &format!("{head}({})", parts.join(", ")));
            }
            Op::CompositeExtract => {
                let mut code = self.operand_code(w[2])?;
                let mut t = self.type_of(w[2])?;
                for ix in w.sub(3) {
                    let r = self.subscript(&code, t, &ix.to_string(), *ix as i64)?;
                    code = r.0;
                    t = r.1;
                }
                // (A pointer taken out of a composite is a pointer value again.)
                if self.is_dyn_ptr_type(rt) {
                    return self.vp_define(id, rt, &code);
                }
                return self.def(id, rt, &code);
            }
            Op::CompositeInsert => {
                let tmp = format!("t{id}");
                let a3 = self.operand_code(w[3])?;
                self.emit(&format!("var {tmp} = {a3};"));
                let mut code = tmp.clone();
                let mut t = rt;
                for ix in w.sub(4) {
                    let r = self.subscript(&code, t, &ix.to_string(), *ix as i64)?;
                    code = r.0;
                    t = r.1;
                }
                let a2 = self.operand_code(w[2])?;
                self.emit(&format!("{code} = {a2};"));
                return self.def(id, rt, &tmp);
            }
            Op::VectorShuffle => {
                let n1 = self.comp_count(self.type_of(w[2])?)?;
                let sel: Vec<(u32, usize)> = w
                    .sub(4)
                    .iter()
                    .map(|c| {
                        if *c == 0xffff_ffff {
                            (0, 0)
                        } else if (*c as i64) < n1 {
                            (0, *c as usize)
                        } else {
                            (1, (*c as i64 - n1) as usize)
                        }
                    })
                    .collect();
                let v1 = self.operand_code(w[2])?;
                let v2 = self.operand_code(w[3])?;
                let sw = |s: &[(u32, usize)]| s.iter().map(|x| swz(x.1)).collect::<String>();
                if sel.iter().all(|x| x.0 == 0) {
                    return self.def(id, rt, &format!("{v1}.{}", sw(&sel)));
                } else if sel.iter().all(|x| x.0 == 1) {
                    return self.def(id, rt, &format!("{v2}.{}", sw(&sel)));
                }
                let head = self.wt(rt)?;
                let parts: Vec<String> = sel.iter().map(|x| format!("{}.{}", if x.0 == 1 { &v2 } else { &v1 }, swz(x.1))).collect();
                return self.def(id, rt, &format!("{head}({})", parts.join(", ")));
            }
            Op::VectorExtractDynamic => {
                let (a2, a3) = (self.operand_code(w[2])?, self.operand_code(w[3])?);
                return self.def(id, rt, &format!("{a2}[{a3}]"));
            }
            Op::VectorInsertDynamic => {
                let tmp = format!("t{id}");
                let a2 = self.operand_code(w[2])?;
                self.emit(&format!("var {tmp} = {a2};"));
                let (a4, a3) = (self.operand_code(w[4])?, self.operand_code(w[3])?);
                self.emit(&format!("{tmp}[{a4}] = {a3};"));
                return self.def(id, rt, &tmp);
            }
            // -- extended instructions
            Op::ExtInst => return self.emit_ext(ins),
            // -- images
            // Vulkan environment: a separate image and sampler paired into a combined handle (the code samples natively).
            Op::SampledImage if self.env == SpirvEnv::Vulkan => {
                let img = self.handle_of(w[2])?;
                let smp = self.handle_of(w[3])?;
                let h = self.pair_handles(&img, &smp)?;
                for hd in h.handles.iter().filter(|x| !x.is_bindless()) {
                    let pair = (hd.tex.clone(), hd.smp.clone());
                    if !self.sampler_pairs.contains(&pair) {
                        self.sampler_pairs.push(pair);
                    }
                }
                // A sampler an image that is compared against is used with is a comparison sampler.
                if matches!(&img.gt, GType::Sampler(sg) if sg.shadow) {
                    for hd in &smp.handles {
                        for d in self.descriptors.iter_mut().filter(|d| d.kind == DescriptorKind::Sampler && d.var == hd.smp) {
                            d.comparison = true;
                        }
                    }
                }
                self.values.insert(id, Val::Handle(h));
                return Ok(());
            }
            Op::SampledImage => return fail("separate images and samplers are not supported in OpenGL SPIR-V"),
            Op::Image => {
                let h = self.handle_of(w[2])?;
                self.values.insert(id, Val::Handle(h));
                return Ok(());
            }
            Op::ImageSampleImplicitLod | Op::ImageSampleExplicitLod | Op::ImageSampleDrefImplicitLod | Op::ImageSampleDrefExplicitLod
            | Op::ImageSampleProjImplicitLod | Op::ImageSampleProjExplicitLod | Op::ImageSampleProjDrefImplicitLod
            | Op::ImageSampleProjDrefExplicitLod | Op::ImageFetch | Op::ImageGather | Op::ImageDrefGather | Op::ImageRead
            | Op::ImageWrite | Op::ImageQuerySizeLod | Op::ImageQuerySize | Op::ImageQueryLevels | Op::ImageQuerySamples
            | Op::ImageQueryLod | Op::ImageSparseSampleImplicitLod | Op::ImageSparseSampleExplicitLod
            | Op::ImageSparseSampleDrefImplicitLod | Op::ImageSparseSampleDrefExplicitLod | Op::ImageSparseFetch
            | Op::ImageSparseGather | Op::ImageSparseDrefGather | Op::ImageSparseRead => return self.emit_image(ins),
            Op::ColorAttachmentReadEXT | Op::DepthAttachmentReadEXT | Op::StencilAttachmentReadEXT => return self.emit_tile_read(ins),
            Op::ImageSparseTexelsResident => {
                let a = self.as_kind(w[2], ScalarKind::Int)?;
                return self.def(id, rt, &format!("({a} == 0i)"));
            }
            // -- atomics & barriers
            Op::MemoryBarrier => return self.emit_fence(w[0], w[1], SEMANTICS_FENCE),
            Op::ControlBarrier => {
                use crate::translator::stage_types::ShaderStage;
                // (Its memory semantics make it a fence too: the accesses after it depend on the ones before.)
                if self.tr.layout.fence && self.const_int(w[2]).is_ok_and(|s| s as u32 & super::calls_atomics::SEMANTICS_FENCE != 0) {
                    self.emit("_w_fz = _w_acc * _w_fsrc();");
                }
                if self.stage == ShaderStage::Compute {
                    self.emit_compute_barrier();
                } else if self.stage == ShaderStage::TessControl {
                    self.emit("workgroupBarrier();");
                }
                return Ok(());
            }
            Op::AtomicLoad | Op::AtomicStore | Op::AtomicExchange | Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak
            | Op::AtomicIIncrement | Op::AtomicIDecrement | Op::AtomicIAdd | Op::AtomicISub | Op::AtomicSMin | Op::AtomicUMin
            | Op::AtomicSMax | Op::AtomicUMax | Op::AtomicAnd | Op::AtomicOr | Op::AtomicXor | Op::AtomicFMinEXT | Op::AtomicFMaxEXT
            | Op::AtomicFAddEXT => {
                self.emit_atomic_fence(ins, true)?;
                self.emit_atomic(ins)?;
                return self.emit_atomic_fence(ins, false);
            }
            Op::DemoteToHelperInvocation => {
                self.enables.insert("_discards".to_string());
                let flag = self.tr.demoted_flag();
                if self.fragment_rate() {
                    self.emit(&format!("if (_wfsr_lead) {{ {flag} = true; _wfsr_killed = true; discard; }}"));
                    return Ok(());
                }
                self.emit(&format!("{flag} = true;"));
                // (A demoted invocation takes no part in the emulated subgroup operations.)
                if !self.sg_fns.is_empty() {
                    self.tr.sg_pred_state();
                    self.emit("_wsg_live = false;");
                }
                self.emit("discard;");
                return Ok(());
            }
            Op::ReadClockKHR => {
                let clock = self.tr.clock_function()?;
                return self.def(id, rt, &format!("{clock}()"));
            }
            Op::IsHelperInvocationEXT => {
                let code = match self.tr.helper_invocation_code()? {
                    Some(h) if !h.is_empty() => format!("({h} || {})", self.tr.demoted_flag()),
                    _ => "false".to_string(),
                };
                return self.def(id, rt, &code);
            }
            Op::SetMeshOutputsEXT => return self.emit_set_mesh_outputs(ins),
            Op::EmitVertex | Op::EndPrimitive | Op::EmitStreamVertex | Op::EndStreamPrimitive => {
                if self.stage != crate::translator::stage_types::ShaderStage::Geometry {
                    return fail("vertex emission is only allowed in geometry shaders");
                }
                let emit = op == Op::EmitVertex || op == Op::EmitStreamVertex;
                let stream = if op == Op::EmitStreamVertex || op == Op::EndStreamPrimitive { self.const_int(w[0])? as i64 } else { 0 };
                if !(0..4).contains(&stream) {
                    return fail(format!("vertex stream {stream} out of range"));
                }
                self.gs.streams = Some(self.gs.streams.unwrap_or(1).max(stream + 1));
                // Implemented by the geometry shader emulation (linker); streams 1-3 are lists of their own.
                if stream == 0 {
                    self.emit(if emit { "_w_gs_emit();" } else { "_w_gs_end();" });
                } else if emit {
                    self.emit(&format!("_w_gs_emit_s{stream}();"));
                } else {
                    // (Vulkan's streams 1 to 3 carry lines and triangles when the device says so; for points this does nothing.)
                    self.emit(&format!("_w_gs_end_s{stream}();"));
                }
                return Ok(());
            }
            _ => {}
        }
        if (op >= Op::GroupNonUniformElect && op <= Op::GroupNonUniformQuadSwap)
            || op == Op::GroupNonUniformPartitionNV
            || op == Op::GroupNonUniformRotateKHR
            || (Op::GroupIAddNonUniformAMD..=Op::GroupSMaxNonUniformAMD).contains(&op)
            || is_khr_subgroup_op(op)
        {
            return self.emit_subgroup_op(ins);
        }
        if op == Op::FragmentMaskFetchAMD || op == Op::FragmentFetchAMD {
            return self.emit_fragment_mask(ins);
        }
        fail(format!("unsupported SPIR-V instruction (opcode {op})"))
    }
}
