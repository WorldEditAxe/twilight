//! Function calls, atomics, GLSL.std.450 extended instructions. Ports `src/spirv/frontend/calls-atomics.ts`.
use crate::builtins::calls::emit_builtin_call;
use crate::error::CompileError;
use crate::fp64lib::fp64_helper;
use crate::spirv::spirv::{GLSLstd450 as X, Instruction, Op};
use crate::translator::stage_types::{DescriptorKind, SpirvEnv};
use crate::translator::symbols::EV;
use crate::types::{vec, GType, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::is_atomic64;
use super::subgroup_int64::wrap_err;

/// The ordering bits of the memory semantics (Acquire 0x2, Release 0x4, AcquireRelease 0x8, SequentiallyConsistent 0x10) that
/// make a fence, and the ones of its release and acquire sides.
pub(crate) const SEMANTICS_FENCE: u32 = 0x1e;
const SEMANTICS_RELEASE_SIDE: u32 = 0x1c;
/// The times an invocation tries to take the lock of the 64-bit atomics before it leaves the operation undone.
const ATOMIC64_TRIES: u32 = 1 << 20;
const SEMANTICS_ACQUIRE_SIDE: u32 = 0x1a;

/// The prefix of the name (in the stage's enables) of the address space whose addresses all the 64-bit atomic operations of a module
/// on device memory have (see [`LockKeys::By`]).
pub const LOCKS_BY_ADDRESS: &str = "_atomic64_by:";

/// The address space of the words of one block variable: addresses in it count from the start of the range its descriptor binds, so
/// that two descriptors of one memory (at different offsets) have different addresses for a location.
pub const RAW_SPACE: &str = "raw:";

/// How the 64-bit atomic operations of a module on device memory choose their lock (see `SpirvFrontend::lock_slot`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum LockKeys {
    /// Every operation so far has the address of its location in this address space (`raw:` and a block variable: the words of the
    /// block, `bda`: the device address space): it takes the lock its address hashes to.
    By(String),
    /// Some operation has no address, or the addresses are of several spaces: all take the same lock.
    One,
}

/// The call of an atomic function on a word of a texel of an image (see `SpirvFrontend::image_texel_words`).
type ImageWordAt = Box<dyn Fn(&mut SpirvFrontend, usize, &'static str, &[String], &str) -> String>;

/// The atomic `name(location, extra..)` as the stages without a barrier order it (`LayoutEmitter::fence`, see `memory_fence_decls`): a
/// load adds the fence value (zero at run time, but unknown to the compiler until the accesses before the last fence completed), the
/// operand of a store or read-modify-write is combined with it, and the result is fed into the state the next fence reads. Returns the
/// name and operands to call, and the function that takes the result in, if it does.
pub(crate) fn fence_atomic(fenced: bool, name: &'static str, extra: &[String], signed: bool) -> (&'static str, Vec<String>, Option<&'static str>) {
    if !fenced {
        return (name, extra.to_vec(), None);
    }
    let (fz, take) = if signed { ("bitcast<i32>(_w_fz)", "_w_fli") } else { ("_w_fz", "_w_fl") };
    let with = |e: &String| format!("({e} ^ {fz})");
    match name {
        "atomicLoad" => ("atomicAdd", vec![fz.to_string()], Some(take)),
        "atomicStore" => ("atomicExchange", extra.iter().map(with).collect(), Some(take)),
        "atomicCompareExchangeWeak" => (name, extra.iter().enumerate().map(|(i, e)| if i == 0 { with(e) } else { e.clone() }).collect(), None),
        _ => (name, extra.iter().enumerate().map(|(i, e)| if i == 0 { with(e) } else { e.clone() }).collect(), Some(take)),
    }
}

/// `/^\(\*(\w+)\)$/`
fn deref_name(r: &str) -> Option<&str> {
    let inner = r.strip_prefix("(*")?.strip_suffix(')')?;
    if !inner.is_empty() && inner.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Some(inner)
    } else {
        None
    }
}

fn std450_simple(n: u32) -> Option<&'static str> {
    Some(match n {
        X::Round | X::RoundEven => "round",
        X::Trunc => "trunc",
        X::FAbs => "abs",
        X::FSign => "sign",
        X::Floor => "floor",
        X::Ceil => "ceil",
        X::Fract => "fract",
        X::Radians => "radians",
        X::Degrees => "degrees",
        X::Sin => "sin",
        X::Cos => "cos",
        X::Tan => "tan",
        X::Asin => "asin",
        X::Acos => "acos",
        X::Atan => "atan",
        X::Sinh => "sinh",
        X::Cosh => "cosh",
        X::Tanh => "tanh",
        X::Asinh => "asinh",
        X::Acosh => "acosh",
        X::Atanh => "atanh",
        X::Atan2 => "atan2",
        X::Pow => "pow",
        X::Exp => "exp",
        X::Log => "log",
        X::Exp2 => "exp2",
        X::Log2 => "log2",
        X::Sqrt => "sqrt",
        X::InverseSqrt => "inverseSqrt",
        X::Determinant => "determinant",
        X::FMin | X::NMin => "min",
        X::FMax | X::NMax => "max",
        X::FClamp | X::NClamp => "clamp",
        X::FMix => "mix",
        X::Step => "step",
        X::SmoothStep => "smoothstep",
        X::Fma => "fma",
        X::PackSnorm4x8 => "pack4x8snorm",
        X::PackUnorm4x8 => "pack4x8unorm",
        X::PackSnorm2x16 => "pack2x16snorm",
        X::PackUnorm2x16 => "pack2x16unorm",
        X::PackHalf2x16 => "pack2x16float",
        X::UnpackSnorm2x16 => "unpack2x16snorm",
        X::UnpackUnorm2x16 => "unpack2x16unorm",
        X::UnpackHalf2x16 => "unpack2x16float",
        X::UnpackSnorm4x8 => "unpack4x8snorm",
        X::UnpackUnorm4x8 => "unpack4x8unorm",
        X::Length => "length",
        X::Distance => "distance",
        X::Cross => "cross",
        _ => return None,
    })
}

/// The capability of the atomics on `f16vec2` and `f16vec4` (`SPV_NV_shader_atomic_fp16_vector`).
pub(crate) const CAP_ATOMIC_FLOAT16_VECTOR: u32 = 5404;

impl SpirvFrontend {
    pub(crate) fn emit_call(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let rt = w[0];
        let mut args: Vec<String> = Vec::new();
        let ptypes: Vec<u32> = self.functions.get(&w[2]).map(|f| f.params.iter().map(|p| p.1).collect()).unwrap_or_default();
        let pids: Vec<u32> = self.functions.get(&w[2]).map(|f| f.params.iter().map(|p| p.0).collect()).unwrap_or_default();
        // (Pointers that are one variable go to a copy of the function that names it once.)
        let binds = self.alias_binds(w[2], w.sub(3));
        for (i, x) in w.sub(3).iter().enumerate() {
            if binds.as_ref().is_some_and(|b| b.get(i).is_some_and(|b| *b != super::alias_params::ParamBind::Own)) {
                continue;
            }
            // (An image or sampler every call passes the same variable of is not an argument.)
            if pids.get(i).is_some_and(|p| self.folded_param(*p).is_some()) {
                continue;
            }
            if ptypes.get(i).is_some_and(|t| self.is_dyn_ptr_type(*t)) {
                args.push(self.vp_operand(*x)?);
                continue;
            }
            // (An element of an array of images or samplers: the function takes its index.)
            if let Some(root) = pids.get(i).zip(ptypes.get(i)).and_then(|(p, t)| self.folded_array_param(*p, *t)) {
                let (handles, dyn_) = match self.values.get(x) {
                    Some(Val::Ptr(p)) if p.kind == PKind::Handles => (p.handles.clone().unwrap_or_default(), p.dyn_.clone()),
                    Some(Val::Handle(h)) => (h.handles.clone(), h.dyn_.clone()),
                    _ => return fail("unsupported image or sampler argument"),
                };
                args.push(Self::array_param_index(&root, &handles, dyn_.as_deref())?);
                continue;
            }
            match self.values.get(x).cloned() {
                Some(Val::Ptr(p)) => {
                    if p.kind == PKind::Handles {
                        let hs = p.handles.clone().unwrap_or_default();
                        if hs.len() != 1 || p.dyn_.is_some() {
                            return fail("only single samplers can be passed to functions");
                        }
                        args.extend([&hs[0].tex, &hs[0].smp].into_iter().filter(|n| !n.is_empty()).cloned());
                        continue;
                    }
                    if p.kind != PKind::Ref || !matches!(*p.rep, Rep::Nat) {
                        return fail("unsupported pointer argument");
                    }
                    args.push(match deref_name(&p.ref_) {
                        Some(m) => m.to_string(),
                        None => format!("&{}", p.ref_),
                    });
                }
                Some(Val::Handle(h)) => {
                    if h.handles.len() != 1 || h.dyn_.is_some() {
                        return fail("only single samplers can be passed to functions");
                    }
                    args.extend([&h.handles[0].tex, &h.handles[0].smp].into_iter().filter(|n| !n.is_empty()).cloned());
                }
                _ => args.push(self.operand_code(*x)?),
            }
        }
        let callee = match binds {
            Some(binds) => self.alias_variant(w[2], binds),
            None => self.fn_name(w[2]),
        };
        let code = format!("{callee}({})", args.join(", "));
        let may_abort = self.aborting.contains(&w[2]);
        let done = if matches!(self.t(rt)?, SType::Void) {
            self.emit(&format!("{code};"));
            Ok(())
        } else if self.is_dyn_ptr_type(rt) {
            self.vp_define(w[1], rt, &code)
        } else {
            self.def(w[1], rt, &code)
        };
        if may_abort {
            // (A callee that aborted stopped its invocation: the caller stops with it.)
            self.emit("if (_wabrt) {");
            self.cur.depth += 1;
            self.emit_default_return()?;
            self.cur.depth -= 1;
            self.emit("}");
        }
        done
    }

    /// The texel an atomic operation on a 64-bit integer image (or on an image of four half floats) names: the `vec2<u32>` of the
    /// index of its first word in the buffer of the image's texels and whether it exists, as the name of a `let` (the lock of the
    /// operation is taken by the caller), and `at(i, name, operands, dep)` for [`Self::emit_atomic64`]: the call of the atomic function
    /// `name` (a load or an exchange) on word `i` of the texel. In an array of images indexed at run time the element has a buffer of
    /// its own, and the calls are to two functions of the module that pick it (`image_array_words`).
    fn image_texel_words(&mut self, img: &Ptr, args: &[EV], what: &str) -> R<(String, ImageWordAt)> {
        let bufs: Vec<String> = img.handles.iter().flatten().map(|h| h.tex.clone()).collect();
        let Some(first) = bufs.first().cloned() else { return fail(format!("{what} image atomic on a missing image")) };
        let mut pre: Vec<String> = Vec::new();
        let r = emit_builtin_call(&mut self.tr, "imageTexelWordsSPV", args, 0, &mut pre, &[]).map_err(|e| wrap_err("imageTexelWordsSPV", e))?;
        let Some(r) = r else { return fail(format!("unsupported {what} image atomic")) };
        for l in &pre {
            self.emit(l);
        }
        // (The index of the texel's first word, and whether the texel exists.)
        let texel = self.tr.fresh("a64");
        self.emit(&format!("let {texel} = {};", r.code));
        let word = texel.clone();
        let at: ImageWordAt = match &img.dyn_ {
            Some(index) if bufs.len() > 1 => {
                let words = self.image_array_words(&bufs);
                let element = self.tr.fresh("a64");
                self.emit(&format!("let {element} = {index};"));
                Box::new(move |_, i, name, extra, dep| {
                    let args: String = extra.iter().map(|e| format!(", {e}")).collect();
                    let call = match name {
                        "atomicLoad" => "ld",
                        "atomicExchange" => "xc",
                        _ => unreachable!("the 64-bit atomics load and exchange the words of a texel"),
                    };
                    format!("{words}_{call}({element}, {word}.x + {i}u + {dep}{args})")
                })
            }
            _ => Box::new(move |_, i, name, extra, dep| {
                let args: String = extra.iter().map(|e| format!(", {e}")).collect();
                format!("{name}(&{first}[{word}.x + {i}u + {dep}]{args})")
            }),
        };
        Ok((texel, at))
    }

    /// The prefix of the names of the two functions of the module that load (`_ld`) and exchange (`_xc`) a word of the texels of an
    /// element of the array of images whose buffers are `bufs`: `(element, word)` and `(element, word, value)`, the element chosen by
    /// a `switch` (a buffer is a variable of the module, WGSL has no array of them; the last one takes an element past the end).
    fn image_array_words(&mut self, bufs: &[String]) -> String {
        let name = format!("_wiw_{}_{}", bufs[0], bufs.len());
        if self.global_decls.iter().any(|d| d.starts_with(&format!("fn {name}_ld("))) {
            return name;
        }
        let arms = |op: &dyn Fn(&str) -> String| -> String {
            let last = bufs.len() - 1;
            let arms: Vec<String> = bufs
                .iter()
                .enumerate()
                .map(|(k, b)| format!("    {}: {{ return {}; }}", if k == last { "default".to_string() } else { format!("case {k}i") }, op(b)))
                .collect();
            arms.join("\n")
        };
        let load = arms(&|b| format!("atomicLoad(&{b}[i])"));
        let exchange = arms(&|b| format!("atomicExchange(&{b}[i], x)"));
        self.global_decls.push(format!("fn {name}_ld(k: i32, i: u32) -> u32 {{\n  switch (k) {{\n{load}\n  }}\n}}"));
        self.global_decls.push(format!("fn {name}_xc(k: i32, i: u32, x: u32) -> u32 {{\n  switch (k) {{\n{exchange}\n  }}\n}}"));
        name
    }

    /// Image atomics (OpImageTexelPointer + OpAtomic*): the GLSL imageAtomic* builtins (buffer-backed images).
    pub(crate) fn emit_image_atomic(&mut self, ins: &Instruction, p: &Ptr) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let store = op == Op::AtomicStore;
        let Some(texel) = &p.texel else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'img')")) };
        let (img, coord, sample) = (&texel.img, texel.coord, texel.sample);
        let Some(GType::Image(gt)) = img.handle_type.clone() else { return Err(CompileError::internal("Cannot read properties of undefined (reading 's')")) };
        let hs = img.handles.clone().unwrap_or_default();
        if hs.len() != 1 && img.dyn_.is_none() {
            return fail("image atomic on an array of images");
        }
        let mut i_ev = EV::new("", GType::Image(gt));
        i_ev.handles = Some(hs);
        if let Some(d) = &img.dyn_ {
            i_ev.dyn_index = Some(d.clone());
            i_ev.dyn_per = Some(1);
        }
        let ct = self.type_of(coord)?;
        let ccode = if self.scalar_kind_of(ct) == Some(ScalarKind::Int) {
            self.operand_code(coord)?
        } else {
            format!("{}({})", self.wt_kind(ct, ScalarKind::Int)?, self.operand_code(coord)?)
        };
        let cc = self.comp_count(ct)?;
        let mut c_ev = EV::new(ccode, vec(ScalarKind::Int, cc as u32));
        if cc == 1 {
            c_ev.ty = GType::Scalar(ScalarKind::Int);
        }
        let mut args: Vec<EV> = vec![i_ev, c_ev];
        if gt.ms {
            args.push(EV::new(format!("i32({})", self.operand_code(sample)?), GType::Scalar(ScalarKind::Int)));
        }
        // A 64-bit integer image: the two words of the texel, under the lock of the 64-bit atomics.
        if self.wide_image(img.ty) {
            let (texel, at) = self.image_texel_words(img, &args, "64-bit")?;
            let lock = self.lock64(true);
            return self.emit_atomic64(ins, lock, None, Some(&format!("{texel}.y != 0u")), &*at);
        }
        // Two or four half floats (`SPV_NV_shader_atomic_fp16_vector`): the texel of an `rg16f` or `rgba16f` image is one or two words.
        if let Some(lanes) = self.half_vector_lanes(if store { self.value_type(w[3])? } else { w[0] }) {
            if lanes == 4 {
                let (texel, at) = self.image_texel_words(img, &args, "half float vector")?;
                let lock = self.lock64(true);
                return self.emit_atomic64(ins, lock, None, Some(&format!("{texel}.y != 0u")), &*at);
            }
            let Some(buf) = img.handles.as_ref().and_then(|h| h.first()).map(|h| h.tex.clone()) else { return fail("half float vector image atomic on a missing image") };
            if img.dyn_.is_some() {
                return fail("half float vector image atomic on an array of images");
            }
            let mut pre: Vec<String> = Vec::new();
            let r = emit_builtin_call(&mut self.tr, "imageTexelWordsSPV", &args, 0, &mut pre, &[]).map_err(|e| wrap_err("imageTexelWordsSPV", e))?;
            let Some(r) = r else { return fail("unsupported half float vector image atomic") };
            for l in &pre {
                self.emit(l);
            }
            // (The index of the texel's first word, and whether the texel exists.)
            let texel = self.tr.fresh("a16");
            self.emit(&format!("let {texel} = {};", r.code));
            let valid = format!("{texel}.y != 0u");
            let at = move |_: &mut Self, name: &'static str, extra: &[String]| -> String {
                let args: String = extra.iter().map(|e| format!(", {e}")).collect();
                format!("{name}(&{buf}[{texel}.x]{args})")
            };
            return self.emit_half2_atomic(ins, false, Some(&valid), &at);
        }
        let k = gt.s.scalar();
        let vt = GType::Scalar(k);
        let zero = if k == ScalarKind::Float { "0.0f" } else if k == ScalarKind::Int { "0i" } else { "0u" };
        let one = if k == ScalarKind::Float { "1.0f" } else if k == ScalarKind::Int { "1i" } else { "1u" };
        let name: &str;
        match op {
            Op::AtomicLoad if k == ScalarKind::Float => name = "imageAtomicLoadSPV",
            Op::AtomicLoad => {
                name = "imageAtomicAdd";
                args.push(EV::new(zero, vt.clone()));
            }
            Op::AtomicStore | Op::AtomicExchange => {
                name = "imageAtomicExchange";
                let i = if store { 3 } else { 5 };
                args.push(EV::new(self.as_kind(w[i], k)?, vt.clone()));
            }
            Op::AtomicIIncrement => {
                name = "imageAtomicAdd";
                args.push(EV::new(one, vt.clone()));
            }
            Op::AtomicIDecrement => {
                name = "imageAtomicAdd";
                args.push(EV::new(if k == ScalarKind::Int { "-1i" } else { "0xffffffffu" }, vt.clone()));
            }
            Op::AtomicIAdd => {
                name = "imageAtomicAdd";
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicISub => {
                name = "imageAtomicAdd";
                let v = self.as_kind(w[5], k)?;
                args.push(EV::new(format!("({zero} - {v})"), vt.clone()));
            }
            // (The float operations of the images are the builtins of the extensions that name them.)
            Op::AtomicFAddEXT | Op::AtomicFMinEXT | Op::AtomicFMaxEXT => {
                for ext in ["GL_NV_shader_atomic_float", "GL_INTEL_shader_atomic_float_minmax"] {
                    self.tr.glsl_extensions.insert(ext.into(), "enable".into());
                }
                name = match op {
                    Op::AtomicFAddEXT => "imageAtomicAdd",
                    Op::AtomicFMinEXT => "imageAtomicMin",
                    _ => "imageAtomicMax",
                };
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicSMin | Op::AtomicUMin => {
                name = "imageAtomicMin";
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicSMax | Op::AtomicUMax => {
                name = "imageAtomicMax";
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicAnd => {
                name = "imageAtomicAnd";
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicOr => {
                name = "imageAtomicOr";
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicXor => {
                name = "imageAtomicXor";
                args.push(EV::new(self.as_kind(w[5], k)?, vt.clone()));
            }
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => {
                name = "imageAtomicCompSwap";
                args.push(EV::new(self.as_kind(w[7], k)?, vt.clone()));
                args.push(EV::new(self.as_kind(w[6], k)?, vt.clone()));
            }
            _ => return fail("unsupported image atomic"),
        }
        let mut pre: Vec<String> = Vec::new();
        let r = emit_builtin_call(&mut self.tr, name, &args, 0, &mut pre, &[]).map_err(|e| wrap_err(name, e))?;
        let Some(r) = r else { return fail(format!("unsupported image atomic {name}")) };
        for l in &pre {
            self.emit(l);
        }
        if store {
            if !r.code.is_empty() {
                self.emit(&format!("_ = {};", r.code));
            }
            return Ok(());
        }
        let c = self.to_result(&r.code, k, w[0])?;
        self.def(w[1], w[0], &c)
    }

    /// The barrier a compute shader meets at: its storage buffers, workgroup memory and (Vulkan) storage images are ordered
    /// between the invocations of the workgroup.
    pub(crate) fn emit_compute_barrier(&mut self) {
        self.emit("storageBarrier();");
        // The storage images the other invocations wrote are ordered by their own barrier.
        if self.env == SpirvEnv::Vulkan && self.descriptors.iter().any(|d| d.kind == DescriptorKind::StorageImage) {
            self.emit("textureBarrier();");
        }
        self.emit("workgroupBarrier();");
    }

    /// A memory fence (OpMemoryBarrier, or the release side before / the acquire side after an atomic; `ordering` is the
    /// semantics bits that make this one). WGSL has none, so the barrier of the workgroup stands in for it, and a subgroup
    /// operation for a subgroup-scope one. Both need every invocation to arrive: a fence is emitted at the top level of the
    /// entry point before any conditional exit, and ignored anywhere else (an atomic in `if (local_index == 0)` must not wait
    /// for the invocations that skip it).
    pub(crate) fn emit_fence(&mut self, scope: u32, semantics: u32, ordering: u32) -> R<()> {
        use crate::translator::stage_types::ShaderStage;
        let (Ok(scope), Ok(semantics)) = (self.const_int(scope), self.const_int(semantics)) else { return Ok(()) };
        if semantics as u32 & ordering == 0 {
            return Ok(());
        }
        // (A stage without a barrier orders the accesses by data dependence: no invocation waits for another, so this is anywhere.)
        if self.tr.layout.fence {
            self.emit("_w_fz = _w_acc * _w_fsrc();");
        }
        if !self.cur.is_main || self.cur.depth != 1 || self.cur.diverged {
            return Ok(());
        }
        match scope as u32 {
            0 | 1 | 2 | 5 if self.stage == ShaderStage::Compute => self.emit_compute_barrier(),
            3 if self.tr.enables.contains("subgroups") => self.emit("_ = subgroupBallot(true);"),
            _ => {}
        }
        Ok(())
    }

    /// The fence of an atomic's memory semantics: `before` is the release side, otherwise the acquire side.
    pub(crate) fn emit_atomic_fence(&mut self, ins: &Instruction, before: bool) -> R<()> {
        let w = &ins.w;
        let (scope, semantics) = if ins.op == Op::AtomicStore { (w[1], w[2]) } else { (w[3], w[4]) };
        self.emit_fence(scope, semantics, if before { SEMANTICS_RELEASE_SIDE } else { SEMANTICS_ACQUIRE_SIDE })
    }

    pub(crate) fn emit_atomic(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let store = op == Op::AtomicStore;
        // (An untyped pointer points to what the atomic operates on: the type of its result, or of the value it stores.)
        let p = match if store { self.value_type(w[3]).ok() } else { Some(w[0]) } {
            Some(t) => self.ptr_for(if store { w[0] } else { w[2] }, t)?,
            None => self.ptr_of(if store { w[0] } else { w[2] })?,
        };
        if p.kind == PKind::Texel {
            return self.emit_image_atomic(ins, &p);
        }
        if p.kind == PKind::Raw {
            return self.emit_raw_atomic(ins, &p);
        }
        let Rep::Atomic { s } = &*p.rep else { return fail("atomic operation on a non-atomic location") };
        if p.kind != PKind::Ref {
            return fail("atomic operation on a non-atomic location");
        }
        if let Some(b) = &p.block {
            b.borrow_mut().written = true;
        }
        let s = *s;
        if is_atomic64(s) {
            let lock = self.lock64(p.block.is_some());
            let place = p.ref_.clone();
            let at = move |_: &mut Self, i: usize, name: &'static str, extra: &[String], dep: &str| -> String {
                let args: String = extra.iter().map(|e| format!(", {e}")).collect();
                format!("{name}(&{place}[{i}u + {dep}]{args})")
            };
            return self.emit_atomic64(ins, lock, None, None, &at);
        }
        let rf = format!("&{}", p.ref_);
        let fenced = self.tr.layout.fence;
        let signed = s == "i32";
        let call = |name: &'static str, extra: &[String]| -> String {
            let (name, extra, take) = fence_atomic(fenced, name, extra, signed);
            let args: String = extra.iter().map(|e| format!(", {e}")).collect();
            let c = format!("{name}({rf}{args})");
            take.map_or(c.clone(), |t| format!("{t}({c})"))
        };
        // A float is kept as the bits of an `atomic<u32>`; every operation on it is on the bits (a compare-exchange loop for
        // the arithmetic ones).
        if s == "f32" {
            return self.emit_float_atomic(ins, false, &|this: &mut Self, name: &'static str, extra: &[String]| {
                let (name, extra, take) = fence_atomic(this.tr.layout.fence, name, extra, false);
                let args: String = extra.iter().map(|e| format!(", {e}")).collect();
                let c = format!("{name}({rf}{args})");
                take.map_or(c.clone(), |t| format!("{t}({c})"))
            });
        }
        let k = if s == "i32" { ScalarKind::Int } else { ScalarKind::Uint };
        if store {
            let v = self.as_kind(w[3], k)?;
            let c = call("atomicStore", &[v]);
            self.emit(&format!("{c};"));
            return Ok(());
        }
        let rt = w[0];
        let id = w[1];
        let suffix = if s == "i32" { 'i' } else { 'u' };
        let code: String = match op {
            Op::AtomicLoad => call("atomicLoad", &[]),
            Op::AtomicExchange => call("atomicExchange", &[self.as_kind(w[5], k)?]),
            Op::AtomicIIncrement => call("atomicAdd", &[format!("1{suffix}")]),
            Op::AtomicIDecrement => call("atomicSub", &[format!("1{suffix}")]),
            Op::AtomicIAdd => call("atomicAdd", &[self.as_kind(w[5], k)?]),
            Op::AtomicISub => call("atomicSub", &[self.as_kind(w[5], k)?]),
            Op::AtomicSMin | Op::AtomicUMin | Op::AtomicSMax | Op::AtomicUMax => {
                let min = matches!(op, Op::AtomicSMin | Op::AtomicUMin);
                let v = self.as_kind(w[5], k)?;
                if matches!(op, Op::AtomicSMin | Op::AtomicSMax) == signed {
                    call(if min { "atomicMin" } else { "atomicMax" }, &[v])
                } else {
                    // WGSL orders an atomic by the type of its memory; the order of the opcode is the other one here: a
                    // compare-exchange loop over the reinterpreted words.
                    let (old, val, r) = (self.tr.fresh("am"), self.tr.fresh("am"), self.tr.fresh("am"));
                    let other = if signed { "u32" } else { "i32" };
                    let f = if min { "min" } else { "max" };
                    self.emit(&format!("let {val} = {v};"));
                    let load = call("atomicLoad", &[]);
                    self.emit(&format!("var {old} = {load};"));
                    self.emit("loop {");
                    self.helper_exit()?;
                    let cas = call("atomicCompareExchangeWeak", &[old.clone(), format!("bitcast<{s}>({f}(bitcast<{other}>({old}), bitcast<{other}>({val})))")]);
                    self.emit(&format!("  let {r} = {cas};"));
                    self.emit(&format!("  if ({r}.exchanged) {{ break; }}"));
                    self.emit(&format!("  {old} = {r}.old_value;"));
                    self.emit("}");
                    old
                }
            }
            Op::AtomicAnd => call("atomicAnd", &[self.as_kind(w[5], k)?]),
            Op::AtomicOr => call("atomicOr", &[self.as_kind(w[5], k)?]),
            Op::AtomicXor => call("atomicXor", &[self.as_kind(w[5], k)?]),
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => {
                // (ptr, scope, semEqual, semUnequal, value, comparator); strong semantics via a retry loop.
                let tmp = self.tr.fresh("cas");
                let r = self.tr.fresh("cas");
                let cmpv = self.tr.fresh("cas");
                self.emit(&format!("var {tmp}: {s};"));
                let v7 = self.as_kind(w[7], k)?;
                self.emit(&format!("let {cmpv} = {v7};"));
                self.emit("loop {");
                self.helper_exit()?;
                let v6 = self.as_kind(w[6], k)?;
                let cas = call("atomicCompareExchangeWeak", &[cmpv.clone(), v6]);
                self.emit(&format!("  let {r} = {cas};"));
                self.emit(&format!("  if ({r}.exchanged || {r}.old_value != {cmpv}) {{ {tmp} = {r}.old_value; break; }}"));
                self.emit("}");
                tmp
            }
            _ => return fail("unsupported atomic"),
        };
        let c = self.to_result(&code, k, rt)?;
        self.def(id, rt, &c)
    }

    /// The lock of the 64-bit atomics: a word of the device (`device`, a storage buffer of the engine) for the memory the whole
    /// dispatch shares, or a variable of the workgroup for what only the workgroup sees.
    pub(crate) fn lock64(&mut self, device: bool) -> &'static str {
        if device {
            self.enables.insert("_atomic64".to_string());
            return "_wl64";
        }
        if !self.global_decls.iter().any(|d| d.starts_with("var<workgroup> _wl64s")) {
            self.global_decls.push("var<workgroup> _wl64s: atomic<u32>;".to_string());
        }
        "_wl64s"
    }

    /// The index, among the locks of the device, of the lock of a 64-bit atomic operation whose location is the word `key.1` (a WGSL
    /// `u32` expression) of the address space `key.0`, or of the lock every operation takes when the location has no address. The
    /// operations of a module take the lock their word hashes to (`_wl64_slot`, so that operations on different locations do not
    /// wait for each other) when all of them have an address in one space: two spaces may be the same memory, and a location
    /// without an address may be any, so a module with those takes one lock for all.
    fn lock_slot(&mut self, key: Option<(String, String)>) -> String {
        self.lock_keys = match (&self.lock_keys, &key) {
            (None, Some((space, _))) => Some(LockKeys::By(space.clone())),
            (Some(LockKeys::By(was)), Some((space, _))) if was == space => self.lock_keys.clone(),
            _ => Some(LockKeys::One),
        };
        match key {
            Some((_, word)) => format!("_wl64_slot({word})"),
            None => "0u".to_string(),
        }
    }

    /// The first line of a compare-exchange retry loop of a fragment shader: a helper invocation (or one demoted to it) does not
    /// perform the exchange, which would never be seen to succeed, so it leaves the loop at once.
    pub(crate) fn helper_exit(&mut self) -> R<()> {
        if let Some(h) = self.helper_lane()? {
            self.emit(&format!("  if ({h}) {{ break; }}"));
        }
        Ok(())
    }

    /// Whether the invocation is a helper one (or was demoted to it) in a fragment shader, as a WGSL condition; `None` in the other stages.
    pub(crate) fn helper_lane(&mut self) -> R<Option<String>> {
        let Some(h) = self.tr.helper_invocation_code()?.filter(|h| !h.is_empty()) else { return Ok(None) };
        // (The flag of a demotion exists when the module has one.)
        Ok(Some(if self.tr.has_demoted_flag() { format!("{h} || {}", self.tr.demoted_flag()) } else { h }))
    }

    /// OpAtomic* on a 64-bit integer or double. WebGPU has no 64-bit atomics: the two atomic words of the value are read and
    /// written by the one invocation that holds `lock` (an `atomic<u32>` that is zero while it is free), which every atomic
    /// operation on 64-bit values of the memory takes; the lock of the device (`_wl64`) is one of many, chosen by the `key` of the
    /// operation's location (see `lock_slot`). `at(i, name, operands, dep)` writes the call of the atomic function `name`
    /// on word `i` (0 the low one, 1 the high one) of the location, its index moved by `dep`. An operation whose `valid` condition
    /// is false (an access outside the image) does not touch the memory and results in zero.
    ///
    /// The invocation does all of its work in the branch its compare-exchange succeeded in, so the invocations of a subgroup that
    /// run in lockstep do not wait for each other. WGSL's atomics are relaxed: the words are reached through an index that depends
    /// on what the compare-exchange returned (zero when it exchanged, but unknown to the compiler), and the lock is given back with
    /// a value that depends on what the writes returned, which keeps the reads after the acquire and the release after the writes.
    pub(crate) fn emit_atomic64(&mut self, ins: &Instruction, lock: &str, key: Option<(String, String)>, valid: Option<&str>, at: &dyn Fn(&mut Self, usize, &'static str, &[String], &str) -> String) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let store = op == Op::AtomicStore;
        let (rt, id) = if store { (0, 0) } else { (w[0], w[1]) };
        // Four half floats (`SPV_NV_shader_atomic_fp16_vector`) are the two words of the location, the operand a `vec4<f32>`.
        let halves = self.half_vector_lanes(if store { self.value_type(w[3])? } else { rt }) == Some(4);
        // The operand the operation combines the old value with, and the comparator of a compare-exchange.
        let val = self.tr.fresh("a64");
        let cmp = self.tr.fresh("a64");
        let operand = match op {
            Op::AtomicStore => Some(w[3]),
            Op::AtomicLoad | Op::AtomicIIncrement | Op::AtomicIDecrement => None,
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => Some(w[6]),
            _ => Some(w[5]),
        };
        if let Some(o) = operand {
            let code = self.operand_code(o)?;
            self.emit(&format!("let {val} = {code};"));
        }
        if matches!(op, Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak) {
            let code = self.operand_code(w[7])?;
            self.emit(&format!("let {cmp} = {code};"));
        }
        let helper = |this: &mut Self, name: &str| -> R<String> { Ok(fp64_helper(&mut this.tr, name)?.to_string()) };
        let (done, c, k, old, new, o0, o1) = (self.tr.fresh("a64"), self.tr.fresh("a64"), self.tr.fresh("a64"), self.tr.fresh("a64"), self.tr.fresh("a64"), self.tr.fresh("a64"), self.tr.fresh("a64"));
        // The value the location takes, from the old one `old` (`None`: it keeps it).
        let next: Option<String> = if halves {
            match op {
                Op::AtomicLoad => None,
                Op::AtomicStore | Op::AtomicExchange => Some(format!("spvF16x4Enc({val})")),
                Op::AtomicFAddEXT => Some(format!("spvF16x4Enc(spvF16x4Dec({old}) + {val})")),
                Op::AtomicFMinEXT => Some(format!("spvF16x4Enc(min(spvF16x4Dec({old}), {val}))")),
                Op::AtomicFMaxEXT => Some(format!("spvF16x4Enc(max(spvF16x4Dec({old}), {val}))")),
                _ => return fail("unsupported atomic on four half floats"),
            }
        } else {
        match op {
            Op::AtomicLoad => None,
            Op::AtomicStore | Op::AtomicExchange => Some(val.clone()),
            Op::AtomicIIncrement => Some(format!("{}({old}, vec2<u32>(1u, 0u))", helper(self, "_u64_add")?)),
            Op::AtomicIDecrement => Some(format!("{}({old}, vec2<u32>(1u, 0u))", helper(self, "_u64_sub")?)),
            Op::AtomicIAdd => Some(format!("{}({old}, {val})", helper(self, "_u64_add")?)),
            Op::AtomicISub => Some(format!("{}({old}, {val})", helper(self, "_u64_sub")?)),
            Op::AtomicAnd => Some(format!("({old} & {val})")),
            Op::AtomicOr => Some(format!("({old} | {val})")),
            Op::AtomicXor => Some(format!("({old} ^ {val})")),
            Op::AtomicUMin => Some(format!("select({old}, {val}, {}({val}, {old}))", helper(self, "_u64_lt")?)),
            Op::AtomicUMax => Some(format!("select({old}, {val}, {}({old}, {val}))", helper(self, "_u64_lt")?)),
            Op::AtomicSMin => Some(format!("select({old}, {val}, {}({val}, {old}))", helper(self, "_l_lt")?)),
            Op::AtomicSMax => Some(format!("select({old}, {val}, {}({old}, {val}))", helper(self, "_l_lt")?)),
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => Some(format!("select({old}, {val}, all({old} == {cmp}))")),
            Op::AtomicFAddEXT => Some(format!("{}({old}, {val})", helper(self, "_d_add")?)),
            Op::AtomicFMinEXT => Some(format!("{}({old}, {val})", helper(self, "_d_min")?)),
            Op::AtomicFMaxEXT => Some(format!("{}({old}, {val})", helper(self, "_d_max")?)),
            _ => return fail("unsupported atomic"),
        }
        };
        let result = self.tr.fresh("a64");
        if !store {
            self.emit(&format!("var {result}: vec2<u32>;"));
        }
        // (A helper invocation of a fragment shader does not perform the compare-exchange, and may never see the lock free: it gives up.)
        let tries = self.tr.fresh("a64");
        let helper = self.helper_lane()?;
        let skip = match (valid, helper) {
            (Some(v), Some(h)) => format!("!({v}) || {h}"),
            (Some(v), None) => format!("!({v})"),
            (None, Some(h)) => h,
            (None, None) => "false".to_string(),
        };
        // (The lock of the device is one of several, the one the address of the location hashes to.)
        let lock = if lock == "_wl64" {
            let index = self.lock_slot(key);
            if index == "0u" {
                format!("{lock}[0u]")
            } else {
                let slot = self.tr.fresh("a64");
                self.emit(&format!("let {slot} = {index};"));
                format!("{lock}[{slot}]")
            }
        } else {
            lock.to_string()
        };
        self.emit(&format!("var {done} = {skip};"));
        self.emit(&format!("var {tries} = 0u;"));
        self.emit("loop {");
        self.emit(&format!("  if ({done} || {tries} >= {ATOMIC64_TRIES}u) {{ break; }}"));
        self.emit(&format!("  {tries} = {tries} + 1u;"));
        self.emit(&format!("  let {c} = atomicCompareExchangeWeak(&{lock}, 0u, 1u);"));
        self.emit(&format!("  if ({c}.exchanged) {{"));
        self.emit(&format!("    let {k} = {c}.old_value;"));
        // (A store does not read the old value.)
        if !store {
            let (l0, l1) = (at(self, 0, "atomicLoad", &[], &k), at(self, 1, "atomicLoad", &[], &k));
            self.emit(&format!("    let {old} = vec2<u32>({l0}, {l1});"));
        }
        let seen = match &next {
            None => format!("({old}.x | {old}.y)"),
            Some(n) => {
                self.emit(&format!("    let {new} = {n};"));
                let (x0, x1) = (at(self, 0, "atomicExchange", &[format!("{new}.x")], &k), at(self, 1, "atomicExchange", &[format!("{new}.y")], &k));
                self.emit(&format!("    let {o0} = {x0};"));
                self.emit(&format!("    let {o1} = {x1};"));
                format!("({o0} | {o1})")
            }
        };
        self.emit(&format!("    atomicStore(&{lock}, {seen} & {k});"));
        if !store {
            self.emit(&format!("    {result} = {old};"));
        }
        self.emit(&format!("    {done} = true;"));
        self.emit("  }");
        self.emit("}");
        if store {
            return Ok(());
        }
        if halves {
            return self.def(id, rt, &format!("spvF16x4Dec({result})"));
        }
        self.def(id, rt, &result)
    }

    /// OpAtomic* on a float kept as the bits of an atomic 32-bit word (`at` writes the call of an atomic function on that word,
    /// `wrapped` is whether its compare-exchange returns a `vec2` of the old value and whether it exchanged). The loads, stores and
    /// exchanges move the bits; the arithmetic ones (`SPV_EXT_shader_atomic_float_add` and `_min_max`) are a compare-exchange loop.
    pub(crate) fn emit_float_atomic(&mut self, ins: &Instruction, wrapped: bool, at: &dyn Fn(&mut Self, &'static str, &[String]) -> String) -> R<()> {
        let w = &ins.w;
        let bits = |this: &mut Self, i: usize| -> R<String> { Ok(format!("bitcast<u32>({})", this.as_kind(w[i], ScalarKind::Float)?)) };
        if ins.op == Op::AtomicStore {
            let v = bits(self, 3)?;
            let c = at(self, "atomicStore", &[v]);
            self.emit(&format!("{c};"));
            return Ok(());
        }
        let (rt, id) = (w[0], w[1]);
        let old = match ins.op {
            Op::AtomicLoad => at(self, "atomicLoad", &[]),
            Op::AtomicExchange => {
                let v = bits(self, 5)?;
                at(self, "atomicExchange", &[v])
            }
            Op::AtomicFAddEXT | Op::AtomicFMinEXT | Op::AtomicFMaxEXT => {
                let (old, val, r) = (self.tr.fresh("af"), self.tr.fresh("af"), self.tr.fresh("af"));
                let v = self.as_kind(w[5], ScalarKind::Float)?;
                self.emit(&format!("let {val} = {v};"));
                let load = at(self, "atomicLoad", &[]);
                self.emit(&format!("var {old} = {load};"));
                self.emit("loop {");
                self.helper_exit()?;
                let next = match ins.op {
                    Op::AtomicFAddEXT => format!("bitcast<f32>({old}) + {val}"),
                    Op::AtomicFMinEXT => format!("min(bitcast<f32>({old}), {val})"),
                    _ => format!("max(bitcast<f32>({old}), {val})"),
                };
                let cas = at(self, "atomicCompareExchangeWeak", &[old.clone(), format!("bitcast<u32>({next})")]);
                self.emit(&format!("  let {r} = {cas};"));
                let (ex, prev) = if wrapped { (format!("{r}.y == 1u"), format!("{r}.x")) } else { (format!("{r}.exchanged"), format!("{r}.old_value")) };
                self.emit(&format!("  if ({ex}) {{ break; }}"));
                self.emit(&format!("  {old} = {prev};"));
                self.emit("}");
                old
            }
            _ => return fail("unsupported atomic on a float"),
        };
        let c = self.to_result(&format!("bitcast<f32>({old})"), ScalarKind::Float, rt)?;
        self.def(id, rt, &c)
    }

    /// OpAtomic* on a half float, which is the 16 bits at `shift` (a `u32` expression: 0 or 16) of an atomic 32-bit word (`at`
    /// writes the call of an atomic function on that word, `wrapped` is as for [`Self::emit_float_atomic`]). WebGPU has no
    /// 16-bit atomics: every operation, even the store, is a compare-exchange loop that replaces the 16 bits and keeps the
    /// other half of the word (another half float of the block) as it found it. The sum is rounded to half precision.
    pub(crate) fn emit_half_atomic(&mut self, ins: &Instruction, shift: &str, wrapped: bool, at: &dyn Fn(&mut Self, &'static str, &[String]) -> String) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let store = op == Op::AtomicStore;
        let (rt, id) = if store { (0, 0) } else { (w[0], w[1]) };
        let sh = self.tr.fresh("ah");
        self.emit(&format!("let {sh} = {shift};"));
        if op == Op::AtomicLoad {
            let load = at(self, "atomicLoad", &[]);
            return self.def(id, rt, &format!("spvF16Dec(({load} >> {sh}) & 0xffffu)"));
        }
        let operand = if store { w[3] } else { w[5] };
        let (val, old, r, res, cur) = (self.tr.fresh("ah"), self.tr.fresh("ah"), self.tr.fresh("ah"), self.tr.fresh("ah"), self.tr.fresh("ah"));
        let code = self.operand_code(operand)?;
        self.emit(&format!("let {val} = {code};"));
        let load = at(self, "atomicLoad", &[]);
        self.emit(&format!("var {old} = {load};"));
        if !store {
            self.emit(&format!("var {res} = 0.0f;"));
        }
        self.emit("loop {");
        self.helper_exit()?;
        self.emit(&format!("  let {cur} = spvF16Dec(({old} >> {sh}) & 0xffffu);"));
        let next = match op {
            Op::AtomicStore | Op::AtomicExchange => val.clone(),
            Op::AtomicFAddEXT => {
                let ty = self.type_of(operand)?;
                self.normalize_narrow(ty, &format!("({cur} + {val})"))
            }
            Op::AtomicFMinEXT => format!("min({cur}, {val})"),
            Op::AtomicFMaxEXT => format!("max({cur}, {val})"),
            _ => return fail("unsupported atomic on a half float"),
        };
        let word = format!("(({old} & ~(0xffffu << {sh})) | (spvF16Enc({next}) << {sh}))");
        let cas = at(self, "atomicCompareExchangeWeak", &[old.clone(), word]);
        self.emit(&format!("  let {r} = {cas};"));
        let (ex, prev) = if wrapped { (format!("{r}.y == 1u"), format!("{r}.x")) } else { (format!("{r}.exchanged"), format!("{r}.old_value")) };
        self.emit(&format!("  if ({ex}) {{ {}break; }}", if store { String::new() } else { format!("{res} = {cur}; ") }));
        self.emit(&format!("  {old} = {prev};"));
        self.emit("}");
        if store {
            return Ok(());
        }
        self.def(id, rt, &res)
    }

    /// The number of halves (2 or 4) when `ty` is a vector of half floats, the operand of the atomics of
    /// `SPV_NV_shader_atomic_fp16_vector`.
    pub(crate) fn half_vector_lanes(&self, ty: u32) -> Option<i64> {
        match self.types.get(&ty)? {
            SType::Vector { comp, n } if matches!(self.types.get(comp), Some(SType::Float { width: 16 })) && matches!(*n, 2 | 4) => Some(*n),
            _ => None,
        }
    }

    /// OpAtomic* on two half floats, which are the 32 bits of an atomic word (`at` writes the call of an atomic function on that
    /// word, `wrapped` is as for [`Self::emit_float_atomic`]). The loads, stores and exchanges move the bits; the arithmetic
    /// ones are a compare-exchange loop that does the operation on each half, and rounds the sum to half precision. An
    /// operation whose `valid` condition is false (an access outside the image) does not touch the memory and results in zero.
    pub(crate) fn emit_half2_atomic(&mut self, ins: &Instruction, wrapped: bool, valid: Option<&str>, at: &dyn Fn(&mut Self, &'static str, &[String]) -> String) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let store = op == Op::AtomicStore;
        let (rt, id) = if store { (0, 0) } else { (w[0], w[1]) };
        let operand = if store { w[3] } else { w[5] };
        let (val, old, r, res, cur) = (self.tr.fresh("ah"), self.tr.fresh("ah"), self.tr.fresh("ah"), self.tr.fresh("ah"), self.tr.fresh("ah"));
        if op != Op::AtomicLoad {
            let code = self.operand_code(operand)?;
            self.emit(&format!("let {val} = {code};"));
        }
        if !store {
            self.emit(&format!("var {res}: vec2<f32>;"));
        }
        if let Some(v) = valid {
            self.emit(&format!("if ({v}) {{"));
        }
        match op {
            Op::AtomicLoad => {
                let load = at(self, "atomicLoad", &[]);
                self.emit(&format!("{res} = spvF16x2Dec({load});"));
            }
            Op::AtomicStore => {
                let c = at(self, "atomicStore", &[format!("spvF16x2Enc({val})")]);
                self.emit(&format!("{c};"));
            }
            Op::AtomicExchange => {
                let c = at(self, "atomicExchange", &[format!("spvF16x2Enc({val})")]);
                self.emit(&format!("{res} = spvF16x2Dec({c});"));
            }
            Op::AtomicFAddEXT | Op::AtomicFMinEXT | Op::AtomicFMaxEXT => {
                let load = at(self, "atomicLoad", &[]);
                self.emit(&format!("var {old} = {load};"));
                self.emit("loop {");
                self.helper_exit()?;
                self.emit(&format!("  let {cur} = spvF16x2Dec({old});"));
                let next = match op {
                    Op::AtomicFAddEXT => format!("{cur} + {val}"),
                    Op::AtomicFMinEXT => format!("min({cur}, {val})"),
                    _ => format!("max({cur}, {val})"),
                };
                let cas = at(self, "atomicCompareExchangeWeak", &[old.clone(), format!("spvF16x2Enc({next})")]);
                self.emit(&format!("  let {r} = {cas};"));
                let (ex, prev) = if wrapped { (format!("{r}.y == 1u"), format!("{r}.x")) } else { (format!("{r}.exchanged"), format!("{r}.old_value")) };
                self.emit(&format!("  if ({ex}) {{ {res} = {cur}; break; }}"));
                self.emit(&format!("  {old} = {prev};"));
                self.emit("}");
            }
            _ => return fail("unsupported atomic on two half floats"),
        }
        if valid.is_some() {
            self.emit("}");
        }
        if store {
            return Ok(());
        }
        self.def(id, rt, &res)
    }

    // -- GLSL.std.450 ------------------------------------------------------------------

    /// SPV_AMD_shader_trinary_minmax: FMin3AMD .. SMid3AMD (1-9).
    pub(crate) fn emit_trinary(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let rt = w[0];
        let id = w[1];
        let n = w[3];
        let k = if n == 1 || n == 4 || n == 7 {
            ScalarKind::Float
        } else if n == 2 || n == 5 || n == 8 {
            ScalarKind::Uint
        } else {
            ScalarKind::Int
        };
        let mut xs = Vec::new();
        for x in w.sub(4) {
            xs.push(if k == ScalarKind::Float { self.operand_code(*x)? } else { self.as_kind(*x, k)? });
        }
        let mut h = Vec::new();
        for x in &xs {
            let t = self.tr.fresh("t3");
            self.emit(&format!("let {t} = {x};"));
            h.push(t);
        }
        let g = |i: usize| h.get(i).cloned().unwrap_or_else(|| "undefined".into());
        let code = if n <= 3 {
            format!("min(min({}, {}), {})", g(0), g(1), g(2))
        } else if n <= 6 {
            format!("max(max({}, {}), {})", g(0), g(1), g(2))
        } else {
            format!("max(min({}, {}), min(max({}, {}), {}))", g(0), g(1), g(0), g(1), g(2))
        };
        let c = if k == ScalarKind::Float { code } else { self.to_result(&code, k, rt)? };
        self.def(id, rt, &c)
    }

    /// The arguments of the GLSL.std.450 instruction `n` that WGSL would evaluate, or refuse, while it creates the module, were
    /// they constants: all of a call on constants alone (`cosh` or `sinh` of a large one is infinite, and WGSL refuses an
    /// infinity), and the ones that decide whether a call is valid where SPIR-V leaves the result undefined: an exponent of
    /// `ldexp` past 128, the edges of a `smoothstep` or the limits of a `clamp` that are not in order.
    fn const_eval_args(&self, n: u32, args: &[u32]) -> Vec<u32> {
        let is_const = |i: usize| args.get(i).is_some_and(|a| self.consts.contains_key(a));
        if !args.is_empty() && (0..args.len()).all(is_const) {
            return args.to_vec();
        }
        match n {
            X::Ldexp if is_const(1) && self.const_numbers(args[1]).is_some_and(|e| e.iter().any(|e| *e > 128.0)) => vec![args[1]],
            X::SmoothStep if is_const(0) && is_const(1) => vec![args[0]],
            X::FClamp | X::UClamp | X::SClamp | X::NClamp if is_const(1) && is_const(2) => vec![args[1]],
            _ => Vec::new(),
        }
    }

    /// An extended instruction whose fast-math flags let infinities and NaNs through takes its float arguments through the
    /// opaque call (see `opaque_fn`): the compiler may not look into them, as it would into constants it assumes finite. The
    /// arguments `const_eval_args` names take their values through that call (an integer through `opaque_word`) too.
    pub(crate) fn emit_ext(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let glsl = self.ext_imports.get(&w[2]).is_some_and(|s| s == "GLSL.std.450");
        let strict = glsl
            && self.fast_math(w[1], w[0]).is_some_and(|f| f & (super::instructions::FM_NOT_NAN | super::instructions::FM_NOT_INF) != super::instructions::FM_NOT_NAN | super::instructions::FM_NOT_INF);
        let hidden = if strict {
            w.sub(4).to_vec()
        } else if glsl {
            self.const_eval_args(w[3], w.sub(4))
        } else {
            Vec::new()
        };
        if hidden.is_empty() {
            return self.emit_ext_inner(ins);
        }
        let mut saved: Vec<(u32, Option<Val>)> = Vec::new();
        for id in hidden {
            if saved.iter().any(|(s, _)| *s == id) {
                continue;
            }
            let Some(ty) = self.result_types.get(&id).copied().or_else(|| self.consts.get(&id).map(|c| c.ty)) else { continue };
            // (The pointer of `Modf` and `Frexp` is no value to hide.)
            if matches!(self.values.get(&id), Some(Val::Ptr(_))) {
                continue;
            }
            let code = self.operand_code(id)?;
            // (An integer takes the call when it is a constant: a value of the run is not evaluated when the module is created.)
            let call = match (self.opaque_fn(ty), self.word_shape(ty).filter(|_| self.consts.contains_key(&id))) {
                (Some(f), _) => format!("{f}({code})"),
                (None, Some((k, n))) => self.opaque_word(&code, k, n),
                _ => continue,
            };
            let name = self.tr.fresh("o");
            self.emit(&format!("let {name} = {call};"));
            saved.push((id, self.values.insert(id, Val::Expr(name))));
        }
        let r = self.emit_ext_inner(ins);
        for (id, v) in saved.into_iter().rev() {
            match v {
                Some(v) => self.values.insert(id, v),
                None => self.values.remove(&id),
            };
        }
        r
    }

    fn emit_ext_inner(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let rt = w[0];
        let id = w[1];
        let set = self.ext_imports.get(&w[2]).cloned().unwrap_or_default();
        if set.starts_with("NonSemantic.") {
            return Ok(());
        }
        if set == "SPV_AMD_shader_trinary_minmax" {
            return self.emit_trinary(ins);
        }
        if set == "SPV_AMD_gcn_shader" || set == "SPV_AMD_shader_ballot" {
            return self.emit_amd_ext(ins, &set);
        }
        if set == "SPV_AMD_shader_explicit_vertex_parameter" {
            return self.emit_explicit_vertex(ins);
        }
        if set != "GLSL.std.450" {
            return fail(format!("unsupported extended instruction set '{set}'"));
        }
        let n = w[3];
        let args: Vec<u32> = w.sub(4).to_vec();
        let arg = |i: usize| args.get(i).copied().unwrap_or(0);
        if n == X::Fma && matches!(self.narrow_of(rt), Some((k, _, 0)) if k.float_bits().is_some()) {
            let (a, b, c) = (self.operand_code(arg(0))?, self.operand_code(arg(1))?, self.operand_code(arg(2))?);
            let code = self.narrow_fma(rt, &a, &b, &c)?;
            return self.def(id, rt, &code);
        }
        // The degrees and radians of a half float are a product with the constant in half precision (the constant of 32 bits
        // gives a different last bit).
        if matches!(n, X::Degrees | X::Radians) && matches!(self.narrow_of(rt), Some((super::narrow::Narrow::F16, _, 0))) {
            let k = if n == X::Degrees { "57.28125" } else { "0.0174560546875" };
            let a = self.operand_code(arg(0))?;
            return self.def(id, rt, &format!("({a} * {k})"));
        }
        // With flushing of 32-bit or of 16-bit denormals (the halves are 16-bit values), the denormal halves of the packed
        // value are zeros of their sign too.
        if n == X::UnpackHalf2x16 && (self.ftz32 || self.ftz16) {
            if self.struct_done.insert("spvUnpackHalfFtz".into()) {
                self.struct_defs.push(
                    "fn spvUnpackHalfFtz(p: u32) -> vec2<f32> {\n  let lo = p & 0xffffu;\n  let hi = p >> 16u;\n  let flo = select(lo, lo & 0x8000u, (lo & 0x7c00u) == 0u);\n  let fhi = select(hi, hi & 0x8000u, (hi & 0x7c00u) == 0u);\n  return unpack2x16float(flo | (fhi << 16u));\n}".to_string(),
                );
            }
            let a = self.as_kind(arg(0), ScalarKind::Uint)?;
            return self.def(id, rt, &format!("spvUnpackHalfFtz({a})"));
        }
        if let Some(s) = std450_simple(n) {
            if (X::PackSnorm4x8..=X::PackHalf2x16).contains(&n) {
                let a = self.operand_code(arg(0))?;
                let c = self.to_result(&format!("{s}({a})"), ScalarKind::Uint, rt)?;
                return self.def(id, rt, &c);
            }
            if (X::UnpackSnorm2x16..=X::UnpackUnorm4x8).contains(&n) {
                let a = self.as_kind(arg(0), ScalarKind::Uint)?;
                return self.def(id, rt, &format!("{s}({a})"));
            }
            let mut xs = Vec::new();
            for i in 0..args.len() {
                xs.push(self.operand_code(arg(i))?);
            }
            return self.def(id, rt, &format!("{s}({})", xs.join(", ")));
        }
        macro_rules! icall {
            ($f:expr, $k:expr) => {{
                let mut xs = Vec::new();
                for x in &args {
                    xs.push(self.as_kind(*x, $k)?);
                }
                let c = self.to_result(&format!("{}({})", $f, xs.join(", ")), $k, rt)?;
                return self.def(id, rt, &c);
            }};
        }
        match n {
            X::SAbs => icall!("abs", ScalarKind::Int),
            X::SSign => icall!("sign", ScalarKind::Int),
            X::UMin => icall!("min", ScalarKind::Uint),
            X::SMin => icall!("min", ScalarKind::Int),
            X::UMax => icall!("max", ScalarKind::Uint),
            X::SMax => icall!("max", ScalarKind::Int),
            X::UClamp => icall!("clamp", ScalarKind::Uint),
            X::SClamp => icall!("clamp", ScalarKind::Int),
            X::Normalize => {
                let a = self.operand_code(arg(0))?;
                if self.comp_count(rt)? == 1 {
                    return self.def(id, rt, &format!("sign({a})"));
                }
                return self.def(id, rt, &format!("normalize({a})"));
            }
            X::FaceForward => {
                let (a0, a1, a2) = (self.operand_code(arg(0))?, self.operand_code(arg(1))?, self.operand_code(arg(2))?);
                if self.comp_count(rt)? == 1 {
                    return self.def(id, rt, &format!("select(-({a0}), {a0}, ({a2} * {a1}) < 0.0f)"));
                }
                return self.def(id, rt, &format!("faceForward({a0}, {a1}, {a2})"));
            }
            X::Reflect => {
                let (a0, a1) = (self.operand_code(arg(0))?, self.operand_code(arg(1))?);
                if self.comp_count(rt)? == 1 {
                    // (`2 * N * N` first overflows for an N of 2^63, where `2 * (N * I) * N` is still finite.)
                    return self.def(id, rt, &format!("({a0} - 2.0f * ({a1} * {a0}) * {a1})"));
                }
                return self.def(id, rt, &format!("reflect({a0}, {a1})"));
            }
            X::Refract => {
                // Scalar refract: the 2-component vector formula with a zero second component.
                let (a0, a1, a2) = (self.operand_code(arg(0))?, self.operand_code(arg(1))?, self.operand_code(arg(2))?);
                if self.comp_count(rt)? == 1 {
                    return self.def(id, rt, &format!("refract(vec2<f32>({a0}, 0.0f), vec2<f32>({a1}, 0.0f), {a2}).x"));
                }
                return self.def(id, rt, &format!("refract({a0}, {a1}, {a2})"));
            }
            X::MatrixInverse => {
                let mut pre: Vec<String> = Vec::new();
                let code = self.operand_code(arg(0))?;
                let t = self.type_of(arg(0))?;
                let ty = self.gtype(t)?;
                let ev = emit_builtin_call(&mut self.tr, "inverse", &[EV::new(code, ty)], 0, &mut pre, &[])?;
                let Some(ev) = ev else { return fail("unsupported inverse()") };
                for l in &pre {
                    self.emit(l);
                }
                return self.def(id, rt, &ev.code);
            }
            X::Modf | X::Frexp => {
                let tmp = self.tr.fresh("mf");
                let a = self.operand_code(arg(0))?;
                self.emit(&format!("let {tmp} = {}({a});", if n == X::Modf { "modf" } else { "frexp" }));
                let p = self.ptr_of(arg(1))?;
                let v = if n == X::Modf {
                    format!("{tmp}.whole")
                } else {
                    let pt = self.ptr_of(arg(1))?.ty;
                    self.to_result(&format!("{tmp}.exp"), ScalarKind::Int, pt)?
                };
                for l in self.store(&p, &v)? {
                    self.emit(&l);
                }
                return self.def(id, rt, &format!("{tmp}.fract"));
            }
            X::ModfStruct | X::FrexpStruct => {
                let tmp = self.tr.fresh("mf");
                let a = self.operand_code(arg(0))?;
                self.emit(&format!("let {tmp} = {}({a});", if n == X::ModfStruct { "modf" } else { "frexp" }));
                let SType::Struct { members: st } = self.t(rt)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'members')")) };
                let second = if n == X::ModfStruct {
                    format!("{tmp}.whole")
                } else {
                    self.to_result(&format!("{tmp}.exp"), ScalarKind::Int, st.get(1).copied().unwrap_or(UNDEF))?
                };
                let head = self.wt(rt)?;
                return self.def(id, rt, &format!("{head}({tmp}.fract, {second})"));
            }
            X::Ldexp => {
                let a0 = self.operand_code(arg(0))?;
                let a1 = self.ldexp_exponent(arg(1))?;
                return self.def(id, rt, &format!("ldexp({a0}, {a1})"));
            }
            X::FindILsb => {
                let t = self.type_of(arg(0))?;
                let k = self.rk(t);
                let a = self.operand_code(arg(0))?;
                let c = self.to_result_opt(&format!("firstTrailingBit({a})"), k, rt)?;
                return self.def(id, rt, &c);
            }
            X::FindSMsb => {
                let a = self.as_kind(arg(0), ScalarKind::Int)?;
                let c = self.to_result(&format!("firstLeadingBit({a})"), ScalarKind::Int, rt)?;
                return self.def(id, rt, &c);
            }
            X::FindUMsb => {
                let a = self.as_kind(arg(0), ScalarKind::Uint)?;
                let c = self.to_result(&format!("firstLeadingBit({a})"), ScalarKind::Uint, rt)?;
                return self.def(id, rt, &c);
            }
            X::InterpolateAtCentroid | X::InterpolateAtSample | X::InterpolateAtOffset => {
                // The GLSL builtins (exact for affine varyings: derivatives from the pixel center to the centroid /
                // sample / offset, matching centroid and sample inputs).
                let p = self.ptr_of(arg(0))?;
                let ty = self.gtype(p.ty)?;
                let fname = if n == X::InterpolateAtCentroid {
                    "interpolateAtCentroid"
                } else if n == X::InterpolateAtSample {
                    "interpolateAtSample"
                } else {
                    "interpolateAtOffset"
                };
                let at = if n != X::InterpolateAtCentroid {
                    let c = self.operand_code(arg(1))?;
                    let t = self.type_of(arg(1))?;
                    Some(EV::new(c, self.gtype(t)?))
                } else {
                    None
                };
                // An input of an array picked by an index known only at run time: the pixels of a quad pick different elements, and
                // the derivatives of those are the differences of different inputs. Every element is extrapolated on its own then,
                // and the invocation keeps the one it indexes.
                let hole = p.dyn_steps.first().map(|(idx, _)| format!("[{idx}]")).unwrap_or_default();
                let picks: Vec<Ptr> = match p.dyn_steps.as_slice() {
                    [(_, len)] if p.kind == PKind::Ref && matches!(&*p.rep, Rep::Nat) && (2..=64).contains(len) && p.ref_.matches(&hole).count() == 1 => (0..*len)
                        .map(|k| {
                            let mut q = p.clone();
                            q.ref_ = p.ref_.replace(&hole, &format!("[{k}]"));
                            q.dyn_steps.clear();
                            q
                        })
                        .collect(),
                    _ => vec![p.clone()],
                };
                let mut results: Vec<String> = Vec::new();
                for q in &picks {
                    let code = self.load(q)?;
                    let mut all = vec![EV::new(code, ty.clone())];
                    all.extend(at.clone());
                    let mut pre: Vec<String> = Vec::new();
                    let r = emit_builtin_call(&mut self.tr, fname, &all, 0, &mut pre, &[])?;
                    let Some(r) = r else { return fail(format!("unsupported {fname}")) };
                    for l in &pre {
                        self.emit(l);
                    }
                    results.push(r.code);
                }
                if picks.len() > 1 {
                    let last = results.pop().unwrap_or_default();
                    let (idx, len) = &p.dyn_steps[0];
                    let sel = self.tr.fresh("isel");
                    self.emit(&format!("let {sel} = min(u32({idx}), {}u);", len - 1));
                    let code = results.iter().enumerate().rev().fold(last, |acc, (k, r)| format!("select({acc}, {r}, {sel} == {k}u)"));
                    return self.def(id, rt, &code);
                }
                let code = results.pop().unwrap_or_default();
                return self.def(id, rt, &code);
            }
            X::IMix => {
                let (a0, a1, a2) = (self.operand_code(arg(0))?, self.operand_code(arg(1))?, self.operand_code(arg(2))?);
                return self.def(id, rt, &format!("select({a0}, {a1}, {a2})"));
            }
            _ => {}
        }
        fail(format!("unsupported GLSL.std.450 instruction {n}"))
    }
}
