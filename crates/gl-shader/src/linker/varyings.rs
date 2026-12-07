//! Varyings: location counting, packing, spilling and fitting of inter-stage variables. Ports
//! `src/glsl/linker/varyings.ts`.
//!
//! `maxVaryingLocations` (module-level `let`) is a thread-local `Cell` with `set_max_varying_locations`.
//! The `fitCache` WeakMap (memoisation of `fitVaryings` by assignment identity) is omitted: it only saves work.
use std::cell::Cell;
use std::collections::BTreeSet;
use std::rc::Rc;

use indexmap::IndexMap;

use crate::linker::io::{io_leaves, io_slots, IoSlot};
use crate::linker::types::{PackPlace, PackSampling, PackScalar, PackedLoc, PackedVaryings, VaryingAssignment};
use crate::translator::stage_types::{InterfaceVar, InterfaceVarRef, InterpolationKind};
use crate::translator::{location_count, TranslatedStage};
use crate::types::{scalar_kind, wgsl_scalar, GType, ScalarKind};

/// WebGPU's guaranteed maxInterStageShaderVariables.
pub const MAX_VARYING_LOCATIONS: i64 = 16;

thread_local! {
    /// Inter-stage locations of the device (contexts raise it to the device limit, keeping room for internal varyings).
    static MAX_VARYING: Cell<i64> = const { Cell::new(MAX_VARYING_LOCATIONS) };
}

/// The TS module variable `maxVaryingLocations`.
pub fn max_varying_locations() -> i64 {
    MAX_VARYING.with(|c| c.get())
}

pub fn set_max_varying_locations(n: i64) {
    MAX_VARYING.with(|c| c.set(MAX_VARYING_LOCATIONS.max(n)));
}

/// The number of inter-stage locations varyings use (packed or not; spilled locations excluded).
pub fn varying_location_count(v: &VaryingAssignment, fs: &TranslatedStage) -> i64 {
    if let Some(p) = &v.packed {
        return p.real;
    }
    let mut next = 0;
    for inp in &fs.inputs {
        let inp = inp.borrow();
        if let Some(l) = v.locations.get(&inp.name) {
            next = next.max(l + location_count(&inp.ty));
        }
    }
    next
}

/// Result of [`spilled_varyings`] (`{ perspective, linear }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpilledKinds {
    pub perspective: bool,
    pub linear: bool,
}

/// Whether some packed locations are spilled (the draw needs vertex records and the spill varyings).
pub fn spilled_varyings(v: &VaryingAssignment) -> Option<SpilledKinds> {
    let p = v.packed.as_ref()?;
    if p.real as usize == p.locs.len() {
        return None;
    }
    let sp = &p.locs[p.real as usize..];
    Some(SpilledKinds {
        perspective: sp.iter().any(|l| l.s == PackScalar::Float && l.interp.is_empty()),
        linear: sp.iter().any(|l| l.s == PackScalar::Float && !l.interp.is_empty()),
    })
}

/// Packing class of an input: flat values of every type share u32 locations; floats by interpolation and sampling.
pub fn pack_class(inp: &InterfaceVar, flat_colors: bool) -> PackedLoc {
    let flat = inp.interpolation == InterpolationKind::Flat
        || (flat_colors && inp.legacy_color && !inp.interpolation_explicit)
        || io_leaves(&inp.ty, &inp.accessor).iter().any(|l| scalar_kind(&l.ty) != Some(ScalarKind::Float));
    if flat {
        return PackedLoc { s: PackScalar::Uint, interp: " @interpolate(flat)".into(), sampling: PackSampling::Center, spilled: false };
    }
    let sampling = match inp.sampling.as_deref() {
        Some("centroid") => PackSampling::Centroid,
        Some("sample") => PackSampling::Sample,
        _ => PackSampling::Center,
    };
    PackedLoc {
        s: PackScalar::Float,
        interp: if inp.interpolation == InterpolationKind::Linear { " @interpolate(linear)".into() } else { String::new() },
        sampling,
        spilled: false,
    }
}

/// Pack the interface slots of matched varyings tightly: per class (see packClass), the components fill vec4
/// locations in order (a vector may straddle two locations). `producer_of`: fragment input name -> its producer output.
pub fn pack_varyings(fs: &TranslatedStage, producer_of: &IndexMap<String, InterfaceVarRef>, flat_colors: bool) -> PackedVaryings {
    let mut locs: Vec<(PackedLoc, i64)> = Vec::new();
    let mut open: IndexMap<String, usize> = IndexMap::new();
    let mut inputs: IndexMap<String, Vec<Vec<PackPlace>>> = IndexMap::new();
    let mut outputs: IndexMap<String, Vec<Vec<PackPlace>>> = IndexMap::new();
    for inp in &fs.inputs {
        let inp = inp.borrow();
        let Some(out) = producer_of.get(&inp.name) else { continue };
        let cls = pack_class(&inp, flat_colors);
        let key = format!("{}|{}|{}", cls.s.as_str(), cls.interp, cls.sampling.as_str());
        let mut place: Vec<Vec<PackPlace>> = Vec::new();
        for slot in io_slots(&io_leaves(&inp.ty, &inp.accessor)) {
            let n = if let GType::Vector(_, n) = &slot.ty { *n as i64 } else { 1 };
            let mut comps = Vec::new();
            for _ in 0..n {
                let mut li = open.get(&key).copied();
                if li.is_none() || locs[li.unwrap()].1 == 4 {
                    locs.push((cls.clone(), 0));
                    li = Some(locs.len() - 1);
                    open.insert(key.clone(), li.unwrap());
                }
                let li = li.unwrap();
                comps.push(PackPlace { loc: li as i64, comp: locs[li].1 });
                locs[li].1 += 1;
            }
            place.push(comps);
        }
        inputs.insert(inp.name.clone(), place.clone());
        outputs.insert(out.borrow().name.clone(), place);
    }
    let real = locs.len() as i64;
    PackedVaryings { inputs, outputs, locs: locs.into_iter().map(|(l, _)| l).collect(), real }
}

/// Total components of the matched varyings (each double counts two), for GL's component limits.
pub fn varying_component_count(v: &VaryingAssignment, fs: &TranslatedStage) -> i64 {
    let mut n = 0;
    for inp in &fs.inputs {
        let inp = inp.borrow();
        if !v.locations.contains_key(&inp.name) {
            continue;
        }
        for slot in io_slots(&io_leaves(&inp.ty, &inp.accessor)) {
            n += if let GType::Vector(_, c) = &slot.ty { *c as i64 } else { 1 };
        }
    }
    n
}

/// Locations to spill so that `budget` inter-stage locations suffice: flat locations first (they only read the
/// provoking vertex), then linear, then perspective ones. Spilling needs one flat location (the vertex records of
/// the primitive) and one location per interpolation of spilled float values (barycentrics). None: impossible.
pub fn spill_choice(locs: &[PackedLoc], budget: i64) -> Option<BTreeSet<usize>> {
    let rank = |l: &PackedLoc| if l.s == PackScalar::Uint { 0 } else if !l.interp.is_empty() { 1 } else { 2 };
    let mut order: Vec<usize> = (0..locs.len()).collect();
    order.sort_by(|&a, &b| rank(&locs[a]).cmp(&rank(&locs[b])).then(b.cmp(&a)));
    let mut spilled = BTreeSet::new();
    for i in order {
        spilled.insert(i);
        let sp: Vec<&PackedLoc> = spilled.iter().map(|&k| &locs[k]).collect();
        let over = 1
            + i64::from(sp.iter().any(|l| l.s == PackScalar::Float && l.interp.is_empty()))
            + i64::from(sp.iter().any(|l| l.s == PackScalar::Float && !l.interp.is_empty()));
        if locs.len() as i64 - spilled.len() as i64 + over <= budget {
            return Some(spilled);
        }
    }
    None
}

/// The varying assignment of a draw that has `budget` inter-stage locations for the program's varyings: the
/// matched assignment when it fits, else tightly packed, else packed with spilled locations (when `spill`).
/// Exceeding the device's inter-stage variables is legal in GL (GL_MAX_FRAGMENT_INPUT_COMPONENTS is 128;
/// emulation varyings and fragment built-ins also take inter-stage variables in WebGPU).
/// (`spill` defaults to true in the TS.)
pub fn fit_varyings(v: &Rc<VaryingAssignment>, producer: &TranslatedStage, fs: &TranslatedStage, budget: i64, flat_colors: bool, spill: bool) -> Rc<VaryingAssignment> {
    if v.packed.is_none() && varying_location_count(v, fs) <= budget {
        return v.clone();
    }
    let mut producer_of: IndexMap<String, InterfaceVarRef> = IndexMap::new();
    for inp in &fs.inputs {
        let name = inp.borrow().name.clone();
        let pn = v.producers.as_ref().and_then(|p| p.get(&name));
        let out = pn.and_then(|pn| producer.outputs.iter().find(|o| o.borrow().name == *pn));
        if let Some(out) = out {
            producer_of.insert(name, out.clone());
        }
    }
    let mut packed = pack_varyings(fs, &producer_of, flat_colors);
    let spilled = if spill && packed.locs.len() as i64 > budget { spill_choice(&packed.locs, budget) } else { None };
    if let Some(spilled) = spilled {
        // Real locations first (renumbered), then the spilled ones.
        let keys: Vec<usize> = (0..packed.locs.len()).collect();
        let order: Vec<usize> = keys.iter().copied().filter(|i| !spilled.contains(i)).chain(keys.iter().copied().filter(|i| spilled.contains(i))).collect();
        let mut to = vec![0i64; keys.len()];
        for (i, old) in order.iter().enumerate() {
            to[*old] = i as i64;
        }
        let remap = |pl: &IndexMap<String, Vec<Vec<PackPlace>>>| -> IndexMap<String, Vec<Vec<PackPlace>>> {
            pl.iter()
                .map(|(n, slots)| {
                    (n.clone(), slots.iter().map(|cs| cs.iter().map(|c| PackPlace { loc: to[c.loc as usize], comp: c.comp }).collect()).collect())
                })
                .collect()
        };
        let p0 = packed;
        packed = PackedVaryings {
            inputs: remap(&p0.inputs),
            outputs: remap(&p0.outputs),
            locs: order
                .iter()
                .map(|&old| {
                    let mut l = p0.locs[old].clone();
                    if spilled.contains(&old) {
                        l.spilled = true;
                    }
                    l
                })
                .collect(),
            real: order.len() as i64 - spilled.len() as i64,
        };
    }
    Rc::new(VaryingAssignment { packed: Some(packed), ..(**v).clone() })
}

/// Key of a fitted assignment's packing (module cache keys).
pub fn fit_key(v: &VaryingAssignment) -> String {
    let Some(p) = &v.packed else { return String::new() };
    let locs: String = p
        .locs
        .iter()
        .map(|l| format!("{}{}{}", &l.s.as_str()[..1], l.interp.len(), l.sampling.as_str().chars().next().map(String::from).unwrap_or_default()))
        .collect();
    format!("pk{}/{}", p.real, locs)
}

/// Scalar component c of slot value `v` as an f32 (float locations) or its u32 bits (flat locations).
pub fn pack_comp(v: &str, t: &GType, c: i64, s: PackScalar) -> String {
    let n = if let GType::Vector(_, n) = t { *n } else { 1 };
    let x = if n == 1 { v.to_string() } else { format!("({v}).{}", ['x', 'y', 'z', 'w'].get(c as usize).copied().unwrap_or('x')) };
    if s == PackScalar::Float {
        return x;
    }
    if scalar_kind(t) == Some(ScalarKind::Uint) {
        x
    } else {
        format!("bitcast<u32>({x})")
    }
}

/// An inter-stage output of a vertex-processing stage (spilled packed locations only go to vertex records).
#[derive(Clone, Debug)]
pub struct OutputField {
    pub field: String,
    pub loc: i64,
    pub ty: GType,
    pub interp: String,
    pub acc: String,
    pub spilled: bool,
}

/// Output fields of packed locations: each location's vec4 built from the slot values placed in it (spilled ones flagged).
/// `items`: (output name, its interface slots).
pub fn packed_output_fields(packed: &PackedVaryings, items: &[(String, Vec<IoSlot>)]) -> Vec<OutputField> {
    let mut comps: Vec<[Option<String>; 4]> = packed.locs.iter().map(|_| Default::default()).collect();
    for (name, slots) in items {
        let Some(place) = packed.outputs.get(name) else { continue };
        for (i, slot) in slots.iter().enumerate() {
            let Some(pl) = place.get(i) else { continue };
            for (c, p) in pl.iter().enumerate() {
                comps[p.loc as usize][p.comp as usize] = Some(pack_comp(&slot.value, &slot.ty, c as i64, packed.locs[p.loc as usize].s));
            }
        }
    }
    packed
        .locs
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let zero = if l.s == PackScalar::Float { "0.0f" } else { "0u" };
            let sk = if l.s == PackScalar::Float { ScalarKind::Float } else { ScalarKind::Uint };
            let args: Vec<String> = (0..4).map(|c| comps[i][c].clone().unwrap_or_else(|| zero.to_string())).collect();
            OutputField {
                field: format!("_wpk{i}"),
                loc: i as i64,
                ty: GType::Vector(sk, 4),
                interp: l.interp.clone(),
                acc: format!("vec4<{}>({})", wgsl_scalar(sk), args.join(", ")),
                spilled: l.spilled,
            }
        })
        .collect()
}

/// Value of a packed fragment input slot from the per-location values `loc_val(loc)` (vec4 of the location's kind).
pub fn packed_input_value(packed: &PackedVaryings, place: &[PackPlace], t: &GType, loc_val: &dyn Fn(i64) -> String) -> String {
    let sk = scalar_kind(t).unwrap_or(ScalarKind::Float);
    let ws = wgsl_scalar(sk);
    let cs: Vec<String> = place
        .iter()
        .map(|p| {
            let x = format!("{}.{}", loc_val(p.loc), ['x', 'y', 'z', 'w'].get(p.comp as usize).copied().unwrap_or('x'));
            if packed.locs[p.loc as usize].s == PackScalar::Float || sk == ScalarKind::Uint {
                x
            } else {
                format!("bitcast<{ws}>({x})")
            }
        })
        .collect();
    if cs.len() == 1 {
        cs[0].clone()
    } else {
        format!("vec{}<{ws}>({})", cs.len(), cs.join(", "))
    }
}
