//! Cooperative matrices (`VK_KHR_cooperative_matrix`, `VK_EXT_cooperative_matrix_maintenance1`): the shapes and types a
//! shader may use. A compute shader holds each matrix whole in every invocation (see gl-shader `spirv::frontend::coopmat`),
//! so any combination of the element types below is a loop over the elements.

use vk_types::*;

const F16: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT16_KHR;
const F32: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT32_KHR;
const S8: VkComponentTypeKHR = VK_COMPONENT_TYPE_SINT8_KHR;
const U8: VkComponentTypeKHR = VK_COMPONENT_TYPE_UINT8_KHR;
const S32: VkComponentTypeKHR = VK_COMPONENT_TYPE_SINT32_KHR;
const U32: VkComponentTypeKHR = VK_COMPONENT_TYPE_UINT32_KHR;
const BF16: VkComponentTypeKHR = VK_COMPONENT_TYPE_BFLOAT16_KHR;
const E4M3: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
const E5M2: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT;

/// The stages whose shaders may use cooperative matrices.
pub const SUPPORTED_STAGES: VkShaderStageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

/// The multiple every dimension of a flexible matrix is of (`VK_EXT_cooperative_matrix_maintenance1`).
const GRANULARITY: u32 = 8;

/// `(A and B, C and result, saturating)` of every multiply-add the device supports: the float types in every pairing but a
/// float8 C and result, the integer ones in every pairing but a signed 8-bit C and result (the saturating accumulation clamps a
/// 32-bit sum). A signed 8-bit accumulator is left out because the CTS reference masks the sum to 0..255 and compares it with
/// the sign-extended result, so no implementation can pass a negative one, and nothing but that test accumulates in 8 bits.
/// A float8 accumulator is left out because the CTS reduction tests compare the unrounded float sum of the matrix with the
/// float8 result within 3/1024 of it: with the data they fill (multiples of a half), most sums are not within that of any float8
/// value (116.5 against the nearest E4M3 value 120, 22 against the nearest E5M2 value 20), so no implementation can pass them,
/// and the split-barrier test keeps its intermediate matrix in the float8 type where the reference rounds once at the end.
fn combinations() -> Vec<(VkComponentTypeKHR, VkComponentTypeKHR, bool)> {
    let mut v = Vec::new();
    // The float formats (half, single, bfloat16, the two float8) are `f32`s rounded to the format, so every pairing works.
    let floats = [F16, F32, BF16, E4M3, E5M2];
    for ab in floats {
        for cr in [F16, F32, BF16] {
            v.push((ab, cr, false));
        }
    }
    for ab in [S8, U8, S32, U32] {
        for cr in [U8, S32, U32] {
            v.push((ab, cr, false));
            if cr == S32 || cr == U32 {
                v.push((ab, cr, true));
            }
        }
    }
    v
}

/// The sizes of a combination: 16x16x16, plus a narrower and a deeper one.
fn shapes(ab: VkComponentTypeKHR) -> &'static [(u32, u32, u32)] {
    match ab {
        S8 | U8 | E4M3 | E5M2 => &[(16, 16, 16), (16, 8, 32)],
        F16 | F32 | BF16 => &[(16, 16, 16), (16, 8, 16)],
        _ => &[(16, 16, 16)],
    }
}

/// What `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` reports.
pub fn properties() -> Vec<VkCooperativeMatrixPropertiesKHR> {
    let mut out = Vec::new();
    for (ab, cr, saturating) in combinations() {
        for &(m, n, k) in shapes(ab) {
            out.push(VkCooperativeMatrixPropertiesKHR {
                sType: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                pNext: std::ptr::null_mut(),
                MSize: m,
                NSize: n,
                KSize: k,
                AType: ab,
                BType: ab,
                CType: cr,
                ResultType: cr,
                saturatingAccumulation: saturating as VkBool32,
                scope: VK_SCOPE_SUBGROUP_KHR,
            });
        }
    }
    out
}

/// The sizes of an NV combination: those of `shapes`, but the 8-bit integer ones have no matrix of 128 components or more (the
/// real sizes are 16x16, 16x32, 32x8): the CTS writes `length()` of every matrix of a combination into a component of its type, and
/// a matrix is held whole by every invocation here, so its `length()` is rows times columns, which a signed 8-bit component wraps
/// to a negative number from 128 on.
fn shapes_nv(ab: VkComponentTypeKHR) -> &'static [(u32, u32, u32)] {
    match ab {
        S8 | U8 => &[(8, 8, 8), (4, 4, 16)],
        _ => shapes(ab),
    }
}

/// What `vkGetPhysicalDeviceCooperativeMatrixPropertiesNV` reports (`VK_NV_cooperative_matrix`): the combinations of half, single
/// and 8 and 32-bit integer components (the types the extension's shaders can name) that do not saturate, with a half, single
/// or 32-bit accumulator (an 8-bit one would hold a `length()` of rows times columns, see `shapes_nv`).
pub fn properties_nv() -> Vec<VkCooperativeMatrixPropertiesNV> {
    let nv_types = [F16, F32, S8, U8, S32, U32];
    let nv_accumulators = [F16, F32, S32, U32];
    let mut out = Vec::new();
    for (ab, cr, saturating) in combinations() {
        if saturating || !nv_types.contains(&ab) || !nv_accumulators.contains(&cr) {
            continue;
        }
        for &(m, n, k) in shapes_nv(ab) {
            out.push(VkCooperativeMatrixPropertiesNV {
                sType: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_NV,
                pNext: std::ptr::null_mut(),
                MSize: m,
                NSize: n,
                KSize: k,
                AType: ab,
                BType: ab,
                CType: cr,
                DType: cr,
                scope: VK_SCOPE_SUBGROUP_KHR,
            });
        }
    }
    out
}

/// What `vkGetPhysicalDeviceCooperativeMatrixProperties2EXT` reports for `info`: the combinations of the subgroup scope
/// (whose matrices are any multiple of the granularity), those that saturate when the flags ask for it.
pub fn properties2(info: &VkPhysicalDeviceCooperativeMatrixInfo2EXT) -> Vec<VkCooperativeMatrixProperties2EXT> {
    if info.scope != VK_SCOPE_SUBGROUP_KHR {
        return Vec::new();
    }
    let saturating = info.flags & VK_COOPERATIVE_MATRIX_SATURATING_ACCUMULATION_BIT_EXT != 0;
    combinations()
        .into_iter()
        .filter(|&(_, _, sat)| sat == saturating)
        .map(|(ab, cr, _)| VkCooperativeMatrixProperties2EXT {
            sType: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_2_EXT,
            pNext: std::ptr::null_mut(),
            MGranularity: GRANULARITY,
            NGranularity: GRANULARITY,
            KGranularity: GRANULARITY,
            AType: ab,
            BType: ab,
            CType: cr,
            ResultType: cr,
        })
        .collect()
}
