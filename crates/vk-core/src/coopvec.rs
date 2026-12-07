//! `VK_NV_cooperative_vector`: the combinations of components the shaders may multiply (`vkGetPhysicalDeviceCooperativeVectorPropertiesNV`),
//! and the conversion of a matrix between the layouts and the component types of `vkConvertCooperativeVectorMatrixNV`
//! and `vkCmdConvertCooperativeVectorMatrixNV`.
//!
//! The shaders are the SPIR-V frontend's (`gl-shader`'s `coopvec`): a cooperative vector is an array of its components, and a
//! matrix is read from the bytes of its buffer as the interpretation and the layout of the instruction say. The two optimal layouts
//! are not different from each other: the matrix is row-major, each row padded to 16 bytes, the layout `convert` makes of them.
use vk_types::*;

/// The stages whose shaders may use cooperative vectors (the ray tracing, mesh and task stages are not supported).
pub const SUPPORTED_STAGES: VkShaderStageFlags = VK_SHADER_STAGE_COMPUTE_BIT
    | VK_SHADER_STAGE_VERTEX_BIT
    | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
    | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
    | VK_SHADER_STAGE_GEOMETRY_BIT
    | VK_SHADER_STAGE_FRAGMENT_BIT;

/// The largest vector (`maxCooperativeVectorComponents`).
pub const MAX_COMPONENTS: u32 = 1024;

const F16: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT16_KHR;
const F32: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT32_KHR;
const S8: VkComponentTypeKHR = VK_COMPONENT_TYPE_SINT8_KHR;
const U8: VkComponentTypeKHR = VK_COMPONENT_TYPE_UINT8_KHR;
const S32: VkComponentTypeKHR = VK_COMPONENT_TYPE_SINT32_KHR;
const U32: VkComponentTypeKHR = VK_COMPONENT_TYPE_UINT32_KHR;
const S8P: VkComponentTypeKHR = VK_COMPONENT_TYPE_SINT8_PACKED_NV;
const U8P: VkComponentTypeKHR = VK_COMPONENT_TYPE_UINT8_PACKED_NV;
const E4M3: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
const E5M2: VkComponentTypeKHR = VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT;

/// What `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` reports: `(input type, input interpretation, matrix interpretation, result
/// type)`, the bias being of the result's type, every one of them with and without the transposed matrix. The input of packed
/// 8-bit integers is a vector of 32-bit ones.
const COMBINATIONS: &[(VkComponentTypeKHR, VkComponentTypeKHR, VkComponentTypeKHR, VkComponentTypeKHR)] = &[
    (F16, F16, F16, F16),
    (F16, F16, F16, F32),
    (F32, F32, F32, F32),
    (F32, F16, F16, F32),
    (U8, U8, U8, U32),
    (U8, U8, U8, S32),
    (U8, U8, S8, S32),
    (S8, S8, U8, S32),
    (S8, S8, S8, S32),
    (U32, S8P, S8, S32),
    (U32, U8P, S8, S32),
    (S32, S8, S8, S32),
    (F32, S8, S8, S32),
    (F16, E4M3, E4M3, F16),
    (F16, E5M2, E5M2, F16),
];

pub fn properties() -> Vec<VkCooperativeVectorPropertiesNV> {
    COMBINATIONS
        .iter()
        .map(|&(input, interpretation, matrix, result)| VkCooperativeVectorPropertiesNV {
            sType: VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV,
            pNext: std::ptr::null_mut(),
            inputType: input,
            inputInterpretation: interpretation,
            matrixInterpretation: matrix,
            biasInterpretation: result,
            resultType: result,
            transpose: 1,
        })
        .collect()
}

// ---- matrices in memory ----

/// The bytes of a component of the type `t`, if it is one a matrix may hold.
pub fn component_size(t: VkComponentTypeKHR) -> Option<usize> {
    Some(match t {
        VK_COMPONENT_TYPE_SINT8_KHR | VK_COMPONENT_TYPE_UINT8_KHR | E4M3 | E5M2 => 1,
        VK_COMPONENT_TYPE_FLOAT16_KHR | VK_COMPONENT_TYPE_BFLOAT16_KHR | VK_COMPONENT_TYPE_SINT16_KHR | VK_COMPONENT_TYPE_UINT16_KHR => 2,
        VK_COMPONENT_TYPE_FLOAT32_KHR | S32 | U32 => 4,
        VK_COMPONENT_TYPE_FLOAT64_KHR | VK_COMPONENT_TYPE_SINT64_KHR | VK_COMPONENT_TYPE_UINT64_KHR => 8,
        _ => return None,
    })
}

/// The shape and the placement of a matrix.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    pub component: VkComponentTypeKHR,
    pub rows: u32,
    pub columns: u32,
    pub layout: VkCooperativeVectorMatrixLayoutNV,
    /// The bytes between the rows of a row-major matrix or the columns of a column-major one (0: packed); the optimal layouts have their own.
    pub stride: usize,
}

impl Matrix {
    /// The stride the layout really has.
    fn row_stride(&self, size: usize) -> usize {
        let (rows, columns) = (self.rows as usize, self.columns as usize);
        match self.layout {
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV if self.stride != 0 => self.stride,
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV => columns * size,
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_COLUMN_MAJOR_NV if self.stride != 0 => self.stride,
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_COLUMN_MAJOR_NV => rows * size,
            _ => (columns * size + 15) & !15,
        }
    }

    /// The bytes the matrix takes. The optimal layouts take whole 64-byte blocks: an application places the matrices that follow
    /// one after the other at that alignment, and the size it queried must end where the next one may start.
    pub fn size(&self) -> Option<usize> {
        let size = component_size(self.component)?;
        let stride = self.row_stride(size);
        Some(match self.layout {
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_COLUMN_MAJOR_NV => stride * self.columns as usize,
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV => stride * self.rows as usize,
            _ => (stride * self.rows as usize).next_multiple_of(64),
        })
    }

    /// The byte of the component in the row `r` and the column `c`.
    fn at(&self, r: usize, c: usize, size: usize, stride: usize) -> usize {
        match self.layout {
            VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_COLUMN_MAJOR_NV => c * stride + r * size,
            _ => r * stride + c * size,
        }
    }
}

// ---- components ----

/// A component read from memory: a float, or an integer.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Value {
    Float(f64),
    Int(i128),
}

pub(crate) fn f16_to_f64(h: u16) -> f64 {
    let (sign, exp, man) = (if h & 0x8000 != 0 { -1.0 } else { 1.0 }, i32::from((h >> 10) & 0x1F), f64::from(h & 0x3FF));
    match exp {
        0 => sign * man * 2f64.powi(-24),
        0x1F if man == 0.0 => sign * f64::INFINITY,
        0x1F => f64::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f64.powi(exp - 15),
    }
}

/// The value of the 8-bit float `b` of the format with `exp_bits` exponent bits.
pub(crate) fn f8_to_f64(b: u8, exp_bits: u32) -> f64 {
    let man_bits = 7 - exp_bits;
    let exp = i32::from((b >> man_bits) & ((1 << exp_bits) - 1));
    let man = b & ((1 << man_bits) - 1);
    if exp == (1 << exp_bits) - 1 {
        // E5M2 keeps IEEE's infinity and NaN; E4M3 only has a NaN, at the top of its range.
        if exp_bits == 5 {
            return if man == 0 { if b & 0x80 != 0 { f64::NEG_INFINITY } else { f64::INFINITY } } else { f64::NAN };
        }
        if man == (1u8 << man_bits) - 1 {
            return f64::NAN;
        }
    }
    f8_grid(b, exp_bits)
}

/// The value of the code `b` were the top exponent of its format an ordinary one (the grid rounding measures against: the first
/// code past the largest finite value is where the values that overflow land).
fn f8_grid(b: u8, exp_bits: u32) -> f64 {
    let man_bits = 7 - exp_bits;
    let bias = (1i32 << (exp_bits - 1)) - 1;
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((b >> man_bits) & ((1 << exp_bits) - 1));
    let man = f64::from(b & ((1 << man_bits) - 1));
    let scale = f64::from(1u32 << man_bits);
    if exp == 0 {
        sign * man / scale * 2f64.powi(1 - bias)
    } else {
        sign * (1.0 + man / scale) * 2f64.powi(exp - bias)
    }
}

/// The bits of the 8-bit float format nearest to `v` (ties to the even mantissa). The values past the largest finite one do not
/// saturate: they round to the code after it, which is infinity for E5M2 and NaN for E4M3 (no infinity), and so do the infinities
/// themselves; NaN stays NaN.
pub(crate) fn f64_to_f8(v: f64, exp_bits: u32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0 };
    // (E5M2: 0x7C is infinity; E4M3: 0x7F is NaN.)
    let (past, overflow) = if exp_bits == 5 { (0x7Cu8, 0x7C | sign) } else { (0x7Fu8, 0x7F) };
    if v.is_nan() {
        return 0x7F;
    }
    let a = v.abs();
    if a.is_infinite() {
        return overflow;
    }
    // (Past halfway to the code after the largest finite one, or at it when that code is the even one, the value overflows; the search
    // below cannot tell, as the distances of a huge value to the two largest codes are the same double.)
    let halfway = (f8_grid(past - 1, exp_bits) + f8_grid(past, exp_bits)) / 2.0;
    if a > halfway || (a == halfway && past & 1 == 0) {
        return overflow;
    }
    let mut best = (0u8, f64::INFINITY);
    for code in 0..=past {
        let d = (f8_grid(code, exp_bits) - a).abs();
        if d < best.1 || (d == best.1 && code & 1 == 0) {
            best = (code, d);
        }
    }
    if best.0 == past {
        overflow
    } else {
        best.0 | sign
    }
}

fn read(t: VkComponentTypeKHR, b: &[u8]) -> Value {
    let mut w = [0u8; 8];
    w[..b.len()].copy_from_slice(b);
    let u = u64::from_le_bytes(w);
    match t {
        F16 => Value::Float(f16_to_f64(u as u16)),
        VK_COMPONENT_TYPE_BFLOAT16_KHR => Value::Float(f64::from(f32::from_bits((u as u32) << 16))),
        F32 => Value::Float(f64::from(f32::from_bits(u as u32))),
        VK_COMPONENT_TYPE_FLOAT64_KHR => Value::Float(f64::from_bits(u)),
        E4M3 => Value::Float(f8_to_f64(u as u8, 4)),
        E5M2 => Value::Float(f8_to_f64(u as u8, 5)),
        S8 => Value::Int(i128::from(u as u8 as i8)),
        VK_COMPONENT_TYPE_SINT16_KHR => Value::Int(i128::from(u as u16 as i16)),
        S32 => Value::Int(i128::from(u as u32 as i32)),
        VK_COMPONENT_TYPE_SINT64_KHR => Value::Int(i128::from(u as i64)),
        _ => Value::Int(i128::from(u)),
    }
}

/// The range of the integer type `t`.
fn int_range(t: VkComponentTypeKHR) -> Option<(i128, i128)> {
    Some(match t {
        S8 => (i8::MIN.into(), i8::MAX.into()),
        VK_COMPONENT_TYPE_SINT16_KHR => (i16::MIN.into(), i16::MAX.into()),
        S32 => (i32::MIN.into(), i32::MAX.into()),
        VK_COMPONENT_TYPE_SINT64_KHR => (i64::MIN.into(), i64::MAX.into()),
        U8 => (0, u8::MAX.into()),
        VK_COMPONENT_TYPE_UINT16_KHR => (0, u16::MAX.into()),
        U32 => (0, u32::MAX.into()),
        VK_COMPONENT_TYPE_UINT64_KHR => (0, u64::MAX.into()),
        _ => return None,
    })
}

/// The little-endian bytes of `v` converted to the type `t` (integers saturate, floats round to nearest even), `out.len()` of them.
fn write(t: VkComponentTypeKHR, v: Value, out: &mut [u8]) {
    let bytes = match t {
        F16 | VK_COMPONENT_TYPE_BFLOAT16_KHR | F32 | VK_COMPONENT_TYPE_FLOAT64_KHR | E4M3 | E5M2 => {
            let f = match v {
                Value::Float(f) => f,
                Value::Int(i) => i as f64,
            };
            match t {
                F16 => crate::blocks::f16_bits(f as f32).to_le_bytes().to_vec(),
                VK_COMPONENT_TYPE_BFLOAT16_KHR => bf16_bits(f as f32).to_le_bytes().to_vec(),
                F32 => (f as f32).to_le_bytes().to_vec(),
                VK_COMPONENT_TYPE_FLOAT64_KHR => f.to_le_bytes().to_vec(),
                E4M3 => vec![f64_to_f8(f, 4)],
                _ => vec![f64_to_f8(f, 5)],
            }
        }
        _ => {
            let (lo, hi) = int_range(t).unwrap_or((0, 0));
            let i = match v {
                Value::Int(i) => i,
                Value::Float(f) if f.is_nan() => 0,
                Value::Float(f) => round_even(f).clamp(lo as f64, hi as f64) as i128,
            };
            i.clamp(lo, hi).to_le_bytes().to_vec()
        }
    };
    out.copy_from_slice(&bytes[..out.len()]);
}

fn round_even(f: f64) -> f64 {
    let r = f.round();
    if (f - f.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - f.signum()
    } else {
        r
    }
}

/// `v` as the bits of a bfloat16, rounded to nearest even.
pub(crate) fn bf16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    if v.is_nan() {
        return ((x >> 16) | 0x40) as u16;
    }
    ((x + 0x7FFF + ((x >> 16) & 1)) >> 16) as u16
}

/// One conversion of a matrix in device memory (`vkCmdConvertCooperativeVectorMatrixNV`).
#[derive(Clone, Copy, Debug)]
pub struct Conversion {
    pub src_address: u64,
    pub src_size: u64,
    pub dst_address: u64,
    /// The bytes of memory at `dst_address`.
    pub dst_size: u64,
    pub from: Matrix,
    pub to: Matrix,
}

/// The matrix `src` (laid out as `from` says) in the layout and the component type of `to`; the bytes between the rows are zero.
/// `None` if a component type is not one a matrix may hold, or the matrices differ in shape.
pub fn convert(src: &[u8], from: &Matrix, to: &Matrix) -> Option<Vec<u8>> {
    if (from.rows, from.columns) != (to.rows, to.columns) {
        return None;
    }
    let (fs, ts) = (component_size(from.component)?, component_size(to.component)?);
    let (fstride, tstride) = (from.row_stride(fs), to.row_stride(ts));
    let mut out = vec![0u8; to.size()?];
    for r in 0..from.rows as usize {
        for c in 0..from.columns as usize {
            let at = from.at(r, c, fs, fstride);
            // (A source that is too short reads as zeros.)
            let mut bytes = [0u8; 8];
            if let Some(b) = src.get(at..(at + fs).min(src.len())) {
                bytes[..b.len()].copy_from_slice(b);
            }
            let v = read(from.component, &bytes[..fs]);
            let o = to.at(r, c, ts, tstride);
            write(to.component, v, &mut out[o..o + ts]);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(component: VkComponentTypeKHR, rows: u32, columns: u32, layout: VkCooperativeVectorMatrixLayoutNV, stride: usize) -> Matrix {
        Matrix { component, rows, columns, layout, stride }
    }

    #[test]
    fn the_properties_name_the_ctss_combinations() {
        let p = properties();
        let has = |i, ii, m, r| p.iter().any(|e| e.inputType == i && e.inputInterpretation == ii && e.matrixInterpretation == m && e.biasInterpretation == r && e.resultType == r && e.transpose == 1);
        assert!(has(F16, F16, F16, F16) && has(U8, U8, S8, S32) && has(U32, S8P, S8, S32) && has(F16, E5M2, E5M2, F16));
        assert!(p.iter().all(|e| e.sType == VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV));
    }

    #[test]
    fn the_sizes_follow_the_layouts() {
        // Row major: the rows are `stride` apart, 0 is packed; column major: the columns.
        assert_eq!(matrix(F16, 3, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0).size(), Some(30));
        assert_eq!(matrix(F16, 3, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 16).size(), Some(48));
        assert_eq!(matrix(F32, 3, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_COLUMN_MAJOR_NV, 0).size(), Some(60));
        // The optimal layouts pad the rows to 16 bytes, ignore the stride and take whole blocks of 64 bytes.
        assert_eq!(matrix(S8, 4, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, 99).size(), Some(64));
        assert_eq!(matrix(F32, 2, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV, 0).size(), Some(64));
        // (A single row of 10 bytes is a 16-byte stride, and the block is still a whole 64 bytes.)
        assert_eq!(matrix(S8, 1, 10, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, 0).size(), Some(64));
        assert_eq!(matrix(F16, 9, 9, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV, 0).size(), Some(320));
        assert_eq!(matrix(VK_COMPONENT_TYPE_SINT8_PACKED_NV, 2, 2, 0, 0).size(), None);
    }

    #[test]
    fn a_matrix_survives_the_trip_through_the_optimal_layout() {
        let row = matrix(F16, 3, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0);
        let src: Vec<u8> = (0..15).flat_map(|i| crate::blocks::f16_bits(i as f32).to_le_bytes()).collect();
        let optimal = matrix(F16, 3, 5, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, 0);
        let mid = convert(&src, &row, &optimal).unwrap();
        assert_eq!(mid.len(), 64);
        // The element (1, 2) is the 7th of the matrix, at the second row of 16 bytes.
        assert_eq!(u16::from_le_bytes([mid[16 + 4], mid[16 + 5]]), crate::blocks::f16_bits(7.0));
        // (The padding is zero.)
        assert!(mid[10..16].iter().all(|&b| b == 0));
        assert_eq!(convert(&mid, &optimal, &row).unwrap(), src);
    }

    #[test]
    fn a_column_major_matrix_is_the_transposed_row_major_one() {
        let col = matrix(S8, 2, 3, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_COLUMN_MAJOR_NV, 0);
        let row = matrix(S8, 2, 3, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0);
        // Row major [[1, 2, 3], [4, 5, 6]] is the columns (1, 4), (2, 5), (3, 6).
        assert_eq!(convert(&[1, 2, 3, 4, 5, 6], &row, &col).unwrap(), vec![1, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn components_convert_rounding_to_nearest_even_and_overflowing_past_the_largest_finite_value() {
        let (f32m, f16m, e4m3, i8m) = (
            matrix(F32, 1, 4, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0),
            matrix(F16, 1, 4, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0),
            matrix(E4M3, 1, 4, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0),
            matrix(S8, 1, 4, VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV, 0),
        );
        let src: Vec<u8> = [0.5f32, 2.5, -3.5, 1000.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = convert(&src, &f32m, &f16m).unwrap();
        assert_eq!(u16::from_le_bytes([h[0], h[1]]), 0x3800);
        assert_eq!(u16::from_le_bytes([h[6], h[7]]), crate::blocks::f16_bits(1000.0));
        // 2.5 and 3.5 are exact in E4M3; 1000 is past 464, halfway to the code after 448, and E4M3 has no infinity: NaN.
        let e = convert(&src, &f32m, &e4m3).unwrap();
        assert_eq!(f8_to_f64(e[1], 4), 2.5);
        assert_eq!(f8_to_f64(e[2], 4), -3.5);
        assert!(f8_to_f64(e[3], 4).is_nan());
        // The integers round half to even and saturate.
        let i = convert(&src, &f32m, &i8m).unwrap();
        assert_eq!(i, vec![0, 2, 0xFC, 127]);
    }

    #[test]
    fn the_float8_formats_decode_their_extremes() {
        assert_eq!(f8_to_f64(0x7E, 4), 448.0);
        assert!(f8_to_f64(0x7F, 4).is_nan());
        assert_eq!(f8_to_f64(0x7B, 5), 57344.0);
        assert_eq!(f8_to_f64(0x7C, 5), f64::INFINITY);
        assert_eq!(f8_to_f64(0x01, 4), 2f64.powi(-9));
        assert_eq!(f64_to_f8(1e9, 5), 0x7C);
        assert_eq!(f64_to_f8(-1e9, 5), 0xFC);
        // Halfway to the next code ties to the even one: 464 stays 448, 61440 goes up to infinity.
        assert_eq!(f64_to_f8(464.0, 4), 0x7E);
        assert!(f8_to_f64(f64_to_f8(464.5, 4), 4).is_nan());
        assert_eq!(f64_to_f8(57344.0, 5), 0x7B);
        assert_eq!(f64_to_f8(61440.0, 5), 0x7C);
        assert_eq!(f64_to_f8(f64::INFINITY, 4), 0x7F);
        assert_eq!(f64_to_f8(f64::NEG_INFINITY, 5), 0xFC);
        assert_eq!(f64_to_f8(f64::NAN, 5), 0x7F);
        // The smallest subnormal and the tie below it (to zero, the even code).
        assert_eq!(f64_to_f8(2f64.powi(-9), 4), 0x01);
        assert_eq!(f64_to_f8(2f64.powi(-10), 4), 0x00);
        assert_eq!(f64_to_f8(-0.0, 4), 0x80);
    }

    /// The CTS reference conversion of `setDataFloat` (framework `vktCooperativeVectorUtils.cpp`) to the 8-bit format with `exp_bits`.
    fn cts_set(value: f32, exp_bits: u32) -> u8 {
        let man_bits = 7 - exp_bits;
        let sign_bit = man_bits + exp_bits;
        let e4m3 = exp_bits == 4;
        let int_val = value.to_bits();
        let mut sign = int_val & 0x8000_0000;
        let mut exp = (int_val & 0x7F80_0000) as i32;
        let mut mantissa = int_val & 0x007F_FFFF;
        let mut value = value;
        if exp == 0x7F80_0000 {
            if mantissa != 0 || e4m3 {
                exp = (1 << exp_bits) - 1;
                mantissa = (1 << man_bits) - 1;
                sign = 0;
            } else {
                exp = (1 << exp_bits) - 1;
                mantissa = 0;
            }
        } else {
            exp >>= 23;
            exp -= 127;
            exp += (1 << (exp_bits - 1)) - 1;
            if exp <= 0 {
                if -exp > man_bits as i32 {
                    value = 0.0;
                    exp = 0;
                } else {
                    mantissa |= 1 << 23;
                }
                let sh = 24 - man_bits as i32 - exp;
                if sh < 32 && mantissa & (1u32 << sh) != 0 {
                    mantissa += 1;
                }
                let sh = 23 - man_bits as i32 - exp;
                mantissa = mantissa.wrapping_add(if sh < 32 { (1u32 << sh) - 1 } else { 0 });
                mantissa >>= 23 - man_bits;
                mantissa >>= 1 - exp;
                exp = 0;
            } else {
                if mantissa & (1 << (23 - man_bits)) != 0 {
                    mantissa += 1;
                }
                mantissa += (1 << (22 - man_bits)) - 1;
                if mantissa & (1 << 23) != 0 {
                    exp += 1;
                    mantissa = 0;
                }
                mantissa >>= 23 - man_bits;
            }
            if exp >= (1 << exp_bits) - 1 {
                if e4m3 {
                    if exp >= (1 << exp_bits) {
                        exp = (1 << exp_bits) - 1;
                        mantissa = (1 << man_bits) - 1;
                        sign = 0;
                    }
                } else {
                    exp = (1 << exp_bits) - 1;
                    mantissa = 0;
                }
            }
        }
        sign >>= 31;
        sign <<= sign_bit;
        let mut result = sign | ((exp as u32) << man_bits) | mantissa;
        if value == 0.0 && !value.is_nan() {
            result = sign;
        }
        result as u8
    }

    #[test]
    fn the_float8_conversions_agree_with_the_reference_of_the_conformance_tests_on_every_high_half_word_and_random_words() {
        let mut state = 1234u64;
        let mut inputs: Vec<f32> = (0..65536u32).map(|i| f32::from_bits(i << 16)).collect();
        for _ in 0..65536 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            inputs.push(f32::from_bits((state >> 32) as u32));
        }
        for exp_bits in [4u32, 5] {
            let differences: Vec<String> = inputs
                .iter()
                .filter_map(|&v| {
                    let (a, b) = (cts_set(v, exp_bits), f64_to_f8(f64::from(v), exp_bits));
                    let (fa, fb) = (f8_to_f64(a, exp_bits), f8_to_f64(b, exp_bits));
                    (fa != fb && !(fa.is_nan() && fb.is_nan())).then(|| format!("{v:e} ({:#010x}): reference {a:#04x}, ours {b:#04x}", v.to_bits()))
                })
                .collect();
            assert!(differences.is_empty(), "{} exponent bits: {} differences, first {:?}", exp_bits, differences.len(), &differences[..differences.len().min(8)]);
        }
    }

    #[test]
    fn a_value_far_past_the_largest_finite_one_overflows_although_two_codes_are_the_same_distance_away() {
        // (5.8e17 - 480 and 5.8e17 - 448 are the same double.)
        assert!(f8_to_f64(f64_to_f8(5.8096435e17, 4), 4).is_nan());
        assert_eq!(f64_to_f8(-5.8096435e17, 5), 0xFC);
    }
}
