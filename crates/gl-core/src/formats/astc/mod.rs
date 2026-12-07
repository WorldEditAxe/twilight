//! ASTC block decoder (`KHR_texture_compression_astc_ldr` / `_hdr`, Khronos Data Format Specification section 23),
//! for devices without the `texture-compression-astc` feature: 2D blocks (every footprint from 4x4 to 12x12).
//!
//! LDR profile: UNORM16 values (8-bit values for the sRGB formats); HDR endpoint modes, reserved encodings and
//! other illegal blocks decode to the error color (magenta). HDR profile (linear formats): FP16 values, LDR
//! endpoints converted from UNORM16, HDR endpoints (CEM 2, 3, 7, 11, 14, 15) from their logarithmic values;
//! bit-exact with the ARM reference decoder astcenc on Piglit's ASTC miptrees (as the TS decoder it is ported from).

mod endpoints;
mod ise;
mod partition;

pub use endpoints::{lns_to_half, unorm16_to_half_hdr};
use endpoints::{decode_endpoints, decode_hdr_endpoints, Endpoints16};
use ise::{bits, ise_bit_count, ise_decode, unquantize_color, unquantize_weight, Range, RANGES};
use partition::select_partition;

struct BlockMode {
    w: i32,
    h: i32,
    dual: bool,
    range: Range,
}

/// Weight quantization ranges by `(H bit, r)`: H=0: 2, 3, 4, 5, 6, 8 levels; H=1: 10, 12, 16, 20, 24, 32 levels.
const WEIGHT_RANGES: [[i32; 8]; 2] = [[-1, -1, 0, 1, 2, 3, 4, 5], [-1, -1, 6, 7, 8, 9, 10, 11]];

fn decode_block_mode(m: u32) -> Option<BlockMode> {
    let bit = |i: u32| (m >> i) & 1;
    let (w, h, r);
    let hp = bit(9);
    let mut dual = bit(10) == 1;
    let mut h_bit = hp;
    if m & 3 != 0 {
        r = bit(4) | (bit(0) << 1) | (bit(1) << 2);
        let (a, b) = (((m >> 5) & 3) as i32, ((m >> 7) & 3) as i32);
        match (m >> 2) & 3 {
            0 => {
                w = b + 4;
                h = a + 2;
            }
            1 => {
                w = b + 8;
                h = a + 2;
            }
            2 => {
                w = a + 2;
                h = b + 8;
            }
            _ => {
                if bit(8) == 0 {
                    w = a + 2;
                    h = (b & 1) + 6;
                } else {
                    w = (b & 1) + 2;
                    h = a + 2;
                }
            }
        }
    } else {
        if m & 0xf == 0 {
            return None;
        }
        r = bit(4) | (bit(2) << 1) | (bit(3) << 2);
        let a = ((m >> 5) & 3) as i32;
        match (m >> 7) & 3 {
            0 => {
                w = 12;
                h = a + 2;
            }
            1 => {
                w = a + 2;
                h = 12;
            }
            3 => {
                if bit(6) != 0 {
                    return None; // reserved (or void extent, handled before)
                }
                if bit(5) != 0 {
                    w = 10;
                    h = 6;
                } else {
                    w = 6;
                    h = 10;
                }
            }
            _ => {
                let b = ((m >> 9) & 3) as i32;
                w = a + 6;
                h = b + 6;
                dual = false;
                h_bit = 0;
            }
        }
    }
    if r < 2 {
        return None;
    }
    let ri = WEIGHT_RANGES[h_bit as usize][r as usize];
    Some(BlockMode { w, h, dual, range: RANGES[ri as usize] })
}

/// Decodes one 2D ASTC block (16 bytes at `o`) of footprint `bw` x `bh` into `out` (`bw * bh` RGBA values):
/// UNORM16 values, or 8-bit values when `srgb`; the HDR profile (`hdr`, linear formats only) writes FP16 bits.
pub fn decode_astc_block(b: &[u8], o: usize, bw: usize, bh: usize, srgb: bool, out: &mut [u16], hdr: bool) {
    let n = bw * bh;
    let hdr = hdr && !srgb;
    let error = |out: &mut [u16]| {
        // HDR profile: the error color is NaN (FP16 0xFFFF); LDR profile: magenta.
        let c: [u16; 4] = if hdr {
            [0xffff; 4]
        } else if srgb {
            [255, 0, 255, 255]
        } else {
            [65535, 0, 65535, 65535]
        };
        for i in 0..n {
            out[i * 4..i * 4 + 4].copy_from_slice(&c);
        }
    };
    let get = |s: i32, k: u32| bits(b, o, s, k);
    let mode = get(0, 11);
    if mode & 0x1ff == 0x1fc {
        // Void-extent block: a constant color (bit 9: FP16 values, an error in the LDR profile).
        if mode & 0x200 != 0 && !hdr {
            return error(out);
        }
        let (smin, smax, tmin, tmax) = (get(12, 13), get(25, 13), get(38, 13), get(51, 13));
        let all_ones = smin == 0x1fff && smax == 0x1fff && tmin == 0x1fff && tmax == 0x1fff;
        if !all_ones && (smin >= smax || tmin >= tmax) {
            return error(out);
        }
        let c = [get(64, 16), get(80, 16), get(96, 16), get(112, 16)];
        let v: [u32; 4] = if srgb {
            c.map(|x| x >> 8)
        } else if hdr && mode & 0x200 == 0 {
            c.map(unorm16_to_half_hdr)
        } else {
            c
        };
        for i in 0..n {
            for k in 0..4 {
                out[i * 4 + k] = v[k] as u16;
            }
        }
        return;
    }
    let Some(bm) = decode_block_mode(mode) else { return error(out) };
    if bm.w > bw as i32 || bm.h > bh as i32 {
        return error(out);
    }
    let planes = if bm.dual { 2 } else { 1 };
    let n_weights = (bm.w * bm.h * planes) as u32;
    if n_weights > 64 {
        return error(out);
    }
    let weight_bits = ise_bit_count(n_weights, &bm.range);
    if !(24..=96).contains(&weight_bits) {
        return error(out);
    }
    let partitions = get(11, 2) + 1;
    if partitions == 4 && bm.dual {
        return error(out);
    }

    // Color endpoint modes.
    let mut below_weights = 128 - weight_bits as i32;
    let mut cems: Vec<i32> = Vec::new();
    let config_end;
    if partitions == 1 {
        cems.push(get(13, 4) as i32);
        config_end = 17;
    } else {
        config_end = 29;
        let field = get(23, 6);
        let sel = field & 3;
        if sel == 0 {
            for _ in 0..partitions {
                cems.push((field >> 2) as i32);
            }
        } else {
            let extra = 3 * partitions - 4;
            below_weights -= extra as i32;
            let enc = field | (get(below_weights, extra) << 6);
            let base = sel - 1;
            let mut p = 2;
            let mut c: Vec<i32> = Vec::new();
            for _ in 0..partitions {
                c.push((((enc >> p) & 1) + base) as i32 * 4);
                p += 1;
            }
            for ci in c.iter_mut() {
                *ci |= ((enc >> p) & 3) as i32;
                p += 2;
            }
            cems.extend(c);
        }
    }
    let mut ccs = -1i32;
    if bm.dual {
        below_weights -= 2;
        ccs = get(below_weights, 2) as i32;
    }
    let n_values: i32 = cems.iter().map(|m| 2 * ((m >> 2) + 1)).sum();
    if n_values > 18 {
        return error(out);
    }
    let color_bits = below_weights - config_end;
    // The largest color range whose encoding fits (at least 6 levels).
    let ci = (0..RANGES.len()).rev().find(|&i| ise_bit_count(n_values as u32, &RANGES[i]) as i32 <= color_bits);
    let Some(ci) = ci.filter(|&i| i >= 4) else { return error(out) };
    let color_range = RANGES[ci];
    let colors: Vec<i32> = ise_decode(&get, config_end, n_values as u32, &color_range).into_iter().map(|v| unquantize_color(v, &color_range)).collect();
    let mut endpoints: Vec<Endpoints16> = Vec::new();
    let mut ofs = 0usize;
    for &m in &cems {
        let k = 2 * ((m >> 2) + 1) as usize;
        let vals = &colors[ofs..ofs + k];
        ofs += k;
        if let Some(e) = decode_endpoints(m, vals) {
            // LDR endpoints as 16-bit values (sRGB: the 8-bit value in the high byte, 0x80 below).
            let x16 = |c: i32| if srgb { (c << 8) | 0x80 } else { c * 257 };
            endpoints.push(Endpoints16 { e0: e.0.map(x16), e1: e.1.map(x16), lns: [false; 4], error: false });
            continue;
        }
        let h = if hdr { decode_hdr_endpoints(m, vals) } else { None };
        if h.is_none() && hdr {
            return error(out);
        }
        // LDR profile (and sRGB): the texels of a partition with HDR endpoints are error texels, the others decode.
        endpoints.push(h.unwrap_or(Endpoints16 { e0: [0; 4], e1: [0; 4], lns: [false; 4], error: true }));
    }

    // Weights: stored bit-reversed from the top of the block.
    let rev = |s: i32, k: u32| -> u32 {
        let mut v = 0u32;
        for i in 0..k {
            v |= bits(b, o, 127 - (s + i as i32), 1) << i;
        }
        v
    };
    let wq: Vec<i32> = ise_decode(&rev, 0, n_weights, &bm.range).into_iter().map(|v| unquantize_weight(v, &bm.range)).collect();

    // Infill to the block footprint (fixed-point bilinear weight infill).
    let ds = (1024 + (bw as i32 >> 1)) / (bw as i32 - 1);
    let dt = (1024 + (bh as i32 >> 1)) / (bh as i32 - 1);
    let weight_at = |plane: i32, i: i32| if i < bm.w * bm.h { wq[(i * planes + plane) as usize] } else { 0 };
    let partition_index = get(13, 10);
    let small = n < 31;
    for t in 0..bh {
        for s in 0..bw {
            let (cs, ct) = (ds * s as i32, dt * t as i32);
            let gs = (cs * (bm.w - 1) + 32) >> 6;
            let gt = (ct * (bm.h - 1) + 32) >> 6;
            let (js, fs, jt, ft) = (gs >> 4, gs & 0xf, gt >> 4, gt & 0xf);
            let v0 = js + jt * bm.w;
            let w11 = (fs * ft + 8) >> 4;
            let (w10, w01, w00) = (ft - w11, fs - w11, 16 - fs - ft + w11);
            let mut tw = [0i32; 2];
            for plane in 0..planes {
                let p00 = weight_at(plane, v0);
                let p01 = if js + 1 < bm.w { weight_at(plane, v0 + 1) } else { 0 };
                let p10 = if jt + 1 < bm.h { weight_at(plane, v0 + bm.w) } else { 0 };
                let p11 = if js + 1 < bm.w && jt + 1 < bm.h { weight_at(plane, v0 + bm.w + 1) } else { 0 };
                tw[plane as usize] = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
            }
            let part = if partitions > 1 { select_partition(partition_index, s as u32, t as u32, 0, partitions, small) } else { 0 };
            let ep = &endpoints[part];
            let ti = (t * bw + s) * 4;
            if ep.error {
                let c: [u16; 4] = if srgb { [255, 0, 255, 255] } else { [65535, 0, 65535, 65535] };
                out[ti..ti + 4].copy_from_slice(&c);
                continue;
            }
            for c in 0..4 {
                let w = if bm.dual && c as i32 == ccs { tw[1] } else { tw[0] };
                let v = (ep.e0[c] * (64 - w) + ep.e1[c] * w + 32) / 64;
                out[ti + c] = if srgb {
                    (v >> 8) as u16
                } else if !hdr {
                    v as u16
                } else if ep.lns[c] {
                    lns_to_half(v as u32) as u16
                } else {
                    unorm16_to_half_hdr(v as u32) as u16
                };
            }
        }
    }
}

/// Decodes `bw` x `bh` x `depth` blocks (tightly packed, image after image) of footprint `fw` x `fh` into RGBA16F
/// texels (linear formats, little-endian bytes) or RGBA8 texels (sRGB formats), `bw * fw` texels per row.
#[allow(clippy::too_many_arguments)]
pub fn decode_astc_blocks(src: &[u8], bw: usize, bh: usize, depth: usize, fw: usize, fh: usize, srgb: bool, hdr: bool) -> Vec<u8> {
    let row_texels = bw * fw;
    let texels = row_texels * bh * fh * depth;
    let mut out = vec![0u8; texels * 4 * if srgb { 1 } else { 2 }];
    let mut block = vec![0u16; fw * fh * 4];
    for z in 0..depth {
        for by in 0..bh {
            for bx in 0..bw {
                decode_astc_block(src, ((z * bh + by) * bw + bx) * 16, fw, fh, srgb, &mut block, hdr);
                for y in 0..fh {
                    let t0 = (z * bh * fh + by * fh + y) * row_texels + bx * fw;
                    for x in 0..fw {
                        for c in 0..4 {
                            let v = u32::from(block[(y * fw + x) * 4 + c]);
                            let i = (t0 + x) * 4 + c;
                            if srgb {
                                out[i] = v as u8;
                            } else {
                                let h = (if hdr { v } else { unorm16_to_half_hdr(v) }) as u16;
                                out[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A void-extent block of constant UNORM16 color (r, g, b, a).
    fn void_extent(c: [u16; 4]) -> [u8; 16] {
        let mut b = [0u8; 16];
        // 0x1FC in bits 0-8, bit 9 = 0 (UNORM16), the extent fields all ones.
        b[0] = 0xfc;
        b[1] = 0x01;
        // bits 12..64: four 13-bit fields of ones
        for p in 12..64 {
            b[p / 8] |= 1 << (p % 8);
        }
        for (i, v) in c.iter().enumerate() {
            b[8 + i * 2..10 + i * 2].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn void_extent_constant_color() {
        let blk = void_extent([0xffff, 0x8000, 0, 0xffff]);
        let mut out = vec![0u16; 4 * 4 * 4];
        decode_astc_block(&blk, 0, 4, 4, false, &mut out, false);
        assert!(out.chunks(4).all(|p| p == [0xffff, 0x8000, 0, 0xffff]));
        // sRGB keeps the high byte
        let mut s = vec![0u16; 4 * 4 * 4];
        decode_astc_block(&blk, 0, 4, 4, true, &mut s, false);
        assert!(s.chunks(4).all(|p| p == [255, 128, 0, 255]));
        // HDR profile: UNORM16 values convert to half floats (1.0 = 0x3c00)
        let mut h = vec![0u16; 4 * 4 * 4];
        decode_astc_block(&blk, 0, 4, 4, false, &mut h, true);
        assert_eq!(&h[0..4], &[0x3c00, unorm16_to_half_hdr(0x8000) as u16, 0, 0x3c00]);
    }

    #[test]
    fn illegal_blocks_decode_to_the_error_color() {
        // The all-zero block has block mode 0 (reserved).
        let mut out = vec![0u16; 4 * 4 * 4];
        decode_astc_block(&[0u8; 16], 0, 4, 4, false, &mut out, false);
        assert!(out.chunks(4).all(|p| p == [65535, 0, 65535, 65535]));
        decode_astc_block(&[0u8; 16], 0, 4, 4, true, &mut out, false);
        assert!(out.chunks(4).all(|p| p == [255, 0, 255, 255]));
        decode_astc_block(&[0u8; 16], 0, 4, 4, false, &mut out, true);
        assert!(out.chunks(4).all(|p| p == [0xffff; 4]));
    }

    #[test]
    fn half_conversions() {
        assert_eq!(unorm16_to_half_hdr(0xffff), 0x3c00);
        assert_eq!(unorm16_to_half_hdr(0), 0);
        assert_eq!(unorm16_to_half_hdr(0x8000), 0x3800); // 0.5
        assert_eq!(lns_to_half(0xf800), 0x7bff, "clamped below infinity");
        assert_eq!(lns_to_half(0), 0);
    }

    #[test]
    fn decode_blocks_layout() {
        let blk = void_extent([0xffff, 0xffff, 0xffff, 0xffff]);
        let src: Vec<u8> = blk.iter().chain(blk.iter()).copied().collect();
        let out = decode_astc_blocks(&src, 2, 1, 1, 4, 4, false, false);
        assert_eq!(out.len(), 8 * 4 * 4 * 2);
        assert!(out.chunks(2).all(|h| h == 0x3c00u16.to_le_bytes()));
        let s = decode_astc_blocks(&src, 2, 1, 1, 4, 4, true, false);
        assert_eq!(s.len(), 8 * 4 * 4);
        assert!(s.iter().all(|v| *v == 255));
    }

    #[test]
    fn single_partition_ldr_block() {
        // Bits 0-10: block mode, 11-12: partitions - 1, 13-16: CEM, 17..: color values; weights fill the top.
        // Block mode with m & 3 != 0, (m >> 2) & 3 = 0: w = B + 4 (B = (m >> 7) & 3 = 0), h = A + 2 (A = (m >> 5) & 3 = 2):
        // 4x4 weights; the weight range r = bit4 | bit0 << 1 | bit1 << 2 = 4 (4 levels, 2 bits): 32 weight bits.
        let m: u32 = (1 << 1) | (2 << 5);
        let mut b = [0u8; 16];
        let put = |pos: usize, n: usize, v: u32, b: &mut [u8; 16]| {
            for i in 0..n {
                if (v >> i) & 1 != 0 {
                    b[(pos + i) / 8] |= 1 << ((pos + i) % 8);
                }
            }
        };
        put(0, 11, m, &mut b);
        put(13, 4, 8, &mut b); // CEM 8: RGB direct
        // Six 8-bit color values (the free bits fit the 256-level range): endpoints 0 and 255 per channel.
        for (i, v) in [0u32, 255, 0, 255, 0, 255].iter().enumerate() {
            put(17 + i * 8, 8, *v, &mut b);
        }
        // All weights 3 (unquantized 64): ones in the 32 bits at the top.
        for p in 96..128 {
            b[p / 8] |= 1 << (p % 8);
        }
        let mut out = vec![0u16; 16 * 4];
        decode_astc_block(&b, 0, 4, 4, false, &mut out, false);
        assert!(out.chunks(4).all(|p| p == [0xffff, 0xffff, 0xffff, 0xffff]), "{:?}", &out[..8]);
        // weights 0 select the first endpoint (black, alpha 255)
        for p in 96..128 {
            b[p / 8] &= !(1 << (p % 8));
        }
        decode_astc_block(&b, 0, 4, 4, false, &mut out, false);
        assert!(out.chunks(4).all(|p| p == [0, 0, 0, 0xffff]), "{:?}", &out[..8]);
    }
}
