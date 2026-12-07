//! ASTC partition selection (the hash of the partition seed).

pub(super) fn hash52(mut p: u32) -> u32 {
    p ^= p >> 15;
    p = p.wrapping_mul(0xeede0891);
    p ^= p >> 5;
    p = p.wrapping_add(p << 16);
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    p
}

pub(super) fn select_partition(seed: u32, mut x: u32, mut y: u32, mut z: u32, count: u32, small: bool) -> usize {
    if small {
        x <<= 1;
        y <<= 1;
        z <<= 1;
    }
    let seed = seed + (count - 1) * 1024;
    let rnum = hash52(seed);
    let s: [u32; 12] = [
        rnum & 0xf,
        (rnum >> 4) & 0xf,
        (rnum >> 8) & 0xf,
        (rnum >> 12) & 0xf,
        (rnum >> 16) & 0xf,
        (rnum >> 20) & 0xf,
        (rnum >> 24) & 0xf,
        (rnum >> 28) & 0xf,
        (rnum >> 18) & 0xf,
        (rnum >> 22) & 0xf,
        (rnum >> 26) & 0xf,
        rnum.rotate_left(2) & 0xf,
    ]
    .map(|v| v * v);
    let (sh1, sh2) = if seed & 1 != 0 {
        (if seed & 2 != 0 { 4 } else { 5 }, if count == 3 { 6 } else { 5 })
    } else {
        (if count == 3 { 6 } else { 5 }, if seed & 2 != 0 { 4 } else { 5 })
    };
    let sh3 = if seed & 0x10 != 0 { sh1 } else { sh2 };
    let (s1, s2, s3, s4, s5, s6, s7, s8) = (s[0] >> sh1, s[1] >> sh2, s[2] >> sh1, s[3] >> sh2, s[4] >> sh1, s[5] >> sh2, s[6] >> sh1, s[7] >> sh2);
    let (s9, s10, s11, s12) = (s[8] >> sh3, s[9] >> sh3, s[10] >> sh3, s[11] >> sh3);
    let a = (s1 * x + s2 * y + s11 * z + (rnum >> 14)) & 0x3f;
    let b = (s3 * x + s4 * y + s12 * z + (rnum >> 10)) & 0x3f;
    let mut c = (s5 * x + s6 * y + s9 * z + (rnum >> 6)) & 0x3f;
    let mut d = (s7 * x + s8 * y + s10 * z + (rnum >> 2)) & 0x3f;
    if count < 4 {
        d = 0;
    }
    if count < 3 {
        c = 0;
    }
    if a >= b && a >= c && a >= d {
        0
    } else if b >= c && b >= d {
        1
    } else if c >= d {
        2
    } else {
        3
    }
}
