//! JavaScript number semantics the TS translator relies on: `Number.prototype.toString`, `toFixed`,
//! `toExponential`, `Number(string)`, `parseInt`, `parseFloat`, `Math.fround` and the int32 / uint32 coercions.
//! WGSL literals and diagnostics must be spelled exactly as the TS code spells them (`${x}`).

/// `String(x)` / `${x}` for a JS number.
pub fn fmt(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x == 0.0 {
        return "0".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    // From 1e-6 up to (not including) 1e21 Number::toString lays the shortest round-trip digits out without an exponent,
    // which is what `{}` prints for them.
    if (1e-6..1e21).contains(&x.abs()) {
        return format!("{x}");
    }
    fmt_general(x)
}

/// [`fmt`] for a finite non-zero `x`, from the shortest digits and Number::toString's layout of them.
fn fmt_general(x: f64) -> String {
    let neg = x < 0.0;
    let (digits, n) = shortest_digits(x.abs());
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    s.push_str(&layout(&digits, n));
    s
}

/// Shortest round-trip decimal digits `d1..dk` and exponent `n` with value = 0.d1..dk * 10^n.
fn shortest_digits(x: f64) -> (String, i32) {
    let e = format!("{x:e}"); // "1.2345e-7", shortest round trip
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let digits = digits.trim_end_matches('0').to_string();
    let digits = if digits.is_empty() { "0".to_string() } else { digits };
    (digits, exp + 1)
}

/// Number::toString layout of digits with decimal exponent n (ECMA-262 Number::toString steps 6-10).
fn layout(digits: &str, n: i32) -> String {
    let k = digits.len() as i32;
    if k <= n && n <= 21 {
        let mut s = digits.to_string();
        s.extend(std::iter::repeat_n('0', (n - k) as usize));
        s
    } else if 0 < n && n <= 21 {
        format!("{}.{}", &digits[..n as usize], &digits[n as usize..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{}", "0".repeat((-n) as usize), digits)
    } else {
        let e = n - 1;
        let sign = if e < 0 { '-' } else { '+' };
        if k == 1 {
            format!("{digits}e{sign}{}", e.abs())
        } else {
            format!("{}.{}e{sign}{}", &digits[..1], &digits[1..], e.abs())
        }
    }
}

/// Exact decimal expansion of a finite non-negative double: (integer digits, fraction digits), no trailing zeros
/// in the fraction.
fn exact_decimal(x: f64) -> (String, String) {
    let s = format!("{x:.1100}");
    let (i, f) = s.split_once('.').unwrap();
    (i.to_string(), f.trim_end_matches('0').to_string())
}

/// Adds one unit in the last place of a decimal digit string; returns the string and whether it grew a digit.
fn increment(d: &str) -> (String, bool) {
    let mut b: Vec<u8> = d.bytes().collect();
    let mut i = b.len();
    loop {
        if i == 0 {
            b.insert(0, b'1');
            return (String::from_utf8(b).unwrap(), true);
        }
        i -= 1;
        if b[i] == b'9' {
            b[i] = b'0';
        } else {
            b[i] += 1;
            return (String::from_utf8(b).unwrap(), false);
        }
    }
}

/// `x.toFixed(f)` (round half up on the exact value, as ECMA-262 specifies).
pub fn to_fixed(x: f64, f: usize) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.abs() >= 1e21 || x.is_infinite() {
        return fmt(x);
    }
    let neg = x < 0.0;
    let (ip, fp) = exact_decimal(x.abs());
    let mut digits = format!("{ip}{fp:0<f$}", f = f.max(fp.len()));
    let keep = ip.len() + f;
    let round_up = digits.as_bytes().get(keep).is_some_and(|&c| c >= b'5');
    digits.truncate(keep);
    let mut int_len = ip.len();
    if round_up {
        let (d, grew) = increment(&digits);
        digits = d;
        if grew {
            int_len += 1;
        }
    }
    let (i, fr) = digits.split_at(int_len);
    let i = i.trim_start_matches('0');
    let i = if i.is_empty() { "0" } else { i };
    let mut s = String::new();
    // JS: (-0.0001).toFixed(2) is "-0.00"; (-0).toFixed(2) is "0.00".
    if neg && x != 0.0 {
        s.push('-');
    }
    s.push_str(i);
    if f > 0 {
        s.push('.');
        s.push_str(fr);
    }
    s
}

/// `x.toExponential(f)`.
pub fn to_exponential(x: f64, f: usize) -> String {
    if !x.is_finite() {
        return fmt(x);
    }
    let neg = x < 0.0;
    let (mut digits, mut e) = if x == 0.0 {
        ("0".repeat(f + 1), 0)
    } else {
        let (ip, fp) = exact_decimal(x.abs());
        let all = format!("{ip}{fp}");
        let lead = all.bytes().position(|c| c != b'0').unwrap();
        let e = ip.len() as i32 - 1 - lead as i32;
        let sig = &all[lead..];
        let mut d = format!("{sig:0<w$}", w = f + 1);
        let round_up = d.as_bytes().get(f + 1).is_some_and(|&c| c >= b'5');
        d.truncate(f + 1);
        let mut e = e;
        if round_up {
            let (n, grew) = increment(&d);
            d = n;
            if grew {
                d.truncate(f + 1);
                e += 1;
            }
        }
        (d, e)
    };
    if digits.is_empty() {
        digits.push('0');
    }
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    s.push_str(&digits[..1]);
    if f > 0 {
        s.push('.');
        s.push_str(&digits[1..]);
    }
    let sign = if e < 0 { '-' } else { '+' };
    if e < 0 {
        e = -e;
    }
    s.push_str(&format!("e{sign}{e}"));
    s
}

/// `Math.fround(x)`.
pub fn fround(x: f64) -> f64 {
    x as f32 as f64
}

/// ECMA-262 ToInt32 (`x | 0`).
pub fn to_int32(x: f64) -> i32 {
    to_uint32(x) as i32
}

/// ECMA-262 ToUint32 (`x >>> 0`).
pub fn to_uint32(x: f64) -> u32 {
    if !x.is_finite() {
        return 0;
    }
    let t = x.trunc();
    let m = t.rem_euclid(4294967296.0);
    m as u32
}

fn is_js_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{a0}' | '\u{feff}' | '\u{2028}' | '\u{2029}') || c.is_whitespace()
}

/// `Number(s)` for a string (StringToNumber): NaN when the whole trimmed string is not a numeric literal.
pub fn number(s: &str) -> f64 {
    let t = s.trim_matches(is_js_space);
    if t.is_empty() {
        return 0.0;
    }
    for (p, radix) in [("0x", 16), ("0X", 16), ("0o", 8), ("0O", 8), ("0b", 2), ("0B", 2)] {
        if let Some(r) = t.strip_prefix(p) {
            if r.is_empty() || !r.chars().all(|c| c.is_digit(radix)) {
                return f64::NAN;
            }
            let ds: Vec<u32> = r.chars().filter_map(|c| c.to_digit(radix)).collect();
            return digits_to_f64(&ds, radix);
        }
    }
    let (sign, body) = match t.as_bytes()[0] {
        b'+' => (1.0, &t[1..]),
        b'-' => (-1.0, &t[1..]),
        _ => (1.0, t),
    };
    if body == "Infinity" {
        return sign * f64::INFINITY;
    }
    if decimal_prefix_len(body) != body.len() || body.is_empty() {
        return f64::NAN;
    }
    sign * body.parse::<f64>().unwrap_or(f64::NAN)
}

/// Length of the longest prefix of `s` that is a StrUnsignedDecimalLiteral (without Infinity).
fn decimal_prefix_len(s: &str) -> usize {
    let b = s.as_bytes();
    let mut i = 0;
    let mut digits = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < b.len() && b[i] == b'.' {
        let mut j = i + 1;
        let mut fd = 0;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
            fd += 1;
        }
        if digits + fd > 0 {
            i = j;
            digits += fd;
        }
    }
    if digits == 0 {
        return 0;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let st = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > st {
            i = j;
        }
    }
    i
}

/// `parseFloat(s)`.
pub fn parse_float(s: &str) -> f64 {
    let t = s.trim_start_matches(is_js_space);
    let (sign, body) = match t.as_bytes().first() {
        Some(b'+') => (1.0, &t[1..]),
        Some(b'-') => (-1.0, &t[1..]),
        _ => (1.0, t),
    };
    if body.starts_with("Infinity") {
        return sign * f64::INFINITY;
    }
    let n = decimal_prefix_len(body);
    if n == 0 {
        return f64::NAN;
    }
    sign * body[..n].parse::<f64>().unwrap_or(f64::NAN)
}

/// `parseInt(s, radix)` (radix 0: 10, or 16 with a 0x prefix).
pub fn parse_int(s: &str, radix: u32) -> f64 {
    let t = s.trim_start_matches(is_js_space);
    let (sign, mut body) = match t.as_bytes().first() {
        Some(b'+') => (1.0, &t[1..]),
        Some(b'-') => (-1.0, &t[1..]),
        _ => (1.0, t),
    };
    let mut radix = radix;
    if radix == 0 || radix == 16 {
        if let Some(r) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            body = r;
            radix = 16;
        }
    }
    if radix == 0 {
        radix = 10;
    }
    if !(2..=36).contains(&radix) {
        return f64::NAN;
    }
    let digits: Vec<u32> = body.chars().map_while(|c| c.to_digit(radix)).collect();
    if digits.is_empty() {
        return f64::NAN;
    }
    sign * digits_to_f64(&digits, radix)
}

/// The value of a digit string, correctly rounded (V8: decimal as strtod, power-of-two radices exactly; other radices
/// accumulate, like the spec's implementation-approximated case).
fn digits_to_f64(digits: &[u32], radix: u32) -> f64 {
    if radix == 10 {
        let s: String = digits.iter().map(|d| char::from_digit(*d, 10).unwrap_or('0')).collect();
        return s.parse::<f64>().unwrap_or(f64::NAN);
    }
    if radix.is_power_of_two() {
        let bits_per = radix.trailing_zeros();
        let mut bits: Vec<bool> = Vec::with_capacity(digits.len() * bits_per as usize);
        for d in digits {
            for k in (0..bits_per).rev() {
                bits.push((d >> k) & 1 == 1);
            }
        }
        let first = bits.iter().position(|b| *b).unwrap_or(bits.len());
        let bits = &bits[first..];
        if bits.len() <= 53 {
            return bits.iter().fold(0.0, |a, b| a * 2.0 + *b as u8 as f64);
        }
        let mut mant = bits[..53].iter().fold(0u64, |a, b| a * 2 + *b as u64);
        let rest = &bits[53..];
        let half = rest[0];
        let sticky = rest[1..].iter().any(|b| *b);
        if half && (sticky || mant & 1 == 1) {
            mant += 1;
        }
        return mant as f64 * 2f64.powi(rest.len() as i32);
    }
    digits.iter().fold(0.0, |a, d| a * radix as f64 + *d as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_string() {
        let cases: &[(f64, &str)] = &[
            (0.0, "0"),
            (-0.0, "0"),
            (1.0, "1"),
            (-1.5, "-1.5"),
            (0.1, "0.1"),
            (1e21, "1e+21"),
            (1e20, "100000000000000000000"),
            (123456789012345680000.0, "123456789012345680000"),
            (1e-7, "1e-7"),
            (1.5e-7, "1.5e-7"),
            (0.000001, "0.000001"),
            (3.4028234663852886e38, "3.4028234663852886e+38"),
            (f32::MIN_POSITIVE as f64, "1.1754943508222875e-38"),
            (0.30000001192092896, "0.30000001192092896"),
            (4294967295.0, "4294967295"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
        ];
        for (x, s) in cases {
            assert_eq!(fmt(*x), *s, "{x:e}");
        }
    }

    #[test]
    fn fixed_and_exponential() {
        assert_eq!(to_fixed(2.5, 0), "3");
        assert_eq!(to_fixed(1.005, 2), "1.00");
        assert_eq!(to_fixed(0.5, 0), "1");
        assert_eq!(to_fixed(-1.25, 1), "-1.3");
        assert_eq!(to_fixed(123.456, 1), "123.5");
        assert_eq!(to_fixed(0.0, 3), "0.000");
        assert_eq!(to_fixed(9.99, 1), "10.0");
        assert_eq!(to_exponential(123456.0, 2), "1.23e+5");
        assert_eq!(to_exponential(0.00015, 1), "1.5e-4");
        assert_eq!(to_exponential(9.99, 1), "1.0e+1");
        assert_eq!(to_exponential(0.0, 2), "0.00e+0");
    }

    #[test]
    fn the_plain_layout_is_the_general_one() {
        // `fmt` prints values from 1e-6 to 1e21 with `{}`; the digits and layout of Number::toString give the same.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut cases: Vec<f64> = vec![1e-6, 9.999999999999999e-7, 1.0000000000000002e-6, 1e21, 9.999999999999999e20, 1e20, 123456789012345680000.0, 0.1, 0.5, 1.0, 37.0, 256.0, 1e15, 4503599627370497.0, 9007199254740993.0];
        for e in -8..24 {
            let p = 10f64.powi(e);
            cases.extend([p, p * 1.5, p * 9.999999, p.next_up(), p.next_down()]);
        }
        for _ in 0..20000 {
            let r = next();
            cases.push(f64::from_bits(r));
            cases.push(f32::from_bits(r as u32) as f64);
            cases.push((r % 100000) as f64 / 64.0);
            cases.push((r >> 11) as f64 / (1u64 << 53) as f64 * 10f64.powi((r % 28) as i32 - 6));
        }
        for x in cases {
            if x.is_finite() && x != 0.0 {
                assert_eq!(fmt(x), fmt_general(x), "{x:e}");
                assert_eq!(fmt(-x), fmt_general(-x), "{x:e}");
            }
        }
    }

    #[test]
    fn parsing() {
        assert_eq!(number(" 12 "), 12.0);
        assert!(number("12a").is_nan());
        assert_eq!(number("0x1F"), 31.0);
        assert_eq!(number(""), 0.0);
        assert_eq!(number(".5"), 0.5);
        assert!(number(".").is_nan());
        assert_eq!(parse_int("42px", 10), 42.0);
        assert_eq!(parse_int("0x10", 0), 16.0);
        assert_eq!(parse_float("1.5e3x"), 1500.0);
        assert_eq!(to_int32(4294967295.0), -1);
        assert_eq!(to_uint32(-1.0), 4294967295);
    }
}
