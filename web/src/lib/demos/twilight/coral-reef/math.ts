// Vectors and column-major 4x4 matrices, as much as the reef needs. Clip space is Vulkan's: Y down, depth 0..1.

export type Vec3 = [number, number, number];
/** In double precision: products and inverses of projections lose too much in single (it shows as noise when a frame is
 * reprojected onto the last one); they become floats only when written to the GPU. */
export type Mat4 = Float64Array;

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => {
	const l = length(a) || 1;
	return [a[0] / l, a[1] / l, a[2] / l];
};
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
export const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));
export const smoothstep = (a: number, b: number, x: number): number => {
	const t = clamp((x - a) / (b - a), 0, 1);
	return t * t * (3 - 2 * t);
};

/** Some unit vector perpendicular to `n`, and the third of the frame. */
export function basis(n: Vec3): [Vec3, Vec3] {
	const helper: Vec3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
	const u = normalize(cross(helper, n));
	return [u, cross(n, u)];
}

/** a * b (b is applied first). */
export function mul(a: Mat4, b: Mat4): Mat4 {
	const out = new Float64Array(16);
	for (let c = 0; c < 4; c++)
		for (let r = 0; r < 4; r++)
			out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
	return out;
}

/** Right-handed perspective for Vulkan's clip space (Y down, depth 0 at `near`, 1 at `far`). */
export function perspective(fovY: number, aspect: number, near: number, far: number): Mat4 {
	const f = 1 / Math.tan(fovY / 2);
	const m = new Float64Array(16);
	m[0] = f / aspect;
	m[5] = -f;
	m[10] = far / (near - far);
	m[11] = -1;
	m[14] = (near * far) / (near - far);
	return m;
}

/** Right-handed orthographic projection for Vulkan's clip space. */
export function orthographic(halfWidth: number, halfHeight: number, near: number, far: number): Mat4 {
	const m = new Float64Array(16);
	m[0] = 1 / halfWidth;
	m[5] = -1 / halfHeight;
	m[10] = 1 / (near - far);
	m[14] = near / (near - far);
	m[15] = 1;
	return m;
}

export function lookAt(eye: Vec3, target: Vec3, up: Vec3): Mat4 {
	const f = normalize(sub(target, eye));
	const s = normalize(cross(f, up));
	const u = cross(s, f);
	return new Float64Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
}

/** The inverse of a general 4x4 matrix (cofactors). */
export function invert(m: Mat4): Mat4 {
	const o = new Float64Array(16);
	const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
	const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
	const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
	const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
	const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
	const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
	const d = det ? 1 / det : 0;
	o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * d;
	o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * d;
	o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * d;
	o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * d;
	o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * d;
	o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * d;
	o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * d;
	o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * d;
	o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * d;
	o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * d;
	o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * d;
	o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * d;
	o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * d;
	o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * d;
	o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * d;
	o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * d;
	return o;
}

/** The six planes (a, b, c, d: inside when ax + by + cz + d >= 0) of a view-projection matrix, normalized. */
export function frustumPlanes(vp: Mat4): Float32Array {
	const p = new Float32Array(24);
	const row = (i: number): [number, number, number, number] => [vp[i], vp[4 + i], vp[8 + i], vp[12 + i]];
	const w = row(3);
	const set = (n: number, r: [number, number, number, number], sign: number) => {
		const a = w[0] + sign * r[0], b = w[1] + sign * r[1], c = w[2] + sign * r[2], d = w[3] + sign * r[3];
		const l = Math.hypot(a, b, c) || 1;
		p.set([a / l, b / l, c / l, d / l], n * 4);
	};
	set(0, row(0), 1); set(1, row(0), -1); set(2, row(1), 1); set(3, row(1), -1);
	set(5, row(2), -1);
	// Near plane of a 0..1 depth range: z >= 0.
	const z = row(2), l = Math.hypot(z[0], z[1], z[2]) || 1;
	p.set([z[0] / l, z[1] / l, z[2] / l, z[3] / l], 16);
	return p;
}

/** 32-bit float to IEEE half float bits (for R16G16B16A16_SFLOAT textures). */
export function toHalf(value: number): number {
	halfF[0] = value;
	const x = halfU[0];
	const sign = (x >>> 16) & 0x8000;
	const exponent = ((x >>> 23) & 0xff) - 127 + 15;
	const mantissa = x & 0x7fffff;
	if (exponent <= 0) return exponent < -10 ? sign : sign | ((mantissa | 0x800000) >> (14 - exponent));
	if (exponent >= 31) return sign | 0x7c00;
	return sign | (exponent << 10) | (mantissa >> 13);
}
const halfF = new Float32Array(1);
const halfU = new Uint32Array(halfF.buffer);
