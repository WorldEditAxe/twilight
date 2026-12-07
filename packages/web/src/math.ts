// @worldeditaxe/twilight-web/math: small column-major matrix and vector helpers (the layout OpenGL, GLSL and Vulkan's GLSL expect).
//
//   perspective(fovY, aspect, near, far, { zeroToOne?: boolean })  -> Mat4   (zeroToOne: Vulkan's 0..1 depth range)
//   lookAt(eye, target, up)                                          -> Mat4
//   mul(a, b)                                                        -> a * b
//   rotateX / rotateY / rotateZ(angle), translate(x, y, z), scale(x, y, z)
//   orbitEye(yaw, pitch, distance, target)                           -> Vec3 on a sphere around target
//   normalize, cross, sub, dot
//
// Everything returns new Float32Arrays / tuples: the demos make a handful of matrices per frame, so clarity beats pooling.

export type Mat4 = Float32Array;
export type Vec3 = [number, number, number];

export const identity = (): Mat4 => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** a * b (apply b first). */
export function mul(a: Mat4, b: Mat4): Mat4 {
	const out = new Float32Array(16);
	for (let c = 0; c < 4; c++)
		for (let r = 0; r < 4; r++)
			out[c * 4 + r] =
				a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
	return out;
}

/** Right-handed perspective. GL's clip depth is -1..1; `zeroToOne` gives Vulkan's 0..1 (and flips Y for Vulkan's clip space). */
export function perspective(
	fovY: number,
	aspect: number,
	near: number,
	far: number,
	{ zeroToOne = false } = {}
): Mat4 {
	const f = 1 / Math.tan(fovY / 2);
	const m = new Float32Array(16);
	m[0] = f / aspect;
	m[5] = zeroToOne ? -f : f;
	m[11] = -1;
	if (zeroToOne) {
		m[10] = far / (near - far);
		m[14] = (near * far) / (near - far);
	} else {
		m[10] = (far + near) / (near - far);
		m[14] = (2 * far * near) / (near - far);
	}
	return m;
}

/** Orthographic projection (GL depth -1..1). */
export function ortho(l: number, r: number, b: number, t: number, n: number, f: number): Mat4 {
	return new Float32Array([
		2 / (r - l), 0, 0, 0,
		0, 2 / (t - b), 0, 0,
		0, 0, -2 / (f - n), 0,
		-(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1
	]);
}

export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
	a[1] * b[2] - a[2] * b[1],
	a[2] * b[0] - a[0] * b[2],
	a[0] * b[1] - a[1] * b[0]
];
export function normalize(v: Vec3): Vec3 {
	const l = Math.hypot(v[0], v[1], v[2]) || 1;
	return [v[0] / l, v[1] / l, v[2] / l];
}

export function lookAt(eye: Vec3, target: Vec3, up: Vec3 = [0, 1, 0]): Mat4 {
	const z = normalize(sub(eye, target));
	const x = normalize(cross(up, z));
	const y = cross(z, x);
	return new Float32Array([
		x[0], y[0], z[0], 0,
		x[1], y[1], z[1], 0,
		x[2], y[2], z[2], 0,
		-dot(x, eye), -dot(y, eye), -dot(z, eye), 1
	]);
}

export function translate(x: number, y: number, z: number): Mat4 {
	const m = identity();
	m[12] = x;
	m[13] = y;
	m[14] = z;
	return m;
}

export function scale(x: number, y = x, z = x): Mat4 {
	const m = identity();
	m[0] = x;
	m[5] = y;
	m[10] = z;
	return m;
}

export function rotateX(a: number): Mat4 {
	const c = Math.cos(a), s = Math.sin(a);
	return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
}
export function rotateY(a: number): Mat4 {
	const c = Math.cos(a), s = Math.sin(a);
	return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}
export function rotateZ(a: number): Mat4 {
	const c = Math.cos(a), s = Math.sin(a);
	return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

/** A point on the sphere of `distance` around `target`: yaw turns around Y, pitch lifts towards +Y. */
export function orbitEye(yaw: number, pitch: number, distance: number, target: Vec3 = [0, 0, 0]): Vec3 {
	const cp = Math.cos(pitch);
	return [
		target[0] + distance * cp * Math.sin(yaw),
		target[1] + distance * Math.sin(pitch),
		target[2] + distance * cp * Math.cos(yaw)
	];
}

/** The inverse of a 4x4 matrix (for view rays from clip space). */
export function invert(m: Float32Array): Float32Array {
	const inv = new Float32Array(16);
	const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
	const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
	const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
	const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
	const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
	const det = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
	inv[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
	inv[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
	inv[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
	inv[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
	inv[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
	inv[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
	inv[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
	inv[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
	inv[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
	inv[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
	inv[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
	inv[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
	inv[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
	inv[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
	inv[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
	inv[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
	return inv;
}

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
export const mix = (a: number, b: number, t: number): number => a + (b - a) * t;

// -- more vector helpers, frustum planes, an orthographic projection by half-extents, half floats ----------------------

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
/** a * s for a vector (scale() is the matrix). */
export const scaleVec = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const smoothstep = (a: number, b: number, x: number): number => {
	const t = clamp((x - a) / (b - a), 0, 1);
	return t * t * (3 - 2 * t);
};
/** Two unit vectors perpendicular to unit `n` and to each other. */
export function basis(n: Vec3): [Vec3, Vec3] {
	const up: Vec3 = Math.abs(n[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0];
	const t = normalize(cross(up, n));
	return [t, cross(n, t)];
}

/** Symmetric orthographic projection by half-extents; `zeroToOne`: Vulkan's 0..1 depth (and its Y down). */
export function orthographic(halfWidth: number, halfHeight: number, near: number, far: number, { zeroToOne = false } = {}): Mat4 {
	const m = new Float32Array(16);
	m[0] = 1 / halfWidth;
	m[5] = (zeroToOne ? -1 : 1) / halfHeight;
	m[10] = zeroToOne ? 1 / (near - far) : 2 / (near - far);
	m[14] = zeroToOne ? near / (near - far) : (far + near) / (near - far);
	m[15] = 1;
	return m;
}

/** The six planes (a, b, c, d, normalized; inside where a x + b y + c z + d >= 0) of a view-projection matrix's frustum:
 *  left, right, bottom, top, near, far. `zeroToOne`: a 0..1 depth range (the near plane is z >= 0). */
export function frustumPlanes(vp: ArrayLike<number>, { zeroToOne = false } = {}): Float32Array {
	const out = new Float32Array(24);
	const row = (r: number) => [vp[r], vp[4 + r], vp[8 + r], vp[12 + r]];
	const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
	const planes = [
		r3.map((v, i) => v + r0[i]), r3.map((v, i) => v - r0[i]), r3.map((v, i) => v + r1[i]), r3.map((v, i) => v - r1[i]),
		zeroToOne ? r2 : r3.map((v, i) => v + r2[i]), r3.map((v, i) => v - r2[i]),
	];
	planes.forEach((p, i) => {
		const l = Math.hypot(p[0], p[1], p[2]) || 1;
		out.set(p.map((v) => v / l), i * 4);
	});
	return out;
}

/** The IEEE half-float bits of `value` (rounded to nearest). */
export function toHalf(value: number): number {
	const f = new Float32Array([value]);
	const x = new Uint32Array(f.buffer)[0];
	const sign = (x >> 16) & 0x8000, exp = ((x >> 23) & 0xff) - 127 + 15, mant = x & 0x7fffff;
	if (exp >= 31) return sign | 0x7c00 | (((x >> 23) & 0xff) === 0xff && mant ? 0x200 : 0);
	if (exp <= 0) return exp < -10 ? sign : sign | ((mant | 0x800000) >> (14 - exp)) + (((mant | 0x800000) >> (13 - exp)) & 1);
	return (sign | (exp << 10) | (mant >> 13)) + ((mant >> 12) & 1);
}
