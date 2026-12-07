// The sea's surface as the caustics see it: a sum of sine waves whose wave vectors are whole numbers of turns across
// a tile, so that everything computed from them tiles. Sines have exact slopes and curvatures.

const int WAVES = 20;
// (kx, ky): turns across the tile; how strongly the wave curves the surface; angular speed (faster for short waves,
// as on deep water).
const vec4 WAVE[WAVES] = vec4[](
	vec4(2.0, 0.0, 0.45, 1.20), vec4(-2.0, 1.0, 0.45, 1.27), vec4(1.0, -3.0, 1.00, 1.51), vec4(1.0, 3.0, 1.00, 1.51),
	vec4(-4.0, -2.0, 1.00, 1.80), vec4(5.0, -1.0, 1.00, 1.92), vec4(-3.0, 5.0, 1.00, 2.05), vec4(-1.0, -6.0, 1.00, 2.10),
	vec4(5.0, 4.0, 1.00, 2.15), vec4(-7.0, 1.0, 1.00, 2.26), vec4(5.0, -6.0, 1.00, 2.38), vec4(0.0, 8.0, 1.00, 2.40),
	vec4(-6.0, -7.0, 0.95, 2.58), vec4(10.0, 1.0, 0.90, 2.69), vec4(-8.0, 6.0, 0.85, 2.69), vec4(2.0, -11.0, 0.80, 2.84),
	vec4(6.0, 10.0, 0.75, 2.90), vec4(-12.0, -3.0, 0.70, 2.99), vec4(11.0, -6.0, 0.65, 3.01), vec4(-5.0, 13.0, 0.60, 3.17));

/** The slope of the first `count` waves at p (in tiles), and their curvature: the Hessian's three distinct entries. */
void waves(vec2 p, float t, int count, out vec2 slope, out vec3 curve) {
	slope = vec2(0.0);
	curve = vec3(0.0);
	for (int i = 0; i < count; i++) {
		vec2 k = WAVE[i].xy * 2.0 * PI;
		float a = WAVE[i].z / dot(k, k);
		float theta = dot(k, p) + t * WAVE[i].w + float(i) * 1.7;
		slope += a * k * cos(theta);
		curve -= a * sin(theta) * vec3(k.x * k.x, k.x * k.y, k.y * k.y);
	}
}
