#version 450
// Caustics, the way light makes them. A fine grid stands for the sea's surface. Each vertex is a ray of sunlight: it
// enters the water at its grid point, is bent by the slope of the waves there, and lands on the seabed somewhere else.
// The vertex shader moves the vertex to where its ray lands; the grid, drawn additively, piles up where rays converge.
// How bright a ray's footprint is follows from how the mapping stretches area: 1 / |det(I + D H)|, D the depth and H the
// waves' curvature. Where the determinant passes through zero the sheet of light folds over itself: a caustic.
//
// No vertex buffer: the grid is made from gl_VertexIndex. It covers a little more than the tile, since rays cross its
// edges both ways; the waves tile, so the picture does.
#include "common.glsl"
#include "waves.glsl"

layout(push_constant) uniform Push {
	float cells;      // the grid has cells x cells quads
	float depth;      // how far the rays travel, in units where the waves' curvature is of order 1
	float count;      // how many of the waves to use (the long ones come first)
	float speed;
} P;

layout(location = 0) out float vLight;

void main() {
	int quad = gl_VertexIndex / 6;
	int n = int(P.cells);
	vec2 corner = QUAD[gl_VertexIndex % 6] * 0.5 + 0.5;
	vec2 uv = (vec2(float(quad % n), float(quad / n)) + corner) / P.cells * 1.5 - 0.25;
	vec2 slope;
	vec3 curve;
	waves(uv, TIME * P.speed, int(P.count), slope, curve);
	vec2 landed = uv + P.depth * slope;
	float det = (1.0 + P.depth * curve.x) * (1.0 + P.depth * curve.z) - P.depth * P.depth * curve.y * curve.y;
	vLight = 1.0 / (abs(det) + 0.045);
	gl_Position = vec4(landed * 2.0 - 1.0, 0.0, 1.0);
}
