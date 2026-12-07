#version 450
// Marine snow: the specks of plankton and detritus that hang in all sea water, each a quad facing the camera. There
// is no buffer of particles: a speck's place is a function of its number and the time, in a box that follows the eye.
#include "common.glsl"

layout(location = 0) out vec2 vCorner;
layout(location = 1) out vec4 vLight;      // rgb: light of the speck, a: softness (out of focus when near)

const float BOX = 22.0;

void main() {
	int i = gl_InstanceIndex;
	vec2 corner = QUAD[gl_VertexIndex];
	vec3 seed = hash31(float(i) + 0.5);
	float t = TIME;
	// Sinking slowly, carried by the swell, stirred a little.
	vec3 drift = vec3(G.surge.x * 1.4, -0.035 * t * (0.4 + seed.y), G.surge.y * 1.4)
		+ 0.12 * vec3(sin(t * 0.31 + seed.x * 40.0), sin(t * 0.23 + seed.y * 40.0), cos(t * 0.27 + seed.z * 40.0));
	vec3 p = seed * BOX + drift;
	p = G.camera.xyz + (fract((p - G.camera.xyz) / BOX + 0.5) - 0.5) * BOX;
	float fade = smoothstep(0.02, 0.1, -p.y);          // none above the surface

	vec4 clip = G.viewProj * vec4(p, 1.0);
	float dist = clip.w;
	float size = mix(0.0025, 0.0085, seed.z * seed.z);
	// Specks close to the lens are far out of focus: big, soft and faint.
	float blur = clamp(0.2 / max(dist, 0.05) - 0.16, 0.0, 1.0);
	float radius = size + blur * 0.012 * dist;
	// Never thinner than a pixel and a half: dimmer instead.
	float minimum = 1.5 * dist * G.screen.w * 0.85;
	float shrink = min(1.0, radius / minimum);
	radius = max(radius, minimum);

	vec4 right = G.invViewProj * vec4(1.0, 0.0, 0.0, 0.0);
	vec3 rightDir = normalize(right.xyz);
	vec3 upDir = normalize(cross(rightDir, p - G.camera.xyz));
	vec3 world = p + (rightDir * corner.x + upDir * corner.y) * radius;

	vec3 rd = normalize(p - G.camera.xyz);
	vec3 light = sunAt(p.y) * (0.05 + 0.5 * henyey(dot(rd, G.sun.xyz), 0.6)) * vec3(0.9, 0.95, 1.0);
	float visible = fade * shrink * shrink * (size * size) / (radius * radius) * 70.0 * smoothstep(BOX * 0.5, BOX * 0.3, dist) * smoothstep(0.08, 0.3, dist);
	vLight = vec4(light * transmittance(dist) * min(visible, 1.0), blur);
	vCorner = corner;
	gl_Position = G.viewProj * vec4(world, 1.0);
}
