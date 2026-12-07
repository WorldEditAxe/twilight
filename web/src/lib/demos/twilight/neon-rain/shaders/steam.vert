#version 450
// Steam from the vents and the manholes: a few dozen soft sprites per vent, each rising, spreading and thinning out.
#include "common.glsl"

layout(set = 1, binding = 1) uniform sampler3D uFog;

layout(location = 0) in vec4 iVent;      // xyz: the vent, w: this puff's number

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vColor;
layout(location = 2) out vec3 vSeed;     // xy: noise offset, z: view depth

void main() {
	int corner = gl_VertexIndex;
	vec2 c = vec2(corner == 0 || corner == 3 || corner == 5 ? -1.0 : 1.0, corner <= 1 || corner == 3 ? -1.0 : 1.0);
	float time = G.camPos.w;
	vec3 h = hash31(iVent.w * 7.31 + iVent.x);
	float age = fract(time * (0.07 + 0.04 * h.x) + h.y);
	float rise = age * (2.6 + 2.2 * h.z);
	vec3 p = iVent.xyz + vec3(0.0, rise, 0.0);
	// The wind leans it; it wanders as it rises.
	p.xz += vec2(0.5, 0.2) * rise * rise * 0.12 + vec2(sin(time * 0.6 + h.x * 20.0 + rise), cos(time * 0.5 + h.y * 20.0 + rise * 1.3)) * 0.14 * rise;
	float size = 0.22 + rise * 0.42;
	p += (G.camRight.xyz * c.x + G.camUp.xyz * c.y) * size;
	vec3 q = (iVent.xyz + vec3(0.0, rise, 0.0) - G.fogMin.xyz) * G.fogInvSize.xyz;
	vec3 light = textureLod(uFog, clamp(q, vec3(0.01), vec3(0.99)), 0.0).rgb;
	float alpha = smoothstep(0.0, 0.08, age) * sq(1.0 - age) * 0.5;
	vColor = vec4(light * 0.02 * G.dayAmbient.w + G.fogAmbient.rgb * 0.004 + G.dayAmbient.rgb * 0.12, alpha);
	vUv = c;
	gl_Position = G.viewProj * vec4(p, 1.0);
	vSeed = vec3(h.xy * 7.0 + vec2(0.0, -time * 0.05), gl_Position.w);
}
