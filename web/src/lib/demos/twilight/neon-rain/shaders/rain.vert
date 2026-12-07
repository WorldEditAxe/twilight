#version 450
// Rain: every drop is an instance of one quad, and has no memory. Its place comes from its number: a column of a box
// that travels with the camera, falling and wrapping around. The quad is the streak a drop leaves in one exposure.
// The first drops of the draw are splashes instead: a small crown where a drop hits the ground.
#include "common.glsl"

layout(set = 1, binding = 1) uniform sampler3D uFog;

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vColor;
layout(location = 2) out float vKind;

const vec3 BOX = vec3(18.0, 14.0, 18.0);
const vec3 WIND = vec3(0.9, -9.5, 0.35);

void main() {
	int corner = gl_VertexIndex;
	vec2 c = vec2(corner == 0 || corner == 3 || corner == 5 ? -1.0 : 1.0, corner <= 1 || corner == 3 ? -1.0 : 1.0);
	float id = float(gl_InstanceIndex), time = G.camPos.w;
	vec3 h = hash31(id * 1.731 + 3.0);
	vec3 eye = G.camPos.xyz;
	bool splash = gl_InstanceIndex < int(G.quality.w);
	vec3 p, along, across;
	float alpha;
	if (splash) {
		// A splash lives a fifth of a second, then happens again somewhere else.
		float life = time * 4.5 + h.z * 9.0, age = fract(life);
		vec2 where = hash22(vec2(id, floor(life))) ;
		vec2 xz = eye.xz + (fract(where - eye.xz / 14.0 + 0.5) - 0.5) * 14.0 * 0.0 + (fract((where * 14.0 - eye.xz) / 14.0 + 0.5) - 0.5) * 14.0;
		p = vec3(xz.x, 0.0, xz.y);
		// The first of them belong to whatever just hit a puddle: a ring of drops thrown outwards.
		vec4 burst = G.bursts[gl_InstanceIndex & 3];
		float since = time - burst.w;
		if (gl_InstanceIndex < 96 && since >= 0.0 && since < 0.45) {
			float angle = h.x * 6.2832, reach = (0.12 + 0.5 * h.y) * sqrt(since / 0.45);
			p = burst.xyz + vec3(cos(angle), 0.0, sin(angle)) * reach;
			p.y += max(0.0, (1.6 + 2.0 * h.z) * since - 9.0 * since * since);
			age = since / 0.45;
		}
		across = normalize(cross(vec3(0.0, 1.0, 0.0), p - eye));
		along = vec3(0.0, 1.0, 0.0);
		float size = 0.035 + 0.05 * age;
		p += across * c.x * size * 1.3 + along * (c.y * 0.5 + 0.5) * size * (1.2 - age);
		alpha = (1.0 - age) * 0.5;
		vKind = 1.0 + age;
	} else {
		float speed = 0.85 + 0.3 * h.y;
		vec3 base = vec3(h.x, fract(h.z + hash11(id * 0.37)), hash11(id * 2.11)) * BOX + WIND * (time * speed);
		// Wrap into the box around the camera (a little ahead of it: drops behind the lens are wasted).
		vec3 centre = eye + G.camDir.xyz * vec3(5.0, 0.0, 5.0) + vec3(0.0, 2.5, 0.0);
		p = centre + (fract((base - centre) / BOX + 0.5) - 0.5) * BOX;
		along = normalize(WIND);
		vec3 toEye = normalize(eye - p);
		across = normalize(cross(along, toEye));
		float distance_ = length(eye - p);
		// Never thinner than a pixel: a thinner streak would flicker; it gets fainter instead.
		float pixel = distance_ * G.camDir.w * 2.0 * G.screen.w;
		float width = max(0.0025, pixel * 0.7), coverage = 0.0025 / width;
		p += across * c.x * width + along * c.y * (0.10 + 0.07 * h.y) * speed;
		alpha = 0.3 * coverage * smoothstep(0.6, 2.5, distance_) * step(0.0, p.y);
		vKind = 0.0;
	}
	if (indoors(p + vec3(0.0, 0.3, 0.0))) alpha = 0.0;
	// A drop is a lens: it shows the light around it.
	vec3 q = (p - G.fogMin.xyz) * G.fogInvSize.xyz;
	vec3 light = textureLod(uFog, clamp(q, vec3(0.01), vec3(0.99)), 0.0).rgb;
	vColor = vec4(light * 0.02 * G.dayAmbient.w + G.fogAmbient.rgb * 0.002 + G.dayAmbient.rgb * 0.05, alpha * G.params.y);
	vUv = c;
	gl_Position = G.viewProj * vec4(p, 1.0);
}
