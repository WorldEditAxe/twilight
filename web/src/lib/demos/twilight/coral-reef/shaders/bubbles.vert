#version 450
// Streams of bubbles from the seabed. Like the snow, a bubble's place is a function of its number and the time: where
// its vent is, when it left, how far it has risen. They wobble, drift with the swell, and grow as the pressure drops.
#include "common.glsl"

layout(set = 0, binding = 4) uniform sampler2D uTerrain;

layout(location = 0) out vec2 vCorner;
layout(location = 1) out vec4 vLight;      // rgb: the light a bubble mirrors, a: opacity
layout(location = 2) out vec3 vUp;         // the world's up in the quad's frame, for the highlight

const float VENTS = 14.0;
const float EXTENT = 56.0;

void main() {
	int i = gl_InstanceIndex;
	vec2 corner = QUAD[gl_VertexIndex];
	float vent = mod(float(i), VENTS);
	vec3 vs = hash31(vent * 13.7 + 3.0);
	vec3 seed = hash31(float(i) * 1.618 + 11.0);
	// Vents in the lagoon and on the reef's flanks around it.
	float angle = vs.x * 2.0 * PI, ring = 5.0 + 11.0 * vs.y;
	vec2 base = vec2(cos(angle), sin(angle)) * ring;
	float ground = textureLod(uTerrain, base / (2.0 * EXTENT) + 0.5, 0.0).r;

	// A vent breathes: a burst every so often, then quiet.
	float period = 7.0 + 9.0 * vs.z;
	// The bubbles of a burst leave within its first third.
	float age = mod(TIME + vs.x * 50.0 - seed.x * 0.33 * period, period);
	float speed = 0.55 + 0.5 * seed.y;                             // bigger bubbles rise faster
	float rise = age * speed + 0.3 * age * age * 0.05;
	vec3 p = vec3(base.x, ground + rise, base.y);
	float spread = 0.03 + 0.07 * sqrt(max(rise, 0.0));
	p.xz += spread * vec2(sin(age * 5.0 * seed.z + seed.x * 30.0), cos(age * 4.3 * seed.y + seed.z * 30.0)) + (seed.xz - 0.5) * 0.12;
	p.xz += G.surge.xy * 1.2;
	float radius = (0.004 + 0.011 * seed.y * seed.y) * (1.0 + 0.5 * clamp(rise / 9.0, 0.0, 1.0));
	float visible = smoothstep(-0.05, -0.4, p.y) * smoothstep(0.0, 0.15, age);

	vec4 clip = G.viewProj * vec4(p, 1.0);
	float dist = clip.w;
	float minimum = 1.2 * dist * G.screen.w * 0.85;
	float shrink = min(1.0, radius / minimum);
	radius = max(radius, minimum);
	vec3 rightDir = normalize((G.invViewProj * vec4(1.0, 0.0, 0.0, 0.0)).xyz);
	vec3 upDir = normalize(cross(rightDir, p - G.camera.xyz));
	vec3 world = p + (rightDir * corner.x + upDir * corner.y * 0.86) * radius;

	vec3 light = sunAt(p.y) * vec3(0.7, 0.85, 0.9) * 0.9;
	vLight = vec4(light * transmittance(dist), visible * shrink * smoothstep(40.0, 25.0, dist));
	vCorner = corner;
	vUp = vec3(dot(vec3(0.0, 1.0, 0.0), rightDir), dot(vec3(0.0, 1.0, 0.0), upDir), 0.0);
	gl_Position = visible > 0.0 ? G.viewProj * vec4(world, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
}
