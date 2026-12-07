#version 450
// A fish mesh, drawn once for each fish in a list the compute shader made (fish.comp): the instance looks up which
// fish it is, reads its position and velocity, turns to face where it swims, banks into its turns, and bends in a wave
// that runs from head to tail.
#include "common.glsl"
#include "fish.glsl"

layout(location = 0) in vec3 aPosition;    // +x: snout, -x: tail, y: up; length 1
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aParams;      // x: 0 snout .. 1 tail, y: 0 belly .. 1 back, z: part (fish.ts), w: shade or ray

layout(set = 0, binding = 5) readonly buffer Fishes { Fish fish[]; };
layout(set = 0, binding = 8) readonly buffer Lists { uint lists[]; };

layout(push_constant) uniform Push {
	float list;       // which list this draw goes through
} P;

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec4 vParams;
layout(location = 3) out vec3 vForward;
layout(location = 4) flat out vec4 vKind;  // x: school, yzw: three random numbers of this fish
layout(location = 5) out vec3 vUp;
layout(location = 6) out vec3 vLocal;

void main() {
	uint count = uint(G.counts.x);
	uint index = lists[uint(P.list) * count + uint(gl_InstanceIndex)];
	Fish me = fish[index];
	uint school = schoolOf(index, count);
	float size = sizeOf(index, count);
	vec3 forward = normalize(me.velocity.xyz + vec3(1e-4, 0.0, 0.0));
	vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
	vec3 up = cross(right, forward);
	// Banked into the turn.
	float bank = me.velocity.w;
	vec3 r2 = right * cos(bank) + up * sin(bank);
	up = up * cos(bank) - right * sin(bank);
	right = r2;

	// No two of a kind alike: deeper or slimmer, longer or shorter in the fin, a little crooked.
	vec3 traits = traitsOf(index);
	float depth = 0.93 + 0.14 * traits.x, width = 0.9 + 0.2 * traits.y;
	vec3 local = aPosition * vec3(1.0, depth, width);
	vec3 normal = normalize(aNormal * vec3(1.0, 1.0 / depth, 1.0 / width));
	float part = floor(aParams.z + 0.5);
	bool isFin = part > 0.5 && part < 2.5;
	float finEdge = isFin ? fract(aParams.z) * 10000.0 : 0.0;   // 0 at a fin's root, 1 at its free edge
	local.xy = mix(local.xy, vec2(local.x - 0.03 * (traits.z - 0.5), local.y * (0.86 + 0.28 * traits.z)), finEdge);
	// The eye's params are its own; where it sits along the body is its position.
	float along = part > 2.5 ? 0.5 - aPosition.x : aParams.x;
	float beat = me.position.w;

	// Paired fins scull: they open and close out of step with the tail.
	if (part > 1.5 && part < 2.5) local.z += sign(aPosition.z) * 0.05 * finEdge * (1.0 + sin(beat * 1.7 + float(index)));
	// The swimming wave: sideways, small at the head, growing toward the tail, travelling backward.
	float amplitude = (0.01 + 0.15 * along * along) * (0.7 + 0.6 * traits.y);
	local.z += (traits.x - 0.5) * 0.05 * along * along;       // few spines are perfectly straight
	float wave = beat - along * 5.0;
	local.z += sin(wave) * amplitude;
	float turn = cos(wave) * amplitude * 5.0;
	normal = normalize(normal + vec3(turn * normal.z, 0.0, -turn * normal.x) * 0.7);

	vec3 world = me.position.xyz + (forward * local.x + up * local.y + right * local.z) * size;
	vWorld = world;
	vNormal = forward * normal.x + up * normal.y + right * normal.z;
	vParams = aParams;
	vForward = forward;
	vUp = up;
	vLocal = aPosition;
	vKind = vec4(float(school), traits);
	gl_Position = G.viewProj * vec4(world, 1.0);
}
