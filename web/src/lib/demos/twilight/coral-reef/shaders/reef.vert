#version 450
// The seabed and everything that grows on it: one mesh per kind of colony, instanced.
// Compiled four ways: for the colour pass; DEPTH, the same positions and nothing else, for the depth pre-pass; SHADOW,
// from the sun, for the reef's shadow map (drawn once, at rest); SHADOW + SWAY, for the moving shadows' map.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aParams;      // u, growth (0 foot .. 1 tip), sway, occlusion
layout(location = 3) in vec4 iPlace;       // xyz: position, w: scale
layout(location = 4) in vec4 iRotation;    // quaternion
layout(location = 5) in vec4 iBase;        // rgb: colour of the old growth, a: material
layout(location = 6) in vec4 iTip;         // rgb: colour of the tips, a: phase

#if !defined(SHADOW) && !defined(DEPTH)
layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec4 vParams;
layout(location = 3) out vec3 vLocal;      // position in the colony's own frame, in metres
layout(location = 4) out vec3 vBase;
layout(location = 5) out vec3 vTip;
layout(location = 6) flat out vec2 vMaterial;   // x: material, y: phase
#endif

const float KELP = 11.0, JELLY = 16.0, MANTA = 17.0;

// The depth pre-pass and the colour pass must agree on every vertex to the last bit.
invariant gl_Position;

void main() {
	vec3 local = aPosition * iPlace.w;
	vec3 world = iPlace.xyz + rotate(iRotation, local);
	vec3 normal = rotate(iRotation, aNormal);
	float sway = aParams.z;
	if (iBase.a == KELP) {
		// Kelp is all sway. The swell bends a stipe more the higher up, and each height answers a little later than
		// the one below: a wave travels up the plant. Blades (sway beyond their height on the stipe) also flutter.
		float h = aParams.y;
		// (The swell is one wave crossing the whole forest: a plant's place decides when it arrives.)
		float lag = dot(iPlace.xz, vec2(0.07, 0.04)) + iTip.a * 0.12;
#if defined(SHADOW) && !defined(SWAY)
		vec2 push = vec2(0.0);       // (the reef's own shadow map is drawn once; the kelp is not in it)
		float t = 0.0;
#else
		float t = TIME;
		vec2 push = swell(t - h * 2.6 - lag) * 8.0;
#endif
		float bend = pow(h, 1.5) * iPlace.w;
		vec2 current = vec2(0.86, 0.5) * 0.9;          // the tide leans the whole forest one way
		world.xz += (push + current) * bend;
		float blade = clamp((sway - h) * 4.0, 0.0, 1.0);
		world.xz += blade * 0.10 * vec2(sin(t * 1.9 + world.y * 3.0 + lag * 9.0), cos(t * 1.6 + world.y * 2.3 + lag * 5.0));
		world.y += blade * 0.05 * sin(t * 2.3 + world.x * 5.0 + lag * 3.0) - 0.04 * dot(push, push) * bend;
		world.y = min(world.y, -0.05);                 // the canopy floats: it cannot leave the water
	} else if (iBase.a == JELLY) {
#ifndef SHADOW
		// The bell squeezes shut and springs open; the tentacles trail the motion, and wave.
		float beat = TIME * 2.1 + iTip.a;
		float squeeze = pow(0.5 + 0.5 * sin(beat), 2.0);
		vec3 shaped = aPosition;
		shaped.xz *= 1.0 - 0.3 * squeeze * sway;
		shaped.y += 0.06 * squeeze * sway;
		shaped.xz += sway * 0.04 * vec2(sin(beat * 0.7 + aPosition.y * 9.0), cos(beat * 0.6 + aPosition.y * 8.0)) * step(aPosition.y, 0.0);
		world = iPlace.xyz + rotate(iRotation, shaped * iPlace.w);
#endif
	} else if (iBase.a == MANTA) {
		// The wings beat in a wave that runs from the body out to the tips.
		float beat = TIME * 1.05 + iTip.a - abs(aPosition.z) * 1.3;
		vec3 shaped = aPosition;
		shaped.y += sway * 0.42 * sin(beat);
		shaped.z *= 1.0 - 0.07 * sway * (1.0 - cos(beat));
		world = iPlace.xyz + rotate(iRotation, shaped * iPlace.w);
		normal = rotate(iRotation, normalize(aNormal + vec3(0.0, 0.0, -sign(aPosition.z) * 0.7 * sqrt(sway) * cos(beat))));
	} else if (sway > 0.0) {
#ifndef SHADOW
		// The swell pushes soft things back and forth; each colony and each branch a little out of step.
		float lag = iTip.a + dot(world.xz, vec2(0.21, 0.17));
		vec2 push = swell(TIME - 0.3 * sin(lag)) * (0.9 + 0.3 * sin(lag * 5.0))
			+ 0.03 * vec2(sin(TIME * 2.3 + lag * 3.0 + world.y * 4.0), cos(TIME * 1.9 + lag * 2.0));
		float reach = sway * iPlace.w;
		world.xz += push * reach;
		world.y -= 0.35 * dot(push, push) * reach;
		normal = normalize(normal - vec3(push.x, 0.0, push.y) * sway * 0.6);
#endif
	}
#if !defined(SHADOW) && !defined(DEPTH)
	vWorld = world;
	vNormal = normal;
	vParams = aParams;
	vLocal = local;
	vBase = iBase.rgb;
	vTip = iTip.rgb;
	vMaterial = vec2(iBase.a, iTip.a);
#endif
#ifdef SHADOW
	gl_Position = G.sunViewProj * vec4(world, 1.0);
#else
	gl_Position = G.viewProj * vec4(world, 1.0);
#endif
}
