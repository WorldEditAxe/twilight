#version 450
// Every solid thing in the street: a mesh vertex placed by its instance (a 3x4 matrix, a tint or atlas rectangle, and
// four parameters). With PLANAR defined the camera is the one mirrored in the ground.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColor;     // rgb: base colour (sRGB), a: tint weight
layout(location = 4) in vec4 aMaterial;  // roughness, metallic, id / 255, ambient occlusion
layout(location = 5) in vec4 iRow0;
layout(location = 6) in vec4 iRow1;
layout(location = 7) in vec4 iRow2;
layout(location = 8) in vec4 iA;         // tint (rgb) or atlas rectangle (xy: origin, zw: size)
layout(location = 9) in vec4 iB;         // x: seed, y: emission, z: mover (0: none), w: free

#ifdef SHADOW
// (a lamp's shadow map: the lamp's own view, looking straight down)
layout(push_constant) uniform Push { mat4 lightViewProj; } push;
#endif

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUv;
layout(location = 3) out vec4 vColor;
layout(location = 4) out vec3 vMaterial;
layout(location = 5) flat out int vId;
layout(location = 6) flat out vec4 vA;
layout(location = 7) flat out vec4 vB;
layout(location = 8) out vec3 vLocal;

void main() {
	vec4 p = vec4(aPosition, 1.0);
	vec3 world = vec3(dot(iRow0, p), dot(iRow1, p), dot(iRow2, p));
	// The normal goes through the inverse transpose: for a rotation times a scale, divide by the squared scales.
	vec3 c0 = vec3(iRow0.x, iRow1.x, iRow2.x), c1 = vec3(iRow0.y, iRow1.y, iRow2.y), c2 = vec3(iRow0.z, iRow1.z, iRow2.z);
	vec3 n = aNormal / vec3(dot(c0, c0), dot(c1, c1), dot(c2, c2));
	vec3 normal = normalize(c0 * n.x + c1 * n.y + c2 * n.z);
	if (iB.w > 900.0) {
		// Pachinko balls: each falls the height in (w - 900), over and over, jostled by the pins on its way.
		float fall = fract(G.camPos.w * (0.55 + 0.5 * fract(iB.x * 13.0)) + iB.x * 7.0);
		world.y -= fall * (iB.w - 900.0);
		world += (c0 / length(c0)) * sin(fall * 40.0 + iB.x * 50.0) * 0.012 + (c2 / length(c2)) * sin(fall * 23.0 + iB.x * 31.0) * 0.012;
	}
	int mover = int(iB.z + 0.5);
	if (mover > 0) {
		// (movers 13 and up are the shops' sliding doors beyond the first three)
		vec4 m = mover > 12 ? vec4(G.doors[mover - 13].xyz, 0.0) : G.movers[mover - 1];
		float c = cos(m.w), s = sin(m.w);
		world = vec3(c * world.x + s * world.z, world.y, -s * world.x + c * world.z) + m.xyz;
		normal = vec3(c * normal.x + s * normal.z, normal.y, -s * normal.x + c * normal.z);
	}
	vWorld = world;
	vNormal = normal;
	vUv = aUv;
	vColor = aColor;
	vMaterial = aMaterial.xyw;
	vId = int(aMaterial.z * 255.0 + 0.5);
	vA = iA;
	vB = iB;
	vLocal = aPosition;
#ifdef SHADOW
	gl_Position = push.lightViewProj * vec4(world, 1.0);
#elif defined(PLANAR)
	gl_Position = G.reflViewProj * vec4(world, 1.0);
#else
	gl_Position = G.viewProj * vec4(world, 1.0);
#endif
}
