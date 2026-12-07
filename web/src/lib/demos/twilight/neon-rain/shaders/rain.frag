#version 450
#include "common.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vColor;
layout(location = 2) in float vKind;
layout(location = 0) out vec4 outColor;

void main() {
	float a;
	if (vKind < 0.5) a = (1.0 - vUv.x * vUv.x) * (1.0 - abs(vUv.y)) ;        // a streak: bright in the middle, fading at the ends
	else {
		// A crown: a ring opening upwards.
		float age = vKind - 1.0;
		float r = length(vec2(vUv.x, vUv.y * 0.5 + 0.5));
		a = smoothstep(0.25, 0.0, abs(r - 0.4 - 0.5 * age)) * (0.5 + 0.5 * vUv.y);
	}
	outColor = vec4(vColor.rgb * a * vColor.a * 3.0, 0.0);
}
