#version 450
// A bubble under water is a mirror ball: at its rim the water-air boundary reflects totally, so it shows a bright ring
// of the lit water above, a darker middle you can see through, and a glint of the sun.
layout(location = 0) in vec2 vCorner;
layout(location = 1) in vec4 vLight;
layout(location = 2) in vec3 vUp;
layout(location = 0) out vec4 outColor;

void main() {
	float r = length(vCorner);
	if (r > 1.0) discard;
	float z = sqrt(1.0 - r * r);
	vec3 n = vec3(vCorner, z);
	float rim = smoothstep(0.55, 0.98, r);
	// The upper half mirrors the bright surface, the lower half the dim seabed.
	float sky = 0.35 + 0.65 * smoothstep(-0.4, 0.8, dot(n.xy, normalize(vUp.xy + vec2(1e-4))));
	float glint = pow(max(dot(n, normalize(vec3(vUp.xy * 0.7, 0.6))), 0.0), 60.0);
	vec3 color = vLight.rgb * (rim * sky * 1.6 + 0.12) + vLight.rgb * glint * 6.0;
	float alpha = vLight.a * (0.12 + 0.75 * rim) * smoothstep(1.0, 0.92, r);
	outColor = vec4(color * vLight.a, alpha);          // premultiplied
}
