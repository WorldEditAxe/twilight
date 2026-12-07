#version 450
layout(location = 0) in vec2 vCorner;
layout(location = 1) in vec4 vLight;
layout(location = 0) out vec4 outColor;

void main() {
	float r = length(vCorner);
	// In focus: a soft dot. Out of focus: a flat disc with a brighter edge, the lens's bokeh.
	float dot_ = smoothstep(1.0, 0.0, r);
	float disc = smoothstep(1.0, 0.85, r) * (0.55 + 0.45 * smoothstep(0.5, 0.95, r));
	float a = mix(dot_ * dot_, disc, clamp(vLight.a * 3.0, 0.0, 1.0));
	outColor = vec4(vLight.rgb * a, 0.0);              // additive
}
