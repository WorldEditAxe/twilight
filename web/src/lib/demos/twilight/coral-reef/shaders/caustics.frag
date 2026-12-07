#version 450
// See caustics.vert: every fragment of the folded grid adds the light of its ray.
layout(location = 0) in float vLight;
layout(location = 0) out vec4 outColor;

void main() {
	outColor = vec4(vLight);
}
