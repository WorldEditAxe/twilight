#version 450
// The mirrored view's depth pre-pass: only the nearest surface at every pixel, so that its material shader (planar.frag)
// runs once per pixel. What lies under the mirror (y < 0.02) is cut away here exactly as planar.frag cuts it away.
layout(location = 0) in vec3 vWorld;
void main() {
	if (vWorld.y < 0.02) discard;
}
