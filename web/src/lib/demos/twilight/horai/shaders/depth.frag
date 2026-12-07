#version 460 core
// The shadow pass: depth only. Cards (blossoms, leaves) are cut out by their sprite's alpha, with the cut-off
// wandering from cell to cell of the card as it does in the picture (cards.frag: a hashed alpha test), so that a
// crown's shadow is as dense as the crown looks and its edge is a grain the shadow's filter smooths.
#ifdef CUTOUT
layout(binding = 2) uniform sampler2D uAtlas;
in vec2 vUv;
#endif
void main() {
#ifdef CUTOUT
  vec3 p3 = fract(vec3(floor(vUv * 96.0).xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  if (texture(uAtlas, vUv).a < 0.3 + 0.3 * fract((p3.x + p3.y) * p3.z)) discard;
#endif
}
