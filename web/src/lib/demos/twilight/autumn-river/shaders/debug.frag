#version 320 es
// A look at a texture (development only).
#include "frame.glsl"
layout(binding = 0) uniform sampler2D uTex;
layout(binding = 1) uniform sampler2DArray uArray;
uniform vec4 uMode;   // x: 0 2D, 1 array; y: layer; z: 0 rgb, 1 alpha, 2 rgb over grey by alpha; w: zoom
in vec2 vUv;
out vec4 outColor;
void main() {
  vec2 uv = vec2(vUv.x * uScreen.x / uScreen.y, vUv.y) * uMode.w;
  vec4 c = uMode.x < 0.5 ? texture(uTex, uv) : texture(uArray, vec3(uv, uMode.y));
  vec3 rgb = uMode.z < 0.5 ? c.rgb : uMode.z < 1.5 ? vec3(c.a) : mix(vec3(0.3), c.rgb, step(0.5, c.a));
  outColor = vec4(rgb, 1.0);
}
