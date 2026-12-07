#version 320 es
// From a material's height (the A of matgen.frag's output): its normal map, roughness and the shade of its hollows.
//   RG normal (tangent space x, y)   B roughness   A occlusion
#include "frame.glsl"

layout(binding = 0) uniform sampler2DArray uMaterial;
uniform int uLayer;
in vec2 vUv;
out vec4 outColor;

float heightAt(vec2 uv) { return textureLod(uMaterial, vec3(uv, float(uLayer)), 0.0).a; }

void main() {
  vec2 texel = 1.0 / vec2(textureSize(uMaterial, 0).xy);
  // How strongly each material's height bends its normals, and how rough it is.
  float bump[8] = float[8](5.0, 2.6, 3.0, 4.0, 2.5, 6.0, 1.6, 4.5);
  float rough[8] = float[8](0.62, 0.72, 0.95, 0.82, 0.8, 0.9, 0.62, 0.86);
  float h = heightAt(vUv);
  float dx = heightAt(vUv + vec2(texel.x, 0.0)) - heightAt(vUv - vec2(texel.x, 0.0));
  float dy = heightAt(vUv + vec2(0.0, texel.y)) - heightAt(vUv - vec2(0.0, texel.y));
  // A second, wider difference: broad forms as well as fine grain.
  float dx2 = heightAt(vUv + vec2(texel.x * 4.0, 0.0)) - heightAt(vUv - vec2(texel.x * 4.0, 0.0));
  float dy2 = heightAt(vUv + vec2(0.0, texel.y * 4.0)) - heightAt(vUv - vec2(0.0, texel.y * 4.0));
  vec3 n = normalize(vec3(-(dx + dx2 * 0.5) * bump[uLayer] * 6.0, -(dy + dy2 * 0.5) * bump[uLayer] * 6.0, 1.0));
  // Hollows are darker: compare the height with its surroundings.
  float around = 0.0;
  for (int i = 0; i < 12; i++) {
    float a = float(i) * 2.399963, r = (float(i) + 1.0) * 1.6;
    around += max(0.0, heightAt(vUv + vec2(cos(a), sin(a)) * r * texel) - h);
  }
  float occlusion = clamp(1.0 - around / 12.0 * 5.0, 0.0, 1.0);
  outColor = vec4(n.xy * 0.5 + 0.5, clamp(rough[uLayer] + (0.5 - h) * 0.1, 0.0, 1.0), occlusion);
}
