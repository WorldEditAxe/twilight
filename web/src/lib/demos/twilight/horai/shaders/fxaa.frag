#version 460 core
// The last pass, at the canvas's size: FXAA on the tone-mapped image (its luma is in alpha), which also scales the
// scene up when it was rendered smaller (adaptive resolution), then a touch of sharpening and film grain.
layout(binding = 0) uniform sampler2D uSource;
uniform vec4 uParams;   // x: time, y: grain, z: sharpen

in vec2 vUv;
out vec4 fragColor;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  vec2 t = 1.0 / vec2(textureSize(uSource, 0));
  vec4 m = textureLod(uSource, vUv, 0.0);
  float nw = textureLod(uSource, vUv + vec2(-1.0, 1.0) * t, 0.0).a, ne = textureLod(uSource, vUv + vec2(1.0, 1.0) * t, 0.0).a;
  float sw = textureLod(uSource, vUv + vec2(-1.0, -1.0) * t, 0.0).a, se = textureLod(uSource, vUv + vec2(1.0, -1.0) * t, 0.0).a;
  float lo = min(m.a, min(min(nw, ne), min(sw, se))), hi = max(m.a, max(max(nw, ne), max(sw, se)));
  vec3 color = m.rgb;
  if (hi - lo > max(0.03, hi * 0.11)) {
    vec2 dir = vec2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    float reduce = max((nw + ne + sw + se) * 0.03125, 1.0 / 128.0);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), vec2(-8.0), vec2(8.0)) * t;
    vec3 a = 0.5 * (textureLod(uSource, vUv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb + textureLod(uSource, vUv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
    vec3 b = a * 0.5 + 0.25 * (textureLod(uSource, vUv - dir * 0.5, 0.0).rgb + textureLod(uSource, vUv + dir * 0.5, 0.0).rgb);
    float lb = dot(b, vec3(0.299, 0.587, 0.114));
    color = lb < lo || lb > hi ? a : b;
  } else if (uParams.z > 0.0) {
    vec3 around = 0.25 * (textureLod(uSource, vUv + vec2(t.x, 0.0), 0.0).rgb + textureLod(uSource, vUv - vec2(t.x, 0.0), 0.0).rgb
                        + textureLod(uSource, vUv + vec2(0.0, t.y), 0.0).rgb + textureLod(uSource, vUv - vec2(0.0, t.y), 0.0).rgb);
    color = clamp(color + (color - around) * uParams.z, 0.0, 1.0);
  }
  float grain = hash12(gl_FragCoord.xy + fract(uParams.x) * 131.0) - 0.5;
  color += grain * uParams.y;
  fragColor = vec4(color, 1.0);
}
