#version 460 core
// Baked once: how much of the sky a GGX surface reflects in all, by the angle it is seen at (x = N.V) and its
// roughness (y), as two numbers A and B such that the reflectance is F0 * A + B (Karis's "split sum": the other half
// is the prefiltered environment map). The same visibility term as shade() uses for the lights.
in vec2 vUv;
out vec4 fragColor;

const float PI = 3.14159265;

float radicalInverse(uint bits) {
  bits = (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return float(bits) * 2.3283064365386963e-10;
}

void main() {
  float NdotV = max(vUv.x, 1e-3);
  float rough = max(vUv.y, 0.02);
  float a = rough * rough, a2 = a * a;
  vec3 V = vec3(sqrt(max(1.0 - NdotV * NdotV, 0.0)), 0.0, NdotV);
  const int COUNT = 256;
  vec2 sum = vec2(0.0);
  for (int i = 0; i < COUNT; i++) {
    vec2 xi = vec2((float(i) + 0.5) / float(COUNT), radicalInverse(uint(i)));
    float cosH = sqrt((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y));
    float sinH = sqrt(max(1.0 - cosH * cosH, 0.0));
    float phi = 2.0 * PI * xi.x;
    vec3 H = vec3(sinH * cos(phi), sinH * sin(phi), cosH);
    float VdotH = dot(V, H);
    vec3 L = 2.0 * VdotH * H - V;
    float NdotL = L.z;
    if (NdotL <= 0.0 || VdotH <= 0.0) continue;
    float gv = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float gl = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    float vis = 0.5 / (gv + gl + 1e-6);
    float g = vis * 4.0 * NdotL * VdotH / max(cosH, 1e-4);   // visibility over the sampling density
    float f = pow(1.0 - VdotH, 5.0);
    sum += vec2((1.0 - f) * g, f * g);
  }
  fragColor = vec4(sum / float(COUNT), 0.0, 1.0);
}
