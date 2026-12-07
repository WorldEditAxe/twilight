#version 460 core
// From HDR to the screen's range: bloom, the lens (flare ghosts, a halo and a streak around the sun when nothing
// hides it), exposure, the ACES filmic curve, a little grading, the vignette. Under water the image wobbles.
layout(binding = 0) uniform sampler2D uScene;
layout(binding = 1) uniform sampler2D uBloom;
layout(binding = 2) uniform sampler2D uDepth;
layout(binding = 3) uniform sampler2D uMeter;
uniform vec4 uSun;      // xy: the sun on screen (uv), z: its strength as a flare (0 off screen or eclipsed), w: aspect
uniform vec4 uPost;     // x: the exposure's key, y: bloom, z: under water 0 / 1, w: fade from black 0..1
uniform vec4 uTint;     // rgb: the sun's colour, w: time
// For checking the lighting (renderer.ts, debugView): the maps shade() reads, shown instead of the picture.
layout(binding = 7) uniform sampler2D uEnv;
layout(binding = 8) uniform sampler2D uIrradiance;
layout(binding = 9) uniform sampler2D uBrdfLut;
layout(binding = 10) uniform sampler2D uAo;
uniform vec4 uDebug;    // x: 0 the picture, 1 AO, 2 the environment, 3 its mips, 4 irradiance, 5 the BRDF table, 6 the maps as stored; y: the last mip; z: extra headroom of the auto-exposure

in vec2 vUv;
out vec4 fragColor;

vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

// A panorama: the whole sphere on the screen, north (the planet) in the middle, the zenith along the top edge.
vec3 panorama(vec2 uv) {
  float lon = (uv.x * 2.0 - 1.0) * 3.14159265, lat = (uv.y - 0.5) * 3.14159265;
  return vec3(sin(lon) * cos(lat), sin(lat), -cos(lon) * cos(lat));
}

// (See common.glsl: where a direction is in an octahedral map.)
vec2 octUv(vec3 d, float texels) {
  d /= abs(d.x) + abs(d.y) + abs(d.z);
  vec2 o = d.y >= 0.0 ? d.xz : (1.0 - abs(d.zx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.z >= 0.0 ? 1.0 : -1.0);
  return 0.5 + o * (0.5 - 0.5 / texels);
}

float ghost(vec2 uv, vec2 at, float radius, float aspect) {
  vec2 d = (uv - at) * vec2(aspect, 1.0);
  float r = length(d) / radius;
  return smoothstep(1.0, 0.85, r) * (0.35 + 0.65 * r * r);
}

void main() {
  vec2 uv = vUv;
  float t = uTint.w;
  if (uPost.z > 0.5) uv += vec2(sin(uv.y * 17.0 + t * 1.7), cos(uv.x * 13.0 + t * 1.3)) * 0.0028;
  vec3 color = texture(uScene, uv).rgb;
  vec3 bloom = texture(uBloom, uv).rgb;
  color += bloom * uPost.y;

  int debug = int(uDebug.x + 0.5);
  if (debug == 1 || debug == 5) {
    fragColor = vec4(debug == 1 ? vec3(texture(uAo, vUv).r) : vec3(texture(uBrdfLut, vUv).rg, 0.0), 1.0);
    return;
  }
  float envSize = float(textureSize(uEnv, 0).x);
  if (debug == 2) color = textureLod(uEnv, octUv(panorama(vUv), envSize), 0.0).rgb;
  if (debug == 3) {
    // Six panoramas: roughness 0, 0.2 .. 1, left to right, top row first.
    vec2 tile = vUv * vec2(3.0, 2.0);
    float index = floor(tile.x) + 3.0 * (1.0 - floor(tile.y));
    float lod = index / 5.0 * uDebug.y;
    color = textureLod(uEnv, octUv(panorama(fract(tile)), envSize * exp2(-lod)), lod).rgb;
  }
  if (debug == 4) color = textureLod(uIrradiance, octUv(panorama(vUv), float(textureSize(uIrradiance, 0).x)), 0.0).rgb;
  // The maps as they are stored: the environment's octahedral square, the irradiance map in its corner.
  if (debug == 6) color = vUv.x < 0.25 && vUv.y < 0.25 ? textureLod(uIrradiance, vUv * 4.0, 0.0).rgb : textureLod(uEnv, vUv, 0.0).rgb;

  // The sun through a lens.
  if (uSun.z > 0.001) {
    // Hidden behind the tree, the roof, a rock? Sample the depth around it (0: nothing but sky).
    float open = 0.0;
    for (int i = 0; i < 8; i++) {
      float a = float(i) * 0.785;
      vec2 o = vec2(cos(a), sin(a) * uSun.w) * 0.006 * (1.0 + float(i & 1));
      open += texture(uDepth, clamp(uSun.xy + o, vec2(0.001), vec2(0.999))).r > 0.0 ? 0.0 : 0.125;
    }
    float k = uSun.z * open;
    if (k > 0.001) {
      vec2 centre = vec2(0.5);
      vec2 axis = centre - uSun.xy;
      vec3 flare = vec3(0.0);
      flare += vec3(0.30, 0.55, 1.0) * ghost(uv, uSun.xy + axis * 0.55, 0.035, uSun.w) * 0.10;
      flare += vec3(1.0, 0.55, 0.25) * ghost(uv, uSun.xy + axis * 0.9, 0.018, uSun.w) * 0.16;
      flare += vec3(0.45, 1.0, 0.55) * ghost(uv, uSun.xy + axis * 1.35, 0.06, uSun.w) * 0.06;
      flare += vec3(0.75, 0.45, 1.0) * ghost(uv, uSun.xy + axis * 1.7, 0.10, uSun.w) * 0.045;
      flare += vec3(1.0, 0.75, 0.50) * ghost(uv, uSun.xy + axis * 2.2, 0.16, uSun.w) * 0.03;
      vec2 d = (uv - uSun.xy) * vec2(uSun.w, 1.0);
      float r = length(d);
      float a = atan(d.y, d.x);
      // A halo, six rays from the aperture, and the long horizontal streak of an anamorphic lens.
      flare += vec3(0.9, 0.6, 1.0) * smoothstep(0.03, 0.0, abs(r - 0.33)) * 0.035;
      flare += uTint.rgb * pow(abs(cos(a * 3.0)), 40.0) * exp(-r * 6.0) * 0.5;
      flare += vec3(0.45, 0.65, 1.0) * exp(-abs(d.y) * 130.0) * exp(-abs(d.x) * 2.6) * 0.5;
      flare += uTint.rgb * exp(-r * 9.0) * 0.5;
      color += flare * k;
    }
  }

  // Auto-exposure: uPost.x is the key (the grey the average of the scene is brought to: lower at night, so that
  // night stays night), the meter's texel the scene's average log-luminance, eased over time (meter.frag).
  // (uDebug.z: in a room lit through its windows the iris may open further, as a camera's does indoors.)
  color *= clamp(uPost.x / exp(texelFetch(uMeter, ivec2(0), 0).r), 0.3, 4.0 + uDebug.z);
  // Night scenes: cool the shadows a touch (moonlit film stock), keep the lanterns warm.
  float lum = dot(color, vec3(0.2126, 0.7152, 0.0722));
  color = mix(color, color * vec3(0.92, 0.98, 1.10), smoothstep(0.25, 0.0, lum) * 0.5);
  color = aces(color);
  color = mix(vec3(dot(color, vec3(0.2126, 0.7152, 0.0722))), color, 1.07);
  color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
  vec2 v = vUv - 0.5;
  float vig = 1.0 - dot(v, v) * (uPost.z > 0.5 ? 1.5 : 0.55);
  color *= vig * uPost.w;
  fragColor = vec4(color, dot(color, vec3(0.299, 0.587, 0.114)));
}
