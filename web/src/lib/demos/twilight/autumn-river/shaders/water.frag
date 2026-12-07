#version 320 es
// The river's surface. Through it: the bed, bent by the ripples and tinted by the depth of water looked through.
// On it: the sky and the trees (followed across the screen where they are on screen, from the cube map where not),
// more of them the flatter the view (Fresnel); the sun's glitter; foam where the water breaks.
#include "frame.glsl"
#include "brdf.glsl"
#include "lighting.glsl"

layout(binding = 0) uniform sampler2D uScene;        // the lit scene without the water
layout(binding = 1) uniform sampler2D uDistance;     // and how far each of its pixels is

in vec3 vWorld;
in vec3 vNormal;
in vec2 vFlow;
in vec4 vExtra;
in float vFall;
out vec4 outColor;

// Height of the ripples at p; `rough` 0 for a pool .. 1 for a riffle.
float ripples(vec2 p, float rough) {
  return vnoise(p * 1.1) * 0.5 + vnoise(p * 2.9 + 5.0) * (0.3 + 0.5 * rough) + vnoise(p * 7.3 + 11.0) * (0.14 + 0.3 * rough);
}

// The ripples carried by the current: two copies of the pattern, each sliding with the flow for a while and then
// starting over, cross-faded so that neither is seen to jump. (A pattern simply advected would shear apart, since the
// river is quick here and slow there.) Returns the surface's normal; `crest` gets its height.
vec3 surface(vec3 world, vec2 flow, float speed, float rough, out float crest) {
  vec2 across = vec2(flow.y, -flow.x);
  vec2 p = vec2(dot(world.xz, across), dot(world.xz, flow) * 0.6);     // stretched along the current, as moving water is
  float cycle = 2.2;
  float t0 = fract(uTime / cycle), t1 = fract(uTime / cycle + 0.5);
  float w0 = 1.0 - abs(2.0 * t0 - 1.0), w1 = 1.0 - w0;
  vec2 o0 = vec2(0.0, -speed * (t0 - 0.5) * cycle * 0.6), o1 = vec2(13.7, 7.1 - speed * (t1 - 0.5) * cycle * 0.6);
  // Each copy's slope from three heights; plus small ripples that run on their own, with the wind.
  const float e = 0.06;
  vec2 pa = p + o0, pb = p + o1, pw = p * 3.1 + uTime * vec2(0.5, 0.35);
  float ha = ripples(pa, rough), hb = ripples(pb, rough), hw = vnoise(pw);
  vec2 da = vec2(ripples(pa + vec2(e, 0.0), rough), ripples(pa + vec2(0.0, e), rough)) - ha;
  vec2 db = vec2(ripples(pb + vec2(e, 0.0), rough), ripples(pb + vec2(0.0, e), rough)) - hb;
  vec2 dw = vec2(vnoise(pw + vec2(e * 3.1, 0.0)), vnoise(pw + vec2(0.0, e * 3.1))) - hw;
  crest = ha * w0 + hb * w1;
  vec2 slope = (da * w0 + db * w1 + dw * 0.12) / e * (0.035 + 0.12 * rough);
  vec2 s = across * slope.x + flow * slope.y * 0.6;
  return normalize(vec3(-s.x, 1.0, -s.y));
}

// Follows the reflected ray across the screen. rgb: what it hit; a: how sure (0: nothing).
vec4 screenReflection(vec3 world, vec3 r, float dither) {
  float len = 0.25 + 0.25 * dither;
  vec3 p = world;
  float hit = 0.0;
  vec2 uv = vec2(0.0);
  int steps = uWind.w > 0.5 ? 16 : 10;
  for (int i = 0; i < steps; i++) {
    p += r * len;
    len *= uWind.w > 0.5 ? 1.4 : 1.7;
    vec4 clip = uViewProj * vec4(p, 1.0);
    if (clip.w <= 0.0) break;
    uv = clip.xy / clip.w * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) break;
    float scene = textureLod(uDistance, uv, 0.0).r;
    float ray = distance(p, uCamera.xyz);
    if (scene < ray) {
      // Behind something: accept if it is not far behind (otherwise the ray passed behind a tree trunk in front).
      hit = step(ray - scene, len * 1.5 + 1.0);
      break;
    }
  }
  if (hit < 0.5) return vec4(0.0);
  vec2 edge = smoothstep(vec2(0.0), vec2(0.08), uv) * smoothstep(vec2(0.0), vec2(0.08), 1.0 - uv);
  return vec4(textureLod(uScene, uv, 0.0).rgb, edge.x * edge.y);
}

void main() {
  vec3 toEye = uCamera.xyz - vWorld;
  float dist = length(toEye);
  vec3 v = toEye / dist;
  vec2 uv = gl_FragCoord.xy * uScreen.zw;
  float dither = ditherNoise(gl_FragCoord.xy);
  float speed = vExtra.x, white = vExtra.y;
  vec2 flow = normalize(vFlow);

  float crest;
  float rough = clamp(white * 1.2 + 0.12 * speed, 0.0, 1.0);
  vec3 ripple = surface(vWorld, flow, speed, rough, crest);
  // Ripples fade into the distance (they would only sparkle as noise there).
  ripple = normalize(mix(ripple, vec3(0.0, 1.0, 0.0), smoothstep(40.0, 160.0, dist)));
  vec3 base = normalize(vNormal);
  vec3 n = normalize(base + vec3(ripple.x, 0.0, ripple.z));
  float nv = max(dot(n, v), 0.02);

  // -- through the surface ------------------------------------------------------------------------------------------
  float behind = textureLod(uDistance, uv, 0.0).r - dist;
  vec2 bend = n.xz * 0.045 * clamp(behind * 2.0, 0.0, 1.0) / (1.0 + dist * 0.06);
  vec2 uvBent = uv + bend;
  float behindBent = textureLod(uDistance, uvBent, 0.0).r - dist;
  if (behindBent < 0.0) { uvBent = uv; behindBent = behind; }     // never fetch what is in front of the water
  vec3 bed = textureLod(uScene, uvBent, 0.0).rgb;
  float path = max(behindBent, 0.0);
  // Clear water, faintly green-gold; what light it scatters back is the same colour.
  vec3 absorb = vec3(0.34, 0.15, 0.24);
  vec3 transmit = exp(-absorb * path);
  float shadow = sunShadow(vWorld, vec3(0.0, 1.0, 0.0), dither);
  vec3 ambient = ambientDiffuse(vec3(0.0, 1.0, 0.0));
  vec3 scatter = vec3(0.045, 0.06, 0.03) * (uSunColor.rgb * shadow * 0.25 + ambient);
  vec3 through = bed * transmit + scatter * (1.0 - transmit);

  // -- on the surface -----------------------------------------------------------------------------------------------
  vec3 r = reflect(-v, n);
  r.y = abs(r.y);                                       // a ripple cannot show what is below the water
  // Where the trace finds nothing (off the screen's edge): the forest's general darkness and the sky above it.
  vec3 mirror = textureLod(uEnvironment, r, 1.0).rgb * mix(0.28, 1.0, smoothstep(0.25, 0.6, r.y));
  vec4 traced = screenReflection(vWorld, r, dither);
  mirror = mix(mirror, traced.rgb, traced.a);
  float fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
  vec3 color = mix(through, mirror, fresnel);
  // The sun on the ripples.
  vec3 h = normalize(v + uSun.xyz);
  float nh = max(dot(n, h), 0.0), nl = max(dot(n, uSun.xyz), 0.0);
  float a = 0.045;
  color += uSunColor.rgb * shadow * distributionGGX(nh, a) * visibilitySmith(nv, max(nl, 0.02), a) * nl * (0.02 + 0.98 * pow(1.0 - max(dot(v, h), 0.0), 5.0));

  // -- white water ---------------------------------------------------------------------------------------------------
  vec2 across = vec2(flow.y, -flow.x);
  float a1 = dot(vWorld.xz, across);
  vec2 q = vec2(a1, dot(vWorld.xz, flow) - uTime * speed * 0.85);
  float streaks = vnoise(q * vec2(5.0, 0.9)) * 0.6 + vnoise(q * vec2(11.0, 2.3) + 3.0) * 0.4;
  float bubbles = vnoise(q * 23.0) * 0.5 + vnoise(q * 47.0 + 9.0) * 0.5;
  // Over the falls: glassy where it bends over the lip, then torn into white strands that race down.
  float down = clamp(vFall, 0.0, 1.0);
  vec2 f = vec2(a1 * 11.0, vWorld.y * 1.0 + uTime * 3.4);
  float strands = vnoise(f) * 0.5 + vnoise(f * vec2(2.3, 0.7) + 4.0) * 0.3 + vnoise(f * vec2(5.1, 1.9) + 9.0) * 0.2;
  // Thin and clear at the top, thick and white where it has fallen furthest.
  // Not an even sheet: here a heavy tongue of water, there a few threads over nearly bare rock.
  float weight = vnoise(vec2(a1 * 0.55, 3.0)) * 0.7 + vnoise(vec2(a1 * 1.7, 9.0)) * 0.3;
  float falling = smoothstep(0.04, 0.3, down) * smoothstep(0.36 - 0.14 * down, 0.6 - 0.1 * down, strands + (weight - 0.5) * 0.7);
  // Below them the pool boils, and the current carries the foam away: a raft of bubbles with holes torn in it, moving
  // with the water (two copies sliding and cross-fading, as the ripples do), thick at the foot of the fall and breaking
  // into islands and then flecks downstream.
  float churn = vFall < 0.0 ? -vFall : smoothstep(0.8, 1.0, vFall);
  float clots = 0.0;
  if (churn > 0.001) {
    vec2 fp = vec2(a1, dot(vWorld.xz, flow));
    float cycle = 5.0;
    float t0 = fract(uTime / cycle), t1 = fract(uTime / cycle + 0.5);
    float w0 = 1.0 - abs(2.0 * t0 - 1.0);
    vec2 f0 = fp + vec2(0.0, -speed * (t0 - 0.5) * cycle), f1 = fp + vec2(5.3, 2.9 - speed * (t1 - 0.5) * cycle);
    // The churn pushes the raft about sideways as well.
    vec2 swirl = (vec2(vnoise(fp * 0.5 + uTime * 0.11), vnoise(fp * 0.5 + 9.0 - uTime * 0.09)) - 0.5) * 1.2 * churn;
    float raft0 = vnoise((f0 + swirl) * 1.3) * 0.55 + vnoise((f0 + swirl) * 3.4) * 0.3 + vnoise(f0 * 9.0) * 0.15;
    float raft1 = vnoise((f1 + swirl) * 1.3) * 0.55 + vnoise((f1 + swirl) * 3.4) * 0.3 + vnoise(f1 * 9.0) * 0.15;
    float holes0 = vnoise(f0 * 5.5 + 3.0), holes1 = vnoise(f1 * 5.5 + 3.0);
    clots = mix(raft1 - 0.22 * smoothstep(0.5, 0.7, holes1), raft0 - 0.22 * smoothstep(0.5, 0.7, holes0), w0);
  }
  float boil = smoothstep(0.62 - 0.42 * churn * churn, 0.7 - 0.36 * churn * churn, clots + 0.06 * bubbles) * smoothstep(0.0, 0.08, churn);
  // Riffles: small caps on the crests, drawn out by the current.
  float crestN = crest / (0.94 + 0.8 * rough);
  float caps = smoothstep(0.3, 1.0, white) * smoothstep(0.6, 0.7, crestN * 0.55 + streaks * 0.3 + bubbles * 0.25) * 0.8;
  // Around stones and along the banks, where the water is a finger deep: a thin line of froth.
  float shallow = smoothstep(0.05, 0.0, path) * smoothstep(0.45, 0.65, bubbles + 0.25 * rough) * (0.1 + 0.9 * max(rough, churn));
  float foam = clamp(max(max(falling, boil), caps) + shallow, 0.0, 1.0) * smoothstep(0.0, 0.03, path + 0.01);
  // Foam is a mass of tiny bubbles: it scatters whatever light falls on it. Thick foam is whiter than thin.
  vec3 foamColor = vec3(0.74, 0.76, 0.74) * (uSunColor.rgb * shadow * 0.9 / PI + ambient * 1.1) * (0.5 + 0.35 * bubbles + 0.5 * strands * down + 0.45 * clamp(clots, 0.0, 1.0) * churn);
  color = mix(color, foamColor, foam * (0.8 + 0.2 * down));

  // The water thins out to nothing at its edge.
  float alpha = smoothstep(0.0, 0.035, behind) ;
  outColor = vec4(mix(textureLod(uScene, uv, 0.0).rgb, color, max(alpha, foam * step(0.0, behind))), 1.0);
}
