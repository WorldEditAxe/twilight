// The sky an hour before sunset: deep blue overhead, pale and warm towards the horizon, glowing around the sun, with
// high thin clouds catching the light. And the same seen from inside a forest (for image-based light and for
// reflections that find nothing on screen): a line of trees along the horizon, the forest floor below.

vec3 atmosphere(vec3 d) {
  float mu = max(dot(d, uSun.xyz), 0.0);
  float h = max(d.y, 0.0);
  vec3 zenith = vec3(0.105, 0.215, 0.5);
  vec3 horizon = vec3(0.6, 0.57, 0.54);
  vec3 sky = mix(horizon, zenith, pow(h, 0.42));
  // Towards the sun the low sky turns gold; opposite, a faint rose band above the grey-blue shadow of the earth.
  float low = exp(-h * 4.5);
  sky = mix(sky, vec3(1.35, 0.78, 0.36), low * (0.25 + 0.75 * mu * mu * mu));
  float away = max(-dot(normalize(d.xz + 1e-5), normalize(uSun.xz)), 0.0);
  sky = mix(sky, vec3(0.62, 0.48, 0.52), low * away * 0.5);
  // The glow around the sun: light scattered forwards by haze.
  sky += vec3(1.0, 0.56, 0.24) * (0.55 * pow(mu, 12.0) + 2.4 * pow(mu, 160.0));
  return sky * 1.25;
}

vec4 clouds(vec3 d) {
  if (d.y < 0.015) return vec4(0.0);
  vec2 uv = d.xz / (d.y + 0.12);
  // Streaks of cirrus drawn out along the wind, and a few puffs of altocumulus.
  float streak = fbm(vec2(uv.x * 0.9 + uv.y * 0.35, uv.y * 3.1 - uv.x * 0.6) * 1.3 + 4.0);
  float puff = fbm(uv * 2.6 + 9.0);
  float cover = smoothstep(0.5, 0.78, streak) * 0.7 + smoothstep(0.6, 0.75, puff) * smoothstep(0.45, 0.7, fbm(uv * 0.6 + 2.0)) * 0.8;
  cover *= smoothstep(0.015, 0.2, d.y);
  // Lit from the sun's side: compare with the cover a little way towards it.
  vec2 toSun = normalize(uSun.xz) * 0.12;
  float lit = clamp(0.6 + (streak - fbm(vec2((uv.x + toSun.x) * 0.9 + (uv.y + toSun.y) * 0.35, (uv.y + toSun.y) * 3.1 - (uv.x + toSun.x) * 0.6) * 1.3 + 4.0)) * 3.0, 0.0, 1.0);
  float mu = max(dot(d, uSun.xyz), 0.0);
  vec3 color = mix(vec3(0.33, 0.31, 0.39), vec3(1.5, 0.95, 0.6), lit) + vec3(1.6, 0.8, 0.35) * pow(mu, 6.0);
  return vec4(color, clamp(cover, 0.0, 1.0));
}

vec3 skyColor(vec3 d) {
  vec3 sky = atmosphere(d);
  vec4 c = clouds(d);
  return mix(sky, c.rgb, c.a * 0.85);
}

/** What surrounds a point in the forest. */
vec3 environmentColor(vec3 d) {
  vec3 sky = skyColor(vec3(d.x, max(d.y, 0.0), d.z));
  // A ragged line of crowns, higher in some directions than in others.
  float around = atan(d.z, d.x);
  float line = 0.22 + 0.16 * sin(around * 3.0 + 1.0) + 0.1 * sin(around * 7.0 + 2.0) + 0.05 * sin(around * 19.0);
  float mu = max(dot(normalize(d.xz + 1e-5), normalize(uSun.xz)), 0.0);
  // Crowns against the light glow; the far side of the valley is lit full on.
  vec3 trees = mix(vec3(0.3, 0.12, 0.03), vec3(0.42, 0.2, 0.05), mu) * (0.3 + 0.9 * (1.0 - mu));
  vec3 ground = vec3(0.1, 0.06, 0.03);
  vec3 c = mix(trees, sky, smoothstep(line - 0.1, line + 0.1, d.y));
  return mix(ground, c, smoothstep(-0.15, 0.03, d.y));
}
