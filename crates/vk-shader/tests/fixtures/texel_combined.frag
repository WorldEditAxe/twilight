#version 450
layout(set=0,binding=3) uniform samplerBuffer tb;
layout(location=0) out vec4 o;
void main() {
  o = texelFetch(tb, int(gl_FragCoord.x)) * float(textureSize(tb));
}
