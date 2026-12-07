// C (f32) = A (f16) * B (f16), square, row-major. One subgroup computes a (2*CM)x(2*CM) block as 2x2 CMxCMxCM matrix products.
// CM (the matrix dimension, 16 or 8) is defined by the including file.
layout(local_size_x_id = 0, local_size_x = 32) in;
layout(std430, binding = 0) readonly buffer A { float16_t a[]; };
layout(std430, binding = 1) readonly buffer B { float16_t b[]; };
layout(std430, binding = 2) writeonly buffer C { float c[]; };
layout(push_constant) uniform P { uint n; } p;
#define ACC coopmat<float, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, CM, CM, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, CM, CM, gl_MatrixUseB>
void main() {
  const uint T = uint(CM);
  uint tm = gl_WorkGroupID.y * 2u * T, tn = gl_WorkGroupID.x * 2u * T;
  ACC acc00 = ACC(0.0), acc01 = ACC(0.0), acc10 = ACC(0.0), acc11 = ACC(0.0);
  for (uint k = 0u; k < p.n; k += T) {
    MA a0, a1;
    MB b0, b1;
    coopMatLoad(a0, a, tm * p.n + k, p.n, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(a1, a, (tm + T) * p.n + k, p.n, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(b0, b, k * p.n + tn, p.n, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(b1, b, k * p.n + tn + T, p.n, gl_CooperativeMatrixLayoutRowMajor);
    acc00 = coopMatMulAdd(a0, b0, acc00);
    acc01 = coopMatMulAdd(a0, b1, acc01);
    acc10 = coopMatMulAdd(a1, b0, acc10);
    acc11 = coopMatMulAdd(a1, b1, acc11);
  }
  coopMatStore(acc00, c, tm * p.n + tn, p.n, gl_CooperativeMatrixLayoutRowMajor);
  coopMatStore(acc01, c, tm * p.n + tn + T, p.n, gl_CooperativeMatrixLayoutRowMajor);
  coopMatStore(acc10, c, (tm + T) * p.n + tn, p.n, gl_CooperativeMatrixLayoutRowMajor);
  coopMatStore(acc11, c, (tm + T) * p.n + tn + T, p.n, gl_CooperativeMatrixLayoutRowMajor);
}
