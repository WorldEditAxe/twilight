// The GLES3 transform-feedback port interleaves seven matrix inputs into strides
// above WebGL's 255-byte limit. Repack only its GPU input layout; reference data,
// shader inputs, feedback outputs, and all comparisons stay identical.
export function adaptDeqpFixture(src, source) {
  if (!/(?:^|\/)es3fTransformFeedbackTests\.js$/.test(src)) return source;
  const anchor = '        var attribBuffer = gl.createBuffer();';
  const upload = 'gl.bufferData(gl.ARRAY_BUFFER, inputData, gl.STATIC_DRAW);';
  if (!source.includes(anchor) || !source.includes(upload)) throw new Error('Transform-feedback fixture layout changed');
  const preparation = `        var gpuInputData = inputData;
        var gpuAttributeOffsets = null;
        if (this.m_inputStride > 255) {
            gpuAttributeOffsets = [];
            var gpuInputSize = 0;
            for (var ai = 0; ai < this.m_attributes.length; ++ai) {
                gpuAttributeOffsets.push(gpuInputSize);
                gpuInputSize += gluShaderUtil.getDataTypeScalarSize(this.m_attributes[ai].type.getBasicType()) * 4 * numInputs;
            }
            gpuInputData = new Uint8Array(gpuInputSize);
            var inputBytes = inputData instanceof ArrayBuffer ? new Uint8Array(inputData) : new Uint8Array(inputData.buffer, inputData.byteOffset, inputData.byteLength);
            for (var ai = 0; ai < this.m_attributes.length; ++ai) {
                var attributeBytes = gluShaderUtil.getDataTypeScalarSize(this.m_attributes[ai].type.getBasicType()) * 4;
                for (var vi = 0; vi < numInputs; ++vi) {
                    var sourceOffset = vi * this.m_inputStride + this.m_attributes[ai].offset;
                    gpuInputData.set(inputBytes.subarray(sourceOffset, sourceOffset + attributeBytes), gpuAttributeOffsets[ai] + vi * attributeBytes);
                }
            }
        }
`;
  return source.replace(anchor, preparation + anchor)
    .replace(upload, 'gl.bufferData(gl.ARRAY_BUFFER, gpuInputData, gl.STATIC_DRAW);')
    .replaceAll('this.m_inputStride, attrib.offset)', 'gpuAttributeOffsets ? 0 : this.m_inputStride, gpuAttributeOffsets ? gpuAttributeOffsets[i] : attrib.offset)');
}
// Current upstream WebGL fixtures disagree with the normative allowance of
// interior double underscores:
// https://registry.khronos.org/webgl/specs/latest/1.0/#DOUBLE_UNDERSCORE_IN_SHADER_IDENTIFIERS
// Keep all cases/assertions, correcting their expectations and the invalid
// fragment-stage attribute declaration in the newer positive fixture.
export function adaptWebglFixture(file, source) {
  if (/(?:^|\/)conformance\/glsl\/misc\/shader-with-double-underscore\.html$/.test(file)) {
    const anchor = '// fragment shader that uses double-underscore in identifier should succeed\nattribute vec4 foo__bar;';
    if (!source.includes(anchor)) throw new Error('Double-underscore positive fixture changed');
    return source.replace(anchor, anchor.replace('attribute vec4', 'uniform mediump vec4'));
  }
  if (/(?:^|\/)conformance\/glsl\/misc\/shader-with-reserved-words\.html$/.test(file)) {
    const anchor = '    if (success) {\n      testFailed("shader with:';
    if (!source.includes(anchor)) throw new Error('Reserved-word fixture changed');
    return source.replace(anchor, `    if (word === "foo__bar") {
      if (success) testPassed("shader with interior double underscore correctly compiled");
      else testFailed("shader with interior double underscore should compile");
    } else if (success) {
      testFailed("shader with:`);
  }
  return source;
}
