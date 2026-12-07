#!/usr/bin/env python3
"""Generates what nanite needs to call this module for a guest (crates/platform-nanite):

  python3 gen.py        (from this directory; writes src/gen/)

  src/gen/sigs.txt      `name signature [export]` per function the guest's libraries have: nanite's wrapped-library stubs
                        (nanite/src/wrap.rs) read the guest's arguments by it; `export` is this module's function when it is not
                        `name` (a conversion of bridge.rs or offsets.rs)
  src/gen/offsets.rs    the GL commands whose pointer argument is a buffer offset while a buffer is bound at a binding point:
                        the guest's value goes on as an offset then, else as a pointer (nanite would have made 0x10 a pointer)

The GL commands are gl-api's generated entry points (crates/gl-api/src/gen/entry.rs): what is not implemented there is left
out, so that a program asking for it (eglGetProcAddress) gets NULL, as from a driver without the extension. EGL is egl.rs's
SIGNATURES list, Vulkan vulkan.rs's (vk.xml through vk-types). Not wrapped: commands with more floating point arguments than
registers, 64-bit results (nanite's stubs return a register's 32 bits), and the IBM / INTEL / SUN pointer lists.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.join(HERE, "..", "gl-api", "src", "gen", "entry.rs")
EGL = os.path.join(HERE, "src", "egl.rs")
GLX = os.path.join(HERE, "src", "glx.rs")
VULKAN = os.path.join(HERE, "src", "gen", "vk_sigs.txt")
OUT = os.path.join(HERE, "src", "gen")

# Binding points whose buffer turns the pointer argument into an offset.
UNPACK, PACK, ELEMENT, ARRAY, INDIRECT = 0x88EF, 0x88ED, 0x8895, 0x8894, 0x8F43
OFFSET = {}
for n in """glTexImage1D glTexImage2D glTexImage3D glTexSubImage1D glTexSubImage2D glTexSubImage3D glCompressedTexImage1D glCompressedTexImage2D
glCompressedTexImage3D glCompressedTexSubImage1D glCompressedTexSubImage2D glCompressedTexSubImage3D glTextureSubImage1D glTextureSubImage2D
glTextureSubImage3D glCompressedTextureSubImage1D glCompressedTextureSubImage2D glCompressedTextureSubImage3D glDrawPixels glTexImage3DEXT
glTexSubImage3DEXT glTexImage3DOES glTexSubImage3DOES glCompressedTexImage3DOES glCompressedTexSubImage3DOES glTexSubImage1DEXT glTexSubImage2DEXT
glPolygonStipple glBitmap glColorTable glColorSubTable glConvolutionFilter1D glConvolutionFilter2D glSeparableFilter2D""".split():
    OFFSET[n] = UNPACK
for n in """glReadPixels glReadnPixels glReadnPixelsARB glReadnPixelsEXT glReadnPixelsKHR glGetTexImage glGetnTexImage glGetnTexImageARB
glGetCompressedTexImage glGetnCompressedTexImage glGetnCompressedTexImageARB glGetTextureImage glGetCompressedTextureImage glGetTextureSubImage
glGetCompressedTextureSubImage glGetPolygonStipple glGetnPolygonStipple""".split():
    OFFSET[n] = PACK
for n in """glDrawElements glDrawElementsBaseVertex glDrawElementsInstanced glDrawElementsInstancedBaseVertex glDrawElementsInstancedBaseInstance
glDrawElementsInstancedBaseVertexBaseInstance glDrawRangeElements glDrawRangeElementsBaseVertex glDrawElementsInstancedARB glDrawElementsInstancedEXT
glDrawRangeElementsEXT glDrawElementsBaseVertexEXT glDrawElementsBaseVertexOES glDrawElementsInstancedBaseVertexEXT glDrawElementsInstancedBaseVertexOES
glDrawRangeElementsBaseVertexEXT glDrawRangeElementsBaseVertexOES glDrawElementsInstancedBaseInstanceEXT glDrawElementsInstancedBaseVertexBaseInstanceEXT""".split():
    OFFSET[n] = ELEMENT
for n in """glVertexAttribPointer glVertexAttribIPointer glVertexAttribLPointer glVertexAttribPointerARB glVertexAttribIPointerEXT glVertexAttribLPointerEXT
glVertexPointer glColorPointer glNormalPointer glTexCoordPointer glSecondaryColorPointer glSecondaryColorPointerEXT glFogCoordPointer
glFogCoordPointerEXT glEdgeFlagPointer glIndexPointer glVertexPointerEXT glColorPointerEXT glNormalPointerEXT glTexCoordPointerEXT glIndexPointerEXT
glEdgeFlagPointerEXT""".split():
    OFFSET[n] = ARRAY
for n in "glDrawArraysIndirect glDrawElementsIndirect glMultiDrawArraysIndirect glMultiDrawElementsIndirect glMultiDrawArraysIndirectEXT glMultiDrawElementsIndirectEXT".split():
    OFFSET[n] = INDIRECT

# Converted by bridge.rs (arrays of pointers, of GLintptr, out-pointers to a pointer, callbacks): name -> signature (raw guest
# words as 'l'). The export is `nb_<name>`.
CUSTOM = {
    "glShaderSource": "iill:v", "glShaderSourceARB": "iill:v",
    "glCreateShaderProgramv": "iil:i", "glCreateShaderProgramvEXT": "iil:i",
    "glTransformFeedbackVaryings": "iili:v", "glTransformFeedbackVaryingsEXT": "iili:v",
    "glGetUniformIndices": "iill:v", "glCompileShaderIncludeARB": "iill:v",
    "glMultiDrawElements": "ilili:v", "glMultiDrawElementsEXT": "ilili:v",
    "glMultiDrawElementsBaseVertex": "ililil:v", "glMultiDrawElementsBaseVertexEXT": "ililil:v",
    "glGetPointerv": "il:v", "glGetPointervKHR": "il:v", "glGetPointervEXT": "il:v",
    "glGetBufferPointerv": "iil:v", "glGetBufferPointervARB": "iil:v", "glGetBufferPointervOES": "iil:v",
    "glGetNamedBufferPointerv": "iil:v", "glGetNamedBufferPointervEXT": "iil:v",
    "glGetVertexAttribPointerv": "iil:v", "glGetVertexAttribPointervARB": "iil:v", "glGetVertexAttribPointervNV": "iil:v",
    "glGetPointeri_vEXT": "iil:v", "glGetPointerIndexedvEXT": "iil:v",
    "glGetVertexArrayPointervEXT": "iil:v", "glGetVertexArrayPointeri_vEXT": "iiil:v",
    "glBindBuffersRange": "iiilll:v", "glBindVertexBuffers": "iilll:v", "glVertexArrayVertexBuffers": "iiilll:v",
    "glDebugMessageCallback": "ll:v", "glDebugMessageCallbackARB": "ll:v", "glDebugMessageCallbackKHR": "ll:v", "glDebugMessageCallbackAMD": "ll:v",
}
SKIP_SUFFIX = ("IBM", "INTEL", "SUN")

SCALAR = {
    "GLenum": "i", "GLbitfield": "i", "GLuint": "i", "GLint": "i", "GLsizei": "i", "GLfixed": "i", "GLhandleARB": "i",
    "GLboolean": "b", "GLubyte": "b", "GLbyte": "c", "GLchar": "c", "GLshort": "s", "GLushort": "h", "GLhalf": "h", "GLhalfNV": "h",
    "GLfloat": "f", "GLclampf": "f", "GLdouble": "d", "GLclampd": "d",
    "GLint64": "j", "GLuint64": "j", "GLint64EXT": "j", "GLuint64EXT": "j",
    "GLintptr": "l", "GLsizeiptr": "l", "GLintptrARB": "l", "GLsizeiptrARB": "l", "GLsync": "l", "GLvdpauSurfaceNV": "l",
    "u32": "i", "i32": "i", "isize": "l", "usize": "l", "i64": "j", "u64": "j", "u8": "b", "i8": "c", "u16": "h", "i16": "s", "f32": "f", "f64": "d",
}


def arg_char(ty):
    ty = ty.strip()
    if ty.startswith("*"):
        return "n"
    if ty.startswith("GLDEBUGPROC") or ty == "GLVULKANPROCNV":
        return "l"
    if ty.startswith("GLeglImageOES") or ty.startswith("GLeglClientBufferEXT"):
        return "l"
    return SCALAR.get(ty)


def ret_char(ty):
    if ty is None:
        return "v"
    ty = ty.strip()
    if ty.startswith("*"):
        return "P"
    c = SCALAR.get(ty)
    if c in ("i", "b", "c", "h", "s"):
        return "i"
    if c in ("f", "d", "l", "j"):
        return c
    return None


def parse_entry():
    s = open(ENTRY).read()
    out = []
    for m in re.finditer(r'pub unsafe extern "system" fn (\w+)\(([^)]*)\)\s*(?:-> ([^{]+))?\{\n(.*)', s):
        name, params, ret, body = m.groups()
        if "unimplemented(" in body:
            continue
        ps = []
        for p in params.split(", ") if params.strip() else []:
            pn, pt = p.split(": ", 1)
            ps.append((pn, pt))
        out.append((name, ps, ret.strip() if ret else None))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sigs, offsets, omitted = [], [], []
    for name, ps, ret in parse_entry():
        if name.endswith(SKIP_SUFFIX):
            continue
        if name in CUSTOM:
            sigs.append((name, CUSTOM[name], "nb_" + name))
            continue
        chars = [arg_char(t) for _, t in ps]
        r = ret_char(ret)
        bad = None
        if None in chars:
            bad = "argument type " + ", ".join(t for (_, t), c in zip(ps, chars) if c is None)
        elif r is None:
            bad = f"result type {ret}"
        elif sum(c in "fd" for c in chars) > 8:
            bad = "more floating point arguments than registers"
        if bad:
            omitted.append(f"{name}: {bad}")
            continue
        if name in OFFSET:
            k = max(i for i, c in enumerate(chars) if c == "n")
            chars[k] = "l"
            offsets.append((name, ps, ret, k, OFFSET[name]))
            sigs.append((name, "".join(chars) + ":" + r, "nb_" + name))
            continue
        sigs.append((name, "".join(chars) + ":" + r, None))
    egl = open(EGL).read()
    block = egl[egl.index("pub const SIGNATURES"):]
    egl_sigs = re.findall(r'\("(\w+)", "([^"]*)"\)', block)
    for n, s in egl_sigs:
        sigs.append((n, s, None))
    glx = open(GLX).read()
    for n, s, e in re.findall(r'\("(\w+)", "([^"]*)", "(\w*)"\)', glx[glx.index("pub const SIGNATURES"):]):
        sigs.append((n, s, e or None))
    vk = []
    if os.path.exists(VULKAN):
        for line in open(VULKAN):
            w = line.split()
            if len(w) >= 2:
                vk.append(w[0])
                sigs.append((w[0], w[1], w[2] if len(w) > 2 else None))
    with open(os.path.join(OUT, "sigs.txt"), "w") as f:
        for n, s, e in sigs:
            if s.startswith(":"):
                s = "v" + s
            f.write(f"{n} {s}{' ' + e if e else ''}\n")
    with open(os.path.join(OUT, "omitted.txt"), "w") as f:
        f.write("\n".join(omitted) + "\n")
    with open(os.path.join(OUT, "offsets.rs"), "w") as f:
        f.write("// @generated by gen.py: do not edit.\n// The GL commands whose last pointer argument is an offset while a buffer is bound (bridge.rs).\n")
        f.write("#![allow(non_snake_case, clippy::all, clippy::undocumented_unsafe_blocks, missing_docs)]\n")
        f.write("use gl_core::types::*;\nuse std::ffi::c_void;\n\n")
        for name, ps, ret, k, binding in offsets:
            params = ", ".join(f"{pn}: {'u32' if i == k else pt}" for i, (pn, pt) in enumerate(ps))
            const = "*const c_void" if "const" in ps[k][1] else "*mut c_void"
            args = ", ".join(f"crate::bridge::offset({pn}, {binding:#x}) as {ps[k][1]}" if i == k else pn for i, (pn, _) in enumerate(ps))
            rt = f" -> {ret}" if ret else ""
            f.write(f"#[no_mangle]\npub unsafe extern \"C\" fn nb_{name}({params}){rt} {{ unsafe {{ gl_api::gen::entry::{name}({args}) }} }}\n")
            del const
    print(f"{len(sigs)} functions ({len(offsets)} with offsets, {len(vk)} Vulkan), {len(omitted)} omitted", file=sys.stderr)


if __name__ == "__main__":
    main()
