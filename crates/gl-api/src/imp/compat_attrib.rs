//! Attribute stacks (TS `src/gl/compat/attrib-stacks.ts`, `glClientAttribDefaultEXT` of `context-ext.ts`): the C entry
//! implementations. State and logic: `gl_core::compat::attrib_stacks`. `glPushAttrib` / `glPopAttrib` are compiled
//! into display lists; the client attribute commands are not (the generator's tables).

use gl_core::types::*;
use gl_core::Context;

/// `glPushAttrib`.
pub fn glPushAttrib(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.push_attrib(mask);
    ctx.record(r);
}

/// `glPopAttrib`.
pub fn glPopAttrib(ctx: &mut Context) {
    let r = ctx.pop_attrib();
    ctx.record(r);
}

/// `glPushClientAttrib`.
pub fn glPushClientAttrib(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.push_client_attrib(mask);
    ctx.record(r);
}

/// `glPopClientAttrib`.
pub fn glPopClientAttrib(ctx: &mut Context) {
    let r = ctx.pop_client_attrib();
    ctx.record(r);
}

/// `glClientAttribDefaultEXT` (EXT_direct_state_access).
pub fn glClientAttribDefaultEXT(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.client_attrib_default_ext(mask);
    ctx.record(r);
}

/// `glPushClientAttribDefaultEXT` (EXT_direct_state_access).
pub fn glPushClientAttribDefaultEXT(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.push_client_attrib_default_ext(mask);
    ctx.record(r);
}
