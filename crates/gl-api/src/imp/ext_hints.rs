//! Hint-like vendor commands: GL_PGI_misc_hints (`glHintPGI`), GL_QCOM_tiled_rendering (`glStartTilingQCOM`,
//! `glEndTilingQCOM`), GL_QCOM_driver_control (the driver controls, of which there are none) and
//! GL_ARM_shader_core_properties (`glMaxActiveShaderCoresARM`). State and logic: `gl_core::legacy_hints`.

use gl_core::enums::*;
use gl_core::types::*;
use gl_core::Context;

fn done(ctx: &mut Context, r: gl_core::GlResult<()>) {
    ctx.record(r);
}

/// `glHintPGI`.
pub fn glHintPGI(ctx: &mut Context, target: GLenum, mode: GLint) {
    let r = ctx.hint_pgi(target, mode);
    done(ctx, r);
}

/// `glStartTilingQCOM`.
pub fn glStartTilingQCOM(ctx: &mut Context, x: GLuint, y: GLuint, width: GLuint, height: GLuint, preserveMask: GLbitfield) {
    let r = ctx.start_tiling_qcom(x, y, width, height, preserveMask);
    done(ctx, r);
}

/// `glEndTilingQCOM`.
pub fn glEndTilingQCOM(ctx: &mut Context, preserveMask: GLbitfield) {
    let r = ctx.end_tiling_qcom(preserveMask);
    done(ctx, r);
}

/// `glGetDriverControlsQCOM`: the driver has no controls.
///
/// # Safety
/// `num` is null or points to one value; `driverControls` is null or points to `size` values.
pub unsafe fn glGetDriverControlsQCOM(_ctx: &mut Context, num: *mut GLint, _size: GLsizei, _driverControls: *mut GLuint) {
    if !num.is_null() {
        // SAFETY: one value by the contract.
        unsafe { num.write(0) };
    }
}

/// `glGetDriverControlStringQCOM`: no control ID is valid.
///
/// # Safety
/// `length` is null or points to one value; `driverControlString` is null or points to `bufSize` bytes.
pub unsafe fn glGetDriverControlStringQCOM(ctx: &mut Context, driverControl: GLuint, _bufSize: GLsizei, _length: *mut GLsizei, _driverControlString: *mut GLchar) {
    let r = ctx.check_driver_control("glGetDriverControlStringQCOM", driverControl);
    done(ctx, r);
}

/// `glEnableDriverControlQCOM`: no control ID is valid.
pub fn glEnableDriverControlQCOM(ctx: &mut Context, driverControl: GLuint) {
    let r = ctx.check_driver_control("glEnableDriverControlQCOM", driverControl);
    done(ctx, r);
}

/// `glDisableDriverControlQCOM`: no control ID is valid.
pub fn glDisableDriverControlQCOM(ctx: &mut Context, driverControl: GLuint) {
    let r = ctx.check_driver_control("glDisableDriverControlQCOM", driverControl);
    done(ctx, r);
}

/// `glMaxActiveShaderCoresARM`.
pub fn glMaxActiveShaderCoresARM(ctx: &mut Context, count: GLuint) {
    let r = ctx.max_active_shader_cores_arm(count);
    done(ctx, r);
}
