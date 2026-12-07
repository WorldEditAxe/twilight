//! Tests of the transform feedback objects: names, the begin / end / pause / resume state machine, the per-object
//! buffer bindings, the DSA commands, the queries and the `glDrawTransformFeedback*` validation.

use super::program::TestProgram;
use super::*;
use crate::buffers::BufRef;
use crate::context::test_context;
use crate::Context;

/// A program with one buffer of `stride` bytes (hooked into the context for the tests).
fn with_program(c: &mut Context, strides: &[u32]) {
    c.xfb.test_program = Some(TestProgram {
        info: Some(XfbProgramInfo { program: 1, strides: strides.to_vec(), bindings: None }),
        varyings: vec![XfbVarying { name: "v".into(), size: 1, ty: GL_FLOAT_VEC4 }],
        stored: None,
    });
}

fn buffer(c: &mut Context) -> u32 {
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_COPY_WRITE_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_COPY_WRITE_BUFFER), 256, None, GL_STATIC_DRAW).unwrap();
    b
}

fn xfb(c: &mut Context) -> u32 {
    let x = c.gen_transform_feedbacks(1).unwrap()[0];
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, x).unwrap();
    x
}

fn int(c: &mut Context, pname: u32) -> i64 {
    let v = c.get(pname).unwrap();
    let mut o = [0i64];
    v.write_i64(&mut o);
    o[0]
}

#[test]
fn object_names_and_binding() {
    let (mut c, _) = test_context();
    assert_eq!(c.gen_transform_feedbacks(-1).unwrap_err().code, GL_INVALID_VALUE);
    let names = c.gen_transform_feedbacks(2).unwrap();
    assert_eq!(names, vec![1, 2]);
    assert!(!c.is_transform_feedback(1));
    assert_eq!(c.bind_transform_feedback(GL_ARRAY_BUFFER, 1).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, 9).unwrap_err().code, GL_INVALID_OPERATION);
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, 1).unwrap();
    assert!(c.is_transform_feedback(1));
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_BINDING), 1);
    let d = c.create_transform_feedbacks(1).unwrap()[0];
    assert!(c.is_transform_feedback(d));
    c.delete_transform_feedbacks(&[1, 99]).unwrap();
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_BINDING), 0);
    assert!(!c.is_transform_feedback(1));
    // Object 0 is the default one: it can always be bound again.
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, 0).unwrap();
}

#[test]
fn begin_end_pause_resume() {
    let (mut c, _) = test_context();
    // No program with varyings, or no buffer bound for a captured binding.
    assert_eq!(c.begin_transform_feedback(GL_POINTS).unwrap_err().code, GL_INVALID_OPERATION);
    with_program(&mut c, &[16, 0, 8]);
    assert_eq!(c.begin_transform_feedback(GL_QUADS).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.begin_transform_feedback(GL_TRIANGLES).unwrap_err().code, GL_INVALID_OPERATION);
    let b0 = buffer(&mut c);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0).unwrap();
    // Binding 1 has stride 0 (not captured): no buffer needed. Binding 2 needs one.
    assert_eq!(c.begin_transform_feedback(GL_TRIANGLES).unwrap_err().code, GL_INVALID_OPERATION);
    let b2 = buffer(&mut c);
    c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, 2, b2, 16, 32).unwrap();
    c.begin_transform_feedback(GL_TRIANGLES).unwrap();
    assert!(c.xfb.current().active && !c.xfb.current().paused);
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_ACTIVE), 1);
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_PAUSED), 0);
    assert!(c.xfb_unpaused());
    assert_eq!(c.xfb.current().session, 1);
    assert_eq!(c.xfb.current().program, 1);
    assert_eq!(c.begin_transform_feedback(GL_TRIANGLES).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.resume_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    c.pause_transform_feedback().unwrap();
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_PAUSED), 1);
    assert!(!c.xfb_unpaused());
    assert_eq!(c.pause_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    // A paused object can be unbound; its state stays.
    let x = xfb(&mut c);
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_ACTIVE), 0);
    assert_eq!(c.resume_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, 0).unwrap();
    c.resume_transform_feedback().unwrap();
    // Active and not paused: no rebind, no delete of the active object, no buffer changes.
    assert_eq!(c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, x).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0, 0, 16).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_buffer_offset_ext(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0, 0).unwrap_err().code, GL_INVALID_OPERATION);
    c.bind_buffer_base(GL_UNIFORM_BUFFER, 0, b0).unwrap();
    c.end_transform_feedback().unwrap();
    assert!(c.xfb.current().ever_ended);
    assert_eq!(c.end_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.pause_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    // A second capture of the same object.
    c.begin_transform_feedback(GL_POINTS).unwrap();
    assert_eq!(c.xfb.current().session, 2);
    c.end_transform_feedback().unwrap();
    // Deleting an active object is an error and deletes none of the named objects.
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, x).unwrap();
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0).unwrap();
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 2, b2).unwrap();
    c.begin_transform_feedback(GL_LINES).unwrap();
    let y = c.gen_transform_feedbacks(1).unwrap()[0];
    assert_eq!(c.delete_transform_feedbacks(&[y, x]).unwrap_err().code, GL_INVALID_OPERATION);
    assert!(c.xfb.objects.is_object(y));
    c.end_transform_feedback().unwrap();
    c.delete_transform_feedbacks(&[y, x]).unwrap();
}

#[test]
fn resume_requires_the_program_or_pipeline_of_begin() {
    // GL 4.6 section 13.2.2: glResumeTransformFeedback is INVALID_OPERATION when the program used by the object is not
    // current, or its pipeline is not bound, has changed stage bindings or is overridden by a program.
    let (mut c, _) = test_context();
    with_program(&mut c, &[16]);
    let b0 = buffer(&mut c);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0).unwrap();
    c.programs.current_program = 5;
    c.begin_transform_feedback(GL_POINTS).unwrap();
    assert_eq!(c.xfb.current().program_bindings[0], 5);
    c.pause_transform_feedback().unwrap();
    c.programs.current_program = 6;
    assert_eq!(c.resume_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    assert!(c.xfb.current().paused);
    // A pipeline bound meanwhile does not matter while the program still overrides it.
    c.programs.current_program = 5;
    c.programs.current_pipeline = 9;
    c.resume_transform_feedback().unwrap();
    c.end_transform_feedback().unwrap();
    // Capture from a pipeline: a program overriding it, or another pipeline, is an error.
    c.programs.current_program = 0;
    c.begin_transform_feedback(GL_POINTS).unwrap();
    c.pause_transform_feedback().unwrap();
    c.programs.current_program = 5;
    assert_eq!(c.resume_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    c.programs.current_program = 0;
    c.programs.current_pipeline = 0;
    assert_eq!(c.resume_transform_feedback().unwrap_err().code, GL_INVALID_OPERATION);
    c.programs.current_pipeline = 9;
    c.resume_transform_feedback().unwrap();
    c.end_transform_feedback().unwrap();
    c.programs.current_pipeline = 0;
}

#[test]
fn separate_binding_points_of_the_program() {
    let (mut c, _) = test_context();
    c.xfb.test_program = Some(TestProgram {
        info: Some(XfbProgramInfo { program: 1, strides: vec![16, 16], bindings: Some(vec![3, 1]) }),
        ..Default::default()
    });
    let b = buffer(&mut c);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 3, b).unwrap();
    assert_eq!(c.begin_transform_feedback(GL_POINTS).unwrap_err().code, GL_INVALID_OPERATION);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 1, b).unwrap();
    c.begin_transform_feedback(GL_POINTS).unwrap();
}

#[test]
fn buffer_bindings_are_per_object() {
    let (mut c, _) = test_context();
    let (b1, b2) = (buffer(&mut c), buffer(&mut c));
    c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, 1, b1, 8, 64).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_TRANSFORM_FEEDBACK_BUFFER, 1).unwrap().name, b1);
    // The default object holds them; another object starts unbound.
    let x = xfb(&mut c);
    assert!(c.indexed_buffer_binding(GL_TRANSFORM_FEEDBACK_BUFFER, 1).is_none());
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b2).unwrap();
    assert_eq!(c.get_indexed(GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 0).unwrap().as_slice(), &[Value::Int(i64::from(b2))]);
    assert_eq!(c.get_indexed(GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 1).unwrap().as_slice(), &[Value::Int(0)]);
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, 0).unwrap();
    assert_eq!(c.get_indexed(GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 0).unwrap().as_slice(), &[Value::Int(0)]);
    assert_eq!(c.get_indexed(GL_TRANSFORM_FEEDBACK_BUFFER_START, 1).unwrap().as_slice(), &[Value::Int(8)]);
    assert_eq!(c.get_indexed(GL_TRANSFORM_FEEDBACK_BUFFER_SIZE, 1).unwrap().as_slice(), &[Value::Int(64)]);
    assert_eq!(c.get_indexed(GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 4).unwrap_err().code, GL_INVALID_VALUE);
    // The generic binding is context state: the last one bound.
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING), i64::from(b2));
    // Queries by object.
    assert_eq!(c.get_transform_feedback_i_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 0).unwrap(), i64::from(b2));
    assert_eq!(c.get_transform_feedback_i64_v(0, GL_TRANSFORM_FEEDBACK_BUFFER_SIZE, 1).unwrap(), 64);
    assert_eq!(c.get_transform_feedback_i64_v(0, GL_TRANSFORM_FEEDBACK_BUFFER_START, 1).unwrap(), 8);
    // Whole-buffer bindings report size 0 through the 64-bit query.
    assert_eq!(c.get_transform_feedback_i64_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_SIZE, 0).unwrap(), 0);
    assert_eq!(c.get_transform_feedback_i_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_START, 0).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_transform_feedback_i64_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 0).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_transform_feedback_i_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 9).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_transform_feedback_i_v(77, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 0).unwrap_err().code, GL_INVALID_OPERATION);
    // A generated, never bound name is not queryable.
    let g = c.gen_transform_feedbacks(1).unwrap()[0];
    assert_eq!(c.get_transform_feedback_iv(g, GL_TRANSFORM_FEEDBACK_ACTIVE).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_transform_feedback_iv(x, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn dsa_buffer_bindings() {
    let (mut c, _) = test_context();
    let b = buffer(&mut c);
    let x = c.create_transform_feedbacks(1).unwrap()[0];
    c.transform_feedback_buffer_base(x, 2, b).unwrap();
    // The bound object (the default one) is untouched, and so is the generic binding.
    assert!(c.indexed_buffer_binding(GL_TRANSFORM_FEEDBACK_BUFFER, 2).is_none());
    assert_eq!(int(&mut c, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING), 0);
    assert_eq!(c.get_transform_feedback_i_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 2).unwrap(), i64::from(b));
    c.transform_feedback_buffer_range(x, 3, b, 4, 16).unwrap();
    assert_eq!(c.get_transform_feedback_i64_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_SIZE, 3).unwrap(), 16);
    // The default object is named by 0.
    c.transform_feedback_buffer_base(0, 1, b).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_TRANSFORM_FEEDBACK_BUFFER, 1).unwrap().name, b);
    // Errors: the object, the buffer (a non-buffer name is INVALID_VALUE here), the index, the range.
    assert_eq!(c.transform_feedback_buffer_base(55, 0, b).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.transform_feedback_buffer_base(x, 0, 999).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.transform_feedback_buffer_base(x, 4, b).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.transform_feedback_buffer_range(x, 0, b, 2, 16).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.transform_feedback_buffer_range(x, 0, b, 0, 0).unwrap_err().code, GL_INVALID_VALUE);
    // Unbinding.
    c.transform_feedback_buffer_base(x, 2, 0).unwrap();
    assert_eq!(c.get_transform_feedback_i_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 2).unwrap(), 0);
    // An active object's bindings cannot change.
    with_program(&mut c, &[16]);
    c.transform_feedback_buffer_base(x, 0, b).unwrap();
    c.bind_transform_feedback(GL_TRANSFORM_FEEDBACK, x).unwrap();
    c.begin_transform_feedback(GL_POINTS).unwrap();
    assert_eq!(c.transform_feedback_buffer_base(x, 0, b).unwrap_err().code, GL_INVALID_OPERATION);
    // (The failed command left the bound object and the generic binding as they were.)
    assert_eq!(c.xfb.bound, x);
    c.transform_feedback_buffer_base(0, 0, b).unwrap();
}

#[test]
fn deleting_a_buffer_unbinds_it_from_the_bound_object_only() {
    let (mut c, _) = test_context();
    let b = buffer(&mut c);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b).unwrap();
    let x = xfb(&mut c);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 1, b).unwrap();
    c.delete_buffers(&[b]);
    assert_eq!(c.get_transform_feedback_i_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 1).unwrap(), 0);
    // The default object still refers to the deleted (kept alive) buffer and reports its name.
    assert_eq!(c.get_transform_feedback_i_v(0, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 0).unwrap(), i64::from(b));
}

#[test]
fn varyings_validation() {
    let (mut c, _) = test_context();
    let names: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
    // Not a program.
    assert_eq!(c.transform_feedback_varyings(5, 2, &names, GL_INTERLEAVED_ATTRIBS).unwrap_err().code, GL_INVALID_VALUE);
    with_program(&mut c, &[16]);
    assert_eq!(c.transform_feedback_varyings(1, 2, &names, GL_POINTS).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.transform_feedback_varyings(1, -1, &names, GL_INTERLEAVED_ATTRIBS).unwrap_err().code, GL_INVALID_VALUE);
    let many: Vec<String> = (0..5).map(|i| format!("v{i}")).collect();
    assert_eq!(c.transform_feedback_varyings(1, 5, &many, GL_SEPARATE_ATTRIBS).unwrap_err().code, GL_INVALID_VALUE);
    c.transform_feedback_varyings(1, 5, &many, GL_INTERLEAVED_ATTRIBS).unwrap();
    // Separators and skips: interleaved only, with fewer separators than buffers.
    let sep: Vec<String> = ["a", "gl_NextBuffer", "b"].iter().map(|s| s.to_string()).collect();
    assert_eq!(c.transform_feedback_varyings(1, 3, &sep, GL_SEPARATE_ATTRIBS).unwrap_err().code, GL_INVALID_OPERATION);
    c.transform_feedback_varyings(1, 3, &sep, GL_INTERLEAVED_ATTRIBS).unwrap();
    assert_eq!(c.xfb.test_program.as_ref().unwrap().stored, Some((sep, GL_INTERLEAVED_ATTRIBS)));
    let skip: Vec<String> = vec!["gl_SkipComponents2".into()];
    assert_eq!(c.transform_feedback_varyings(1, 1, &skip, GL_SEPARATE_ATTRIBS).unwrap_err().code, GL_INVALID_OPERATION);
    c.transform_feedback_varyings(1, 1, &skip, GL_INTERLEAVED_ATTRIBS).unwrap();
    let four: Vec<String> = vec!["gl_NextBuffer".into(); 4];
    assert_eq!(c.transform_feedback_varyings(1, 4, &four, GL_INTERLEAVED_ATTRIBS).unwrap_err().code, GL_INVALID_OPERATION);
    // Only `count` names are used.
    c.transform_feedback_varyings(1, 1, &four, GL_INTERLEAVED_ATTRIBS).unwrap();
    // The linked varyings.
    let v = c.get_transform_feedback_varying(1, 0).unwrap();
    assert_eq!((v.name.as_str(), v.size, v.ty), ("v", 1, GL_FLOAT_VEC4));
    assert_eq!(c.get_transform_feedback_varying(1, 1).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_transform_feedback_varying(9, 0).unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn draw_validation_and_counts() {
    let (mut c, a) = test_context();
    let x = xfb(&mut c);
    assert_eq!(c.draw_xfb_source(77, 1, "glDrawTransformFeedback", 0).unwrap_err().code, GL_INVALID_VALUE);
    let g = c.gen_transform_feedbacks(1).unwrap()[0];
    assert_eq!(c.draw_xfb_source(g, 1, "glDrawTransformFeedback", 0).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.draw_xfb_source(x, 1, "glDrawTransformFeedback", 4).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.draw_xfb_source(x, -1, "glDrawTransformFeedback", 0).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.draw_xfb_source(x, 1, "glDrawTransformFeedback", 0).unwrap_err().code, GL_INVALID_OPERATION);
    with_program(&mut c, &[16]);
    let b = buffer(&mut c);
    c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b).unwrap();
    c.begin_transform_feedback(GL_POINTS).unwrap();
    // (The draw path adds the vertices of the capture.)
    c.xfb.current_mut().vertices = 12;
    c.end_transform_feedback().unwrap();
    assert_eq!(c.draw_xfb_source(x, 1, "glDrawTransformFeedback", 0).unwrap(), XfbDrawSource::Cpu { vertices: 12 });
    // Other streams carry no geometry.
    assert_eq!(c.draw_xfb_source(x, 1, "glDrawTransformFeedbackStream", 2).unwrap(), XfbDrawSource::Cpu { vertices: 0 });
    // The default object works through name 0, once it ended a capture.
    assert_eq!(c.draw_xfb_source(0, 1, "glDrawTransformFeedback", 0).unwrap_err().code, GL_INVALID_OPERATION);
    // A capture counted on the GPU: the end copies the counters.
    let counter = c.adapter.create_buffer(&gpu::BufferDesc { label: "t", size: 16, usage: gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC });
    c.begin_transform_feedback(GL_POINTS).unwrap();
    let session = c.xfb.current().session;
    c.xfb.current_mut().gpu_base = Some(GpuBase { buffer: counter, session });
    c.xfb.current_mut().vertices = 5;
    c.end_transform_feedback().unwrap();
    let counts = c.xfb.current().last_gpu_counts.expect("counts copied");
    assert_eq!(c.draw_xfb_source(x, 3, "glDrawTransformFeedbackInstanced", 0).unwrap(), XfbDrawSource::Gpu { counts, cpu: 5, stream: 0 });
    c.submit();
    let copies = a
        .submitted()
        .into_iter()
        .flat_map(|l| l.commands)
        .filter(|cmd| matches!(cmd, gpu::Command::CopyBufferToBuffer { src, dst, size: 16, .. } if *src == counter && *dst == counts))
        .count();
    assert_eq!(copies, 1);
    // A counter of an older session is not copied: the counts are dropped.
    c.begin_transform_feedback(GL_POINTS).unwrap();
    c.end_transform_feedback().unwrap();
    assert!(c.xfb.current().last_gpu_counts.is_none());
}
