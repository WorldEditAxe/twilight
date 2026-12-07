//! Tests of the vertex arrays: VAO objects and state, attribute formats, bindings, the per-VAO element buffer and
//! the current attribute values.

use super::current::unpack_p;
use super::*;
use crate::buffers::BufRef;
use crate::context::{test_context, test_context_with};
use crate::query::Value;
use crate::Context;

fn buf(c: &mut Context) -> u32 {
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_ARRAY_BUFFER), 256, None, GL_STATIC_DRAW).unwrap();
    b
}

fn vao(c: &mut Context) -> u32 {
    let v = c.gen_vertex_arrays(1).unwrap()[0];
    c.bind_vertex_array(v).unwrap();
    v
}

fn ints(v: &Values) -> Vec<i64> {
    let mut o = vec![0; v.len()];
    v.write_i64(&mut o);
    o
}

fn param(c: &Context, index: u32, pname: u32) -> i64 {
    ints(&c.get_vertex_attrib(index, pname, "t").unwrap())[0]
}

#[test]
fn vao_names_and_binding() {
    let (mut c, _) = test_context();
    assert_eq!(c.gen_vertex_arrays(-1).unwrap_err().code, GL_INVALID_VALUE);
    let names = c.gen_vertex_arrays(2).unwrap();
    assert_eq!(names, vec![1, 2]);
    // A generated name is not a vertex array until bound.
    assert!(!c.is_vertex_array(1));
    assert_eq!(c.bind_vertex_array(9).unwrap_err().code, GL_INVALID_OPERATION);
    c.bind_vertex_array(1).unwrap();
    assert!(c.is_vertex_array(1));
    assert_eq!(c.get(GL_VERTEX_ARRAY_BINDING).unwrap().as_slice(), &[Value::Int(1)]);
    // DSA creation makes the object at once.
    let d = c.create_vertex_arrays(1).unwrap()[0];
    assert!(c.is_vertex_array(d));
    // Deleting the bound array binds 0.
    c.delete_vertex_arrays(&[1, 77]);
    assert!(!c.is_vertex_array(1));
    assert_eq!(c.get(GL_VERTEX_ARRAY_BINDING).unwrap().as_slice(), &[Value::Int(0)]);
    assert_eq!(c.bind_vertex_array(1).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn core_profile_needs_a_bound_vao() {
    let (mut c, _) = test_context();
    let b = buf(&mut c);
    let _ = b;
    // State-setting commands fail with the default vertex array bound...
    assert_eq!(c.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 0, 0, false, false).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.vertex_attrib_format(0, 4, GL_FLOAT, false, 0, false, false).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_vertex_buffer(0, 0, 0, 16).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.vertex_attrib_binding(0, 1).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_vertex_attrib(0, GL_VERTEX_ATTRIB_ARRAY_SIZE, "glGetVertexAttribiv").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_vertex_attrib_pointer(0, GL_VERTEX_ATTRIB_ARRAY_POINTER).unwrap_err().code, GL_INVALID_OPERATION);
    // ...but enables and divisors list no error, and the current value is readable.
    c.enable_vertex_attrib_array(0, true).unwrap();
    c.vertex_attrib_divisor(1, 3).unwrap();
    assert_eq!(ints(&c.get_vertex_attrib(0, GL_CURRENT_VERTEX_ATTRIB, "t").unwrap()), vec![0, 0, 0, 1]);
    // DSA: name 0 is no vertex array in the core profile; a generated name is none before it is bound / created.
    assert_eq!(c.enable_vertex_array_attrib(0, 0, true).unwrap_err().code, GL_INVALID_OPERATION);
    let g = c.gen_vertex_arrays(1).unwrap()[0];
    assert_eq!(c.enable_vertex_array_attrib(g, 0, true).unwrap_err().code, GL_INVALID_OPERATION);
    let d = c.create_vertex_arrays(1).unwrap()[0];
    c.enable_vertex_array_attrib(d, 5, true).unwrap();
    assert_eq!(ints(&c.get_vertex_array_indexed_iv(d, 5, GL_VERTEX_ATTRIB_ARRAY_ENABLED).unwrap()), vec![1]);
}

#[test]
fn es_and_compat_default_vao() {
    for p in [Profile::Es, Profile::Compatibility] {
        let (mut c, _) = test_context_with(|a| {
            a.profile = p;
            a.api_gles = p == Profile::Es;
        });
        // Client arrays with vertex array object 0.
        c.vertex_attrib_pointer(2, 3, GL_FLOAT, false, 0, 0x1000, false, false).unwrap();
        let a = c.vertex.current_vao().attribs[2];
        assert_eq!(a.pointer, 0x1000);
        assert_eq!(c.vertex.current_vao().bindings[2].client, 0x1000);
        assert_eq!(c.get_vertex_attrib_pointer(2, GL_VERTEX_ATTRIB_ARRAY_POINTER).unwrap(), 0x1000);
        // ...but not with another vertex array object.
        vao(&mut c);
        assert_eq!(c.vertex_attrib_pointer(2, 3, GL_FLOAT, false, 0, 0x1000, false, false).unwrap_err().code, GL_INVALID_OPERATION);
    }
}

#[test]
fn es_restricts_format_commands_on_vao_0() {
    let (mut c, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(c.vertex_attrib_format(0, 4, GL_FLOAT, false, 0, false, false).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_vertex_buffer(0, 0, 0, 16).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.vertex_binding_divisor(0, 1).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.es_indirect_ok("glDrawArraysIndirect", false).unwrap_err().code, GL_INVALID_OPERATION);
    vao(&mut c);
    c.vertex_attrib_format(0, 4, GL_FLOAT, false, 0, false, false).unwrap();
    // A draw indirect buffer, and a buffer for each enabled array.
    assert_eq!(c.es_indirect_ok("glDrawArraysIndirect", false).unwrap_err().code, GL_INVALID_OPERATION);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_DRAW_INDIRECT_BUFFER, b).unwrap();
    c.es_indirect_ok("glDrawArraysIndirect", false).unwrap();
    c.enable_vertex_attrib_array(0, true).unwrap();
    assert_eq!(c.es_indirect_ok("glDrawArraysIndirect", false).unwrap_err().code, GL_INVALID_OPERATION);
    let a = buf(&mut c);
    c.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 0, 0, false, false).unwrap();
    let _ = a;
    c.es_indirect_ok("glDrawArraysIndirect", false).unwrap();
    assert_eq!(c.es_indirect_ok("glDrawElementsIndirect", true).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn attrib_pointer_state_and_queries() {
    let (mut c, _) = test_context();
    vao(&mut c);
    let b = buf(&mut c);
    c.vertex_attrib_pointer(3, 2, GL_UNSIGNED_BYTE, true, 0, 12, false, false).unwrap();
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_SIZE), 2);
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_TYPE), i64::from(GL_UNSIGNED_BYTE));
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED), 1);
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_INTEGER), 0);
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_LONG), 0);
    // The reported stride is the one given (0: tightly packed); the binding's is computed.
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_STRIDE), 0);
    assert_eq!(c.vertex.current_vao().bindings[3].stride, 2);
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING), i64::from(b));
    assert_eq!(param(&c, 3, GL_VERTEX_ATTRIB_BINDING), 3);
    assert_eq!(c.vertex.current_vao().bindings[3].offset, 12);
    assert_eq!(c.get_vertex_attrib_pointer(3, GL_VERTEX_ATTRIB_ARRAY_POINTER).unwrap(), 12);
    assert_eq!(c.get_vertex_array_indexed_64iv(c.vertex.bound, 3, GL_VERTEX_BINDING_OFFSET).unwrap(), 12);
    // I and L pointers.
    c.vertex_attrib_pointer(4, 3, GL_INT, false, 24, 0, true, false).unwrap();
    assert_eq!(param(&c, 4, GL_VERTEX_ATTRIB_ARRAY_INTEGER), 1);
    assert_eq!(param(&c, 4, GL_VERTEX_ATTRIB_ARRAY_STRIDE), 24);
    assert_eq!(c.vertex.current_vao().bindings[4].stride, 24);
    c.vertex_attrib_pointer(5, 2, GL_DOUBLE, false, 0, 0, false, true).unwrap();
    assert_eq!(param(&c, 5, GL_VERTEX_ATTRIB_ARRAY_LONG), 1);
    assert_eq!(c.vertex.current_vao().bindings[5].stride, 16);
    // Errors.
    assert_eq!(c.get_vertex_attrib(99, GL_VERTEX_ATTRIB_ARRAY_SIZE, "t").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_vertex_attrib(0, 0x1234, "t").unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_vertex_attrib_pointer(0, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_vertex_attrib_pointer(40, GL_VERTEX_ATTRIB_ARRAY_POINTER).unwrap_err().code, GL_INVALID_VALUE);
    // A client pointer without a buffer is an error in the core profile; offset 0 is fine.
    c.bind_buffer(GL_ARRAY_BUFFER, 0).unwrap();
    assert_eq!(c.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 0, 8, false, false).unwrap_err().code, GL_INVALID_OPERATION);
    c.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 0, 0, false, false).unwrap();
    assert_eq!(param(&c, 0, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING), 0);
}

#[test]
fn attrib_format_validation() {
    let (mut c, _) = test_context();
    vao(&mut c);
    let bgra = GL_BGRA as i32;
    let mut p = |size: i32, ty: u32, norm: bool, int: bool, long: bool| c.vertex_attrib_pointer(0, size, ty, norm, 0, 0, int, long).map_err(|e| e.code);
    assert_eq!(p(4, GL_FLOAT, false, false, false), Ok(()));
    assert_eq!(p(0, GL_FLOAT, false, false, false), Err(GL_INVALID_VALUE));
    assert_eq!(p(5, GL_FLOAT, false, false, false), Err(GL_INVALID_VALUE));
    assert_eq!(p(4, GL_FLOAT, false, true, false), Err(GL_INVALID_ENUM));
    assert_eq!(p(4, GL_DOUBLE, false, false, false), Ok(()));
    assert_eq!(p(4, GL_FLOAT, false, false, true), Err(GL_INVALID_ENUM));
    assert_eq!(p(4, GL_DOUBLE, false, false, true), Ok(()));
    assert_eq!(p(4, GL_INT, false, true, false), Ok(()));
    assert_eq!(p(4, GL_HALF_FLOAT, false, true, false), Err(GL_INVALID_ENUM));
    assert_eq!(p(3, GL_UNSIGNED_INT_10F_11F_11F_REV, false, false, false), Ok(()));
    assert_eq!(p(4, GL_UNSIGNED_INT_10F_11F_11F_REV, false, false, false), Err(GL_INVALID_OPERATION));
    // BGRA: unsigned byte or packed, normalized, not for the I and L variants.
    assert_eq!(p(bgra, GL_UNSIGNED_BYTE, true, false, false), Ok(()));
    assert_eq!(p(bgra, GL_UNSIGNED_BYTE, false, false, false), Err(GL_INVALID_OPERATION));
    assert_eq!(p(bgra, GL_FLOAT, true, false, false), Err(GL_INVALID_OPERATION));
    assert_eq!(p(bgra, GL_INT_2_10_10_10_REV, true, false, false), Ok(()));
    assert_eq!(p(bgra, GL_UNSIGNED_BYTE, true, true, false), Err(GL_INVALID_VALUE));
    assert_eq!(p(bgra, GL_DOUBLE, true, false, true), Err(GL_INVALID_VALUE));
    // Packed types need size 4 or BGRA.
    assert_eq!(p(4, GL_UNSIGNED_INT_2_10_10_10_REV, true, false, false), Ok(()));
    assert_eq!(p(3, GL_UNSIGNED_INT_2_10_10_10_REV, true, false, false), Err(GL_INVALID_OPERATION));
    assert_eq!(p(4, GL_FIXED, false, false, false), Ok(()));
    // Stride and index.
    let mut c2 = c;
    assert_eq!(c2.vertex_attrib_pointer(0, 4, GL_FLOAT, false, -1, 0, false, false).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c2.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 1 << 20, 0, false, false).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c2.vertex_attrib_pointer(32, 4, GL_FLOAT, false, 0, 0, false, false).unwrap_err().code, GL_INVALID_VALUE);
    // The packed byte size of a BGRA attribute is 4 bytes.
    c2.vertex_attrib_pointer(1, bgra, GL_UNSIGNED_BYTE, true, 0, 0, false, false).unwrap();
    assert_eq!(c2.vertex.current_vao().bindings[1].stride, 4);
    c2.vertex_attrib_pointer(1, 3, GL_UNSIGNED_INT_10F_11F_11F_REV, false, 0, 0, false, false).unwrap();
    assert_eq!(c2.vertex.current_vao().bindings[1].stride, 4);
}

#[test]
fn attrib_format_and_binding_commands() {
    let (mut c, _) = test_context();
    let v = vao(&mut c);
    c.vertex_attrib_format(2, 3, GL_SHORT, true, 40, false, false).unwrap();
    let a = c.vertex.current_vao().attribs[2];
    assert_eq!((a.size, a.ty, a.normalized, a.relative_offset, a.integer, a.long), (3, GL_SHORT, true, 40, false, false));
    assert_eq!(param(&c, 2, GL_VERTEX_ATTRIB_RELATIVE_OFFSET), 40);
    assert_eq!(c.vertex_attrib_format(2, 3, GL_SHORT, true, 2048, false, false).unwrap_err().code, GL_INVALID_VALUE);
    c.vertex_attrib_format(2, 2, GL_INT, false, 0, true, false).unwrap();
    assert!(c.vertex.current_vao().attribs[2].integer);
    c.vertex_attrib_format(2, 2, GL_DOUBLE, false, 8, false, true).unwrap();
    assert!(c.vertex.current_vao().attribs[2].long);
    c.vertex_array_attrib_format(v, 7, 4, GL_FLOAT, false, 4, false, false).unwrap();
    assert_eq!(c.vertex.vao(v).unwrap().attribs[7].relative_offset, 4);
    // Attribute binding.
    c.vertex_attrib_binding(2, 9).unwrap();
    assert_eq!(param(&c, 2, GL_VERTEX_ATTRIB_BINDING), 9);
    assert_eq!(c.vertex_attrib_binding(2, 32).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.vertex_attrib_binding(32, 0).unwrap_err().code, GL_INVALID_VALUE);
    c.vertex_array_attrib_binding(v, 3, 1).unwrap();
    assert_eq!(c.vertex.vao(v).unwrap().attribs[3].binding, 1);
    // Divisors.
    c.vertex_binding_divisor(9, 4).unwrap();
    assert_eq!(param(&c, 2, GL_VERTEX_ATTRIB_ARRAY_DIVISOR), 4);
    assert_eq!(c.vertex_binding_divisor(32, 1).unwrap_err().code, GL_INVALID_VALUE);
    c.vertex_array_binding_divisor(v, 1, 7).unwrap();
    assert_eq!(c.vertex.vao(v).unwrap().bindings[1].divisor, 7);
    // glVertexAttribDivisor also binds the attribute to the binding of the same index.
    c.vertex_attrib_divisor(2, 2).unwrap();
    assert_eq!(param(&c, 2, GL_VERTEX_ATTRIB_BINDING), 2);
    assert_eq!(param(&c, 2, GL_VERTEX_ATTRIB_ARRAY_DIVISOR), 2);
    assert_eq!(c.vertex_attrib_divisor(32, 1).unwrap_err().code, GL_INVALID_VALUE);
    // glGetVertexArrayIndexediv: restricted pnames, index range.
    assert_eq!(c.get_vertex_array_indexed_iv(v, 2, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_vertex_array_indexed_iv(v, 40, GL_VERTEX_ATTRIB_ARRAY_SIZE).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_vertex_array_indexed_64iv(v, 2, GL_VERTEX_ATTRIB_ARRAY_SIZE).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn vertex_buffer_bindings() {
    let (mut c, _) = test_context();
    let v = vao(&mut c);
    let b = buf(&mut c);
    c.bind_vertex_buffer(1, b, 16, 32).unwrap();
    let bd = c.vertex.current_vao().bindings[1];
    assert_eq!((bd.buffer, bd.offset, bd.stride, bd.client), (b, 16, 32, 0));
    assert_eq!(c.bind_vertex_buffer(32, b, 0, 4).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_vertex_buffer(1, b, -1, 4).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_vertex_buffer(1, b, 0, -4).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_vertex_buffer(1, b, 0, 1 << 20).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_vertex_buffer(1, 999, 0, 4).unwrap_err().code, GL_INVALID_OPERATION);
    // Unchanged after errors.
    assert_eq!(c.vertex.current_vao().bindings[1].offset, 16);
    // A generated buffer name is a buffer for these commands.
    let g = c.gen_buffers(1).unwrap()[0];
    c.vertex_array_vertex_buffer(v, 2, g, 0, 8).unwrap();
    assert!(c.is_buffer(g));
    // Several at once: an invalid entry is skipped with its error, the others are bound.
    let r = c.bind_vertex_buffers(4, 3, Some(&[b, 999, g]), Some(&[0, 0, 8]), Some(&[4, 4, 4]));
    assert!(r.is_ok());
    assert_eq!(c.get_error(), GL_INVALID_OPERATION);
    let vb = &c.vertex.current_vao().bindings;
    assert_eq!((vb[4].buffer, vb[5].buffer, vb[6].buffer, vb[6].offset), (b, 0, g, 8));
    assert_eq!(c.bind_vertex_buffers(30, 3, None, None, None).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_vertex_buffers(0, -1, None, None, None).unwrap_err().code, GL_INVALID_VALUE);
    // Null buffers unbind and reset the stride to 16.
    c.bind_vertex_buffers(4, 2, None, None, None).unwrap();
    let vb = &c.vertex.current_vao().bindings;
    assert_eq!((vb[4].buffer, vb[4].stride, vb[5].offset), (0, 16, 0));
    c.vertex_array_vertex_buffers(v, 0, 1, Some(&[b]), Some(&[4]), Some(&[8])).unwrap();
    assert_eq!(c.vertex.vao(v).unwrap().bindings[0].offset, 4);
}

#[test]
fn deleted_buffers_read_as_unbound() {
    let (mut c, _) = test_context();
    vao(&mut c);
    let b = buf(&mut c);
    c.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 0, 0, false, false).unwrap();
    c.bind_buffer(GL_ELEMENT_ARRAY_BUFFER, b).unwrap();
    let other = vao(&mut c);
    // Another vertex array object bound the same buffer, but only the current one of the deleting context is
    // unbound (GL 4.6 section 5.1.2); the other one keeps the (deleted, still alive) buffer and reports its name.
    c.bind_vertex_array(other).unwrap();
    c.vertex_attrib_pointer(1, 4, GL_FLOAT, false, 0, 0, false, false).unwrap();
    c.delete_buffers(&[b]);
    assert_eq!(param(&c, 1, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING), 0);
    assert_eq!(c.vertex.current_vao().bindings[1].buffer, 0);
    c.bind_vertex_array(1).unwrap();
    assert_eq!(param(&c, 0, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING), i64::from(b));
    assert_eq!(c.get(GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(b))]);
    assert_eq!(c.get_vertex_array_iv(1, GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(b))]);
    // The last reference going releases the kept buffer.
    c.delete_vertex_arrays(&[1]);
    assert!(c.share.lock().buffers.iter().all(|(n, _)| n < super::KEPT_BUFFER_BASE));
}

#[test]
fn element_buffer_is_per_vao() {
    let (mut c, _) = test_context();
    let e1 = c.gen_buffers(1).unwrap()[0];
    let e2 = c.gen_buffers(1).unwrap()[0];
    let v1 = vao(&mut c);
    c.bind_buffer(GL_ELEMENT_ARRAY_BUFFER, e1).unwrap();
    let v2 = vao(&mut c);
    assert_eq!(c.get(GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(0)]);
    c.bind_buffer(GL_ELEMENT_ARRAY_BUFFER, e2).unwrap();
    assert_eq!(c.get(GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(e2))]);
    c.bind_vertex_array(v1).unwrap();
    assert_eq!(c.get(GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(e1))]);
    assert_eq!(c.get_vertex_array_iv(v2, GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(e2))]);
    // glBufferData through the element target uses the bound array's buffer.
    c.buffer_data(BufRef::Target(GL_ELEMENT_ARRAY_BUFFER), 16, None, GL_STATIC_DRAW).unwrap();
    assert_eq!(c.buffer_parameter(BufRef::Target(GL_ELEMENT_ARRAY_BUFFER), GL_BUFFER_SIZE).unwrap(), 16);
    // DSA.
    c.vertex_array_element_buffer(v2, e1).unwrap();
    assert_eq!(c.get_vertex_array_iv(v2, GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(e1))]);
    assert_eq!(c.vertex_array_element_buffer(v2, 999).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_vertex_array_iv(v2, GL_ARRAY_BUFFER_BINDING).unwrap_err().code, GL_INVALID_ENUM);
    // Deleting the bound array: the default's (unused) element buffer is what is bound afterwards.
    c.delete_vertex_arrays(&[v1]);
    assert_eq!(c.get(GL_ELEMENT_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(0)]);
}

#[test]
fn current_attrib_kinds_round_trip() {
    let (mut c, _) = test_context();
    // Initial value (0, 0, 0, 1).
    let cur = |c: &Context, i: u32| c.get_vertex_attrib(i, GL_CURRENT_VERTEX_ATTRIB, "t").unwrap();
    assert_eq!(ints(&cur(&c, 3)), vec![0, 0, 0, 1]);
    c.set_attrib_float(3, &[1.5, 2.0], 2).unwrap();
    let mut f = [0f32; 4];
    cur(&c, 3).write_f32(&mut f);
    assert_eq!(f, [1.5, 2.0, 0.0, 1.0]);
    // Rounded to float.
    c.set_attrib_float(3, &[0.1], 1).unwrap();
    cur(&c, 3).write_f64(&mut [0f64; 4]);
    let mut d = [0f64; 4];
    cur(&c, 3).write_f64(&mut d);
    assert_eq!(d[0], f64::from(0.1f32));
    // Integers keep their bits.
    c.set_attrib_int(4, &[-5, 7, 9, 11], 4).unwrap();
    assert_eq!(ints(&cur(&c, 4)), vec![-5, 7, 9, 11]);
    c.set_attrib_uint(4, &[u32::MAX, 1], 2).unwrap();
    assert_eq!(ints(&cur(&c, 4)), vec![i64::from(u32::MAX), 1, 0, 1]);
    assert!(matches!(c.current_attrib(4), CurrentAttrib::Uint(_)));
    // Doubles are exact.
    c.set_attrib_double(5, &[1.0 / 3.0, 2.0, 3.0], 3, "glVertexAttribL3dv").unwrap();
    cur(&c, 5).write_f64(&mut d);
    assert_eq!(d, [1.0 / 3.0, 2.0, 3.0, 1.0]);
    assert_eq!(c.current_attrib_doubles(5), [1.0 / 3.0, 2.0, 3.0, 1.0]);
    assert_eq!(c.current_attrib_doubles(4), [f64::from(u32::MAX), 1.0, 0.0, 1.0]);
    // Invalid indices.
    assert_eq!(c.set_attrib_float(32, &[1.0], 1).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.set_attrib_double(99, &[1.0], 1, "glVertexAttribL1d").unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn normalized_current_values() {
    let (mut c, _) = test_context();
    fn read(c: &Context) -> [f32; 4] {
        let mut f = [0f32; 4];
        c.get_vertex_attrib(1, GL_CURRENT_VERTEX_ATTRIB, "t").unwrap().write_f32(&mut f);
        f
    }
    c.set_attrib_normalized(1, [255.0, 0.0, 51.0, 255.0], 255.0, false).unwrap();
    assert_eq!(read(&c), [1.0, 0.0, 0.2, 1.0]);
    // Signed values clamp at -1: -128 / 127 < -1.
    c.set_attrib_normalized(1, [-128.0, 127.0, 0.0, -127.0], 127.0, true).unwrap();
    assert_eq!(read(&c), [-1.0, 1.0, 0.0, -1.0]);
    c.set_attrib_normalized(1, [65535.0, 0.0, 0.0, 0.0], 65535.0, false).unwrap();
    assert_eq!(read(&c)[0], 1.0);
}

#[test]
fn packed_current_values() {
    // 2_10_10_10 unsigned: x = 1023, y = 512, z = 0, w = 3.
    let v = 1023 | (512 << 10) | (3 << 30);
    let u = unpack_p(GL_UNSIGNED_INT_2_10_10_10_REV, true, v, 4);
    assert_eq!(u, [1.0, 512.0 / 1023.0, 0.0, 1.0]);
    let u = unpack_p(GL_UNSIGNED_INT_2_10_10_10_REV, false, v, 4);
    assert_eq!(u, [1023.0, 512.0, 0.0, 3.0]);
    // Signed: x = -1 (0x3ff), y = -512 (0x200), w = -2 (2).
    let v = 0x3ff | (0x200 << 10) | (2 << 30);
    let s = unpack_p(GL_INT_2_10_10_10_REV, false, v, 4);
    assert_eq!(s, [-1.0, -512.0, 0.0, -2.0]);
    let s = unpack_p(GL_INT_2_10_10_10_REV, true, v, 4);
    assert_eq!(s, [-1.0 / 511.0, -1.0, 0.0, -1.0]);
    // Components beyond n keep the default (0, 0, 0, 1).
    let s = unpack_p(GL_UNSIGNED_INT_2_10_10_10_REV, false, 5 | (6 << 10), 2);
    assert_eq!(s, [5.0, 6.0, 0.0, 1.0]);
    // 10F_11F_11F: r = 1.0 (0x3c0 in 6-bit mantissa: exponent 15), g = b = 0.
    let r = unpack_p(GL_UNSIGNED_INT_10F_11F_11F_REV, false, 15 << 6, 3);
    assert_eq!(r, [1.0, 0.0, 0.0, 1.0]);

    let (mut c, _) = test_context();
    c.vertex_attrib_p(2, 4, GL_UNSIGNED_INT_2_10_10_10_REV, true, 1023 | (3 << 30)).unwrap();
    let mut f = [0f32; 4];
    c.get_vertex_attrib(2, GL_CURRENT_VERTEX_ATTRIB, "t").unwrap().write_f32(&mut f);
    assert_eq!(f, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(c.vertex_attrib_p(2, 4, GL_FLOAT, false, 0).unwrap_err().code, GL_INVALID_ENUM);
    // 10F_11F_11F: one to three components only.
    assert_eq!(c.vertex_attrib_p(2, 4, GL_UNSIGNED_INT_10F_11F_11F_REV, false, 0).unwrap_err().code, GL_INVALID_ENUM);
    c.vertex_attrib_p(2, 3, GL_UNSIGNED_INT_10F_11F_11F_REV, false, 15 << 6).unwrap();
    assert_eq!(c.vertex_attrib_p(40, 1, GL_INT_2_10_10_10_REV, false, 0).unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn ff_slots_and_initial_current_values() {
    assert_eq!(ff_attrib::COLOR, 32);
    assert_eq!(ff_attrib::NORMAL, 34);
    assert_eq!(ff_attrib::TEXCOORD0, 36);
    assert_eq!(ff_attrib::EDGE_FLAG, 44);
    assert_eq!(VAO_ATTRIB_SLOTS, 50);
    assert_eq!(ff_attrib::TANGENT, 46);
    assert_eq!(ff_attrib::MATRIX_INDEX, 49);
    let (c, _) = test_context();
    assert_eq!(c.current_attrib(ff_attrib::NORMAL), CurrentAttrib::Float([0.0, 0.0, 1.0, 1.0]));
    assert_eq!(c.current_attrib(ff_attrib::COLOR), CurrentAttrib::Float([1.0; 4]));
    assert_eq!(c.current_attrib(ff_attrib::COLOR_INDEX), CurrentAttrib::Float([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(c.current_attrib(ff_attrib::EDGE_FLAG), CurrentAttrib::Float([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(c.current_attrib(7), CurrentAttrib::Float([0.0, 0.0, 0.0, 1.0]));
    // (One more slot: the conventional vertex array.)
    assert_eq!(c.vertex.current_vao().attribs.len(), VAO_SLOTS);
    assert_eq!(c.vertex.current_vao().attribs[40].binding, 40);
}

#[test]
fn indexed_vertex_binding_queries() {
    let (mut c, _) = test_context();
    vao(&mut c);
    let b = buf(&mut c);
    c.bind_vertex_buffer(3, b, 8, 12).unwrap();
    c.vertex_binding_divisor(3, 2).unwrap();
    let get = |c: &mut Context, p, i| c.get_indexed(p, i).map(|v| ints(&v)[0]);
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_BUFFER, 3), Ok(i64::from(b)));
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_OFFSET, 3), Ok(8));
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_STRIDE, 3), Ok(12));
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_DIVISOR, 3), Ok(2));
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_STRIDE, 4), Ok(16));
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_OFFSET, 32).unwrap_err().code, GL_INVALID_VALUE);
    c.delete_buffers(&[b]);
    assert_eq!(get(&mut c, GL_VERTEX_BINDING_BUFFER, 3), Ok(0));
}
