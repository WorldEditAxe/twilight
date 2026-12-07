//! SPIR-V module parsing and module info (ports the GPU-free parts of test/spirv.test.ts); the compiled output is
//! checked against the TS frontend by the golden harness (crates/gl-shader-golden).
use gl_shader::spirv::{is_spirv_error, load_spirv_binary_check, spirv_module_info, spirv_words};

fn word(count: u32, op: u32) -> u32 {
    (count << 16) | op
}

/// header + OpEntryPoint Fragment %4 "main" + OpDecorate %7 SpecId 3
fn module() -> Vec<u32> {
    vec![0x0723_0203, 0x0001_0000, 0, 10, 0, word(5, 15), 4, 4, 0x6e69_616d, 0, word(4, 71), 7, 1, 3]
}

#[test]
fn module_info_lists_entry_points_and_spec_ids() {
    let info = spirv_module_info(&module()).unwrap();
    assert_eq!(info.entry_points.len(), 1);
    assert_eq!(info.entry_points[0].name, "main");
    assert_eq!(info.entry_points[0].model, 4);
    assert_eq!(info.spec_ids.iter().copied().collect::<Vec<_>>(), vec![3]);
}

#[test]
fn rejects_malformed_modules() {
    let e = spirv_module_info(&[1, 2, 3]).unwrap_err();
    assert!(is_spirv_error(&e));
    assert_eq!(e.message, "SPIR-V module is too short");
    let mut m = module();
    m[0] = 0x1234_5678;
    assert_eq!(spirv_module_info(&m).unwrap_err().message, "invalid SPIR-V magic number");
    let mut m = module();
    m[5] = word(0, 15);
    assert_eq!(spirv_module_info(&m).unwrap_err().message, "malformed instruction at word 5");
}

#[test]
fn binary_loading_handles_endianness_and_length() {
    let le: Vec<u8> = module().iter().flat_map(|w| w.to_le_bytes()).collect();
    let be: Vec<u8> = module().iter().flat_map(|w| w.to_be_bytes()).collect();
    assert_eq!(spirv_words(&le, None).unwrap(), module());
    assert_eq!(spirv_words(&be, None).unwrap(), module());
    assert_eq!(load_spirv_binary_check(&le[..7], None).unwrap_err(), "SPIR-V binary length is not a multiple of 4");
    assert!(load_spirv_binary_check(&le, None).is_ok());
}

/// Hostile modules (found by the fuzzer): a compile error, never a panic.
#[test]
fn stray_function_end_and_terminator_do_not_panic() {
    use gl_shader::spirv::compile_spirv;
    use gl_shader::translator::ShaderStage;
    let head = [0x0723_0203, 0x0001_0000, 0, 10, 0];
    for stray in [word(1, 56) /* OpFunctionEnd */, word(1, 253) /* OpReturn */] {
        let mut m = head.to_vec();
        m.push(word(5, 15));
        m.extend([4, 4, 0x6e69_616d, 0]);
        m.push(stray);
        let r = compile_spirv(&m, ShaderStage::Fragment, "main", &Default::default(), &Default::default());
        assert!(!r.ok);
    }
}
