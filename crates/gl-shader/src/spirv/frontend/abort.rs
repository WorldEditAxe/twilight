//! `OpAbortKHR` (SPV_KHR_abort): the invocation stops, and the message it gives is kept for the application to read from
//! the lost device (`vkGetDeviceFaultDebugInfoKHR`).
//!
//! The message is stored, laid out by the explicit offsets and strides of the message type, in a buffer of the device that
//! the embedder binds and declares (the enable `abort`): `_wfault_reserve(words)` takes a frame of that many words (the
//! first word of the frame, or `0xffffffff` when the buffer is full), `_wfault_st(word, value)`, `_wfault_and(word, mask)`
//! and `_wfault_or(word, bits)` are the accessors of a raw block (see `raw.rs`). A frame is the length of the message in
//! bytes as a 64-bit value, then the message, padded to eight bytes.
//!
//! The invocation returns from the function that aborted. A caller of a function that may abort looks at `_wabrt`, which the
//! abort sets, and returns too.
use std::collections::HashSet;
use std::rc::Rc;

use crate::spirv::spirv::Op;

use super::base::SpirvFrontend;
use super::ir::*;

impl SpirvFrontend {
    /// Finds the functions of `fns` that may abort, and whether the module aborts at all.
    pub(crate) fn find_aborting(&mut self, fns: &[Rc<SpvFn>]) {
        let mut aborting: HashSet<u32> = fns.iter().filter(|f| f.blocks.iter().any(|b| b.term.op == Op::AbortKHR)).map(|f| f.id).collect();
        loop {
            let before = aborting.len();
            for f in fns {
                if !aborting.contains(&f.id) && f.blocks.iter().any(|b| b.body.iter().any(|i| i.op == Op::FunctionCall && aborting.contains(&i.w[2]))) {
                    aborting.insert(f.id);
                }
            }
            if aborting.len() == before {
                break;
            }
        }
        self.aborting = aborting;
    }

    /// Stores the message `msg` (a value of the type `layout` names, or of one of equal shape) and sets the flag that the
    /// callers of the function look at.
    pub(crate) fn emit_abort(&mut self, layout: u32, msg: u32) -> R<()> {
        if !self.abort_used {
            self.abort_used = true;
            self.struct_defs.push("var<private> _wabrt: bool = false;".to_string());
        }
        let size = match self.t(layout)? {
            SType::Struct { members } if members.is_empty() => 0,
            SType::Struct { .. } => self.explicit_end(layout)?,
            _ => return fail("the message of OpAbortKHR is not a structure"),
        };
        if size > 0 {
            let src = self.type_of(msg)?;
            let operand = self.operand_code(msg)?;
            let value = self.logical_copy(&operand, src, layout)?;
            let frame = 2 + (size + 7) / 8 * 2;
            let at = self.tr.fresh("ab");
            self.emit(&format!("let {at} = _wfault_reserve({frame}u);"));
            self.emit(&format!("if ({at} != 0xffffffffu) {{"));
            self.cur.depth += 1;
            self.emit(&format!("_wfault_st({at}, {size}u);"));
            self.emit(&format!("_wfault_st({at} + 1u, 0u);"));
            let p = RawPtr { var: "_wfault".to_string(), off: format!("(({at} + 2u) * 4u)"), off_c: None, wide: None, ms: None, rm: false, cstride: None, extent: None, guard: None };
            let mut stores = Vec::new();
            self.raw_store(&p, layout, &value, &mut stores)?;
            for s in &stores {
                self.emit(s);
            }
            self.cur.depth -= 1;
            self.emit("}");
        } else {
            // (An empty message: a frame of its length alone.)
            let at = self.tr.fresh("ab");
            self.emit(&format!("let {at} = _wfault_reserve(2u);"));
            self.emit(&format!("if ({at} != 0xffffffffu) {{ _wfault_st({at}, 0u); _wfault_st({at} + 1u, 0u); }}"));
        }
        self.emit("_wabrt = true;");
        Ok(())
    }
}
