//! `VK_PIPELINE_CREATE_VIEW_INDEX_FROM_DEVICE_INDEX_BIT`: the shaders of a pipeline (or of the part of a pipeline library) made
//! with it read the index of the device where they read `ViewIndex`. [`view_index_as_device_index`] makes the module say so.

const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const DECORATION_BUILTIN: u32 = 11;
const BUILTIN_DEVICE_INDEX: u32 = 4438;
const BUILTIN_VIEW_INDEX: u32 = 4440;

/// `words` with every `BuiltIn ViewIndex` (a decoration of a variable or of a member of a block) changed to `BuiltIn DeviceIndex`,
/// or `None` when the module reads no view index.
pub fn view_index_as_device_index(words: &[u32]) -> Option<Vec<u32>> {
    let mut out: Option<Vec<u32>> = None;
    let mut at = 5;
    while let Some(&head) = words.get(at) {
        let n = (head >> 16) as usize;
        if n == 0 || at + n > words.len() {
            break;
        }
        // (OpDecorate target BuiltIn value; OpMemberDecorate structure member BuiltIn value.)
        let value_at = match head & 0xffff {
            OP_DECORATE if n == 4 && words[at + 2] == DECORATION_BUILTIN => Some(at + 3),
            OP_MEMBER_DECORATE if n == 5 && words[at + 3] == DECORATION_BUILTIN => Some(at + 4),
            _ => None,
        };
        if let Some(v) = value_at.filter(|&v| words[v] == BUILTIN_VIEW_INDEX) {
            out.get_or_insert_with(|| words.to_vec())[v] = BUILTIN_DEVICE_INDEX;
        }
        at += n;
    }
    out
}
