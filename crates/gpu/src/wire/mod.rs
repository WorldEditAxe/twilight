//! The wire encoding of descriptors and command lists: flat `u32` word buffers.
//!
//! `gpu-web` encodes every descriptor, [`ReadSource`](crate::ReadSource) and [`Command`](crate::Command) list
//! into a word buffer in linear memory; `gpu-web/js/gpu-decode.mjs` decodes it and calls WebGPU. The encoding
//! has no pointers, so the same words also travel over the socket of `gpu-remote` to the GPU process, which decodes
//! them with [`decode`].
//!
//! # Words
//!
//! | Rust | Encoding |
//! |---|---|
//! | `u32`, handles | one word |
//! | `i32` | one word (two's complement bits) |
//! | `f32` | one word (`to_bits`) |
//! | `u64`, `f64` | two words: low then high half (`f64` as its bits) |
//! | `bool` | one word, 0 or 1 |
//! | enum | one word: the `webgpu.h` discriminant |
//! | `Option<T>` | a presence word (0 / 1), then `T` only when present |
//! | `&str` | a byte-length word, then the UTF-8 bytes packed little-endian into `ceil(len / 4)` words, zero padded |
//! | `Vec<T>` | a count word, then the items |
//!
//! Structs are their fields in declaration order (the field order of the `encode_*` function is the contract;
//! see [`desc`] and [`command`]). Tagged unions (binding types, binding resources, read sources) start with a
//! tag word. A texture view descriptor starts with the texture's id.
//!
//! # Commands
//!
//! A command list is a sequence of commands, each an opcode word followed by its fields (see [`Opcode`]).
//! Every enum that crosses the wire is described by a [`WireEnum`] table; [`js_enums_module`] renders the tables
//! as the JS module `gpu-web/js/gen/enums.mjs`.

use std::fmt::Write;

use crate::*;

mod command;
pub mod decode;
mod desc;
#[cfg(test)]
mod samples;
#[cfg(test)]
mod tests;

pub use command::{encode_commands, encode_commands_where};
pub use desc::*;

/// Builds a word buffer.
#[derive(Default, Debug, Clone)]
pub struct WireWriter {
    pub words: Vec<u32>,
}

impl WireWriter {
    pub fn new() -> Self {
        WireWriter::default()
    }

    /// Empties the buffer (keeps its capacity).
    pub fn clear(&mut self) {
        self.words.clear();
    }

    pub fn u32(&mut self, v: u32) {
        self.words.push(v);
    }

    pub fn i32(&mut self, v: i32) {
        self.words.push(v as u32);
    }

    pub fn f32(&mut self, v: f32) {
        self.words.push(v.to_bits());
    }

    pub fn u64(&mut self, v: u64) {
        self.words.push(v as u32);
        self.words.push((v >> 32) as u32);
    }

    pub fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    pub fn bool(&mut self, v: bool) {
        self.words.push(v as u32);
    }

    /// A string: byte length, then the bytes packed little-endian.
    pub fn str(&mut self, s: &str) {
        self.words.push(s.len() as u32);
        for chunk in s.as_bytes().chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            self.words.push(u32::from_le_bytes(b));
        }
    }

    /// An enum: its discriminant.
    pub fn en<T: WireEnum>(&mut self, v: T) {
        self.words.push(v.raw());
    }

    /// An optional value: presence word, then `f` writes the value.
    pub fn opt<T>(&mut self, v: Option<T>, f: impl FnOnce(&mut Self, T)) {
        match v {
            Some(v) => {
                self.words.push(1);
                f(self, v);
            }
            None => self.words.push(0),
        }
    }

    pub fn opt_u32(&mut self, v: Option<u32>) {
        self.opt(v, |w, v| w.u32(v));
    }

    pub fn opt_u64(&mut self, v: Option<u64>) {
        self.opt(v, |w, v| w.u64(v));
    }

    /// A list: count word, then `f` for each item.
    pub fn list<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.words.push(items.len() as u32);
        for i in items {
            f(self, i);
        }
    }
}

/// An enum that crosses the wire: its discriminant, JS name and the table of all values.
pub trait WireEnum: Copy + 'static {
    /// The JS table name (`export const <NAME> = ...`).
    const NAME: &'static str;
    /// Every value, for decoding and for the JS tables.
    const ALL: &'static [Self];
    /// The discriminant.
    fn raw(self) -> u32;
    /// The WebGPU JS API string.
    fn js_name(self) -> &'static str;
}

macro_rules! wire_enums {
    ($($t:ident: $($v:ident),+;)*) => {$(
        impl WireEnum for $t {
            const NAME: &'static str = stringify!($t);
            const ALL: &'static [Self] = &[$($t::$v),+];
            fn raw(self) -> u32 {
                self as u32
            }
            fn js_name(self) -> &'static str {
                self.as_str()
            }
        }
    )*};
}

wire_enums! {
    TextureDimension: D1, D2, D3;
    ViewDimension: D1, D2, D2Array, Cube, CubeArray, D3;
    TextureAspect: All, StencilOnly, DepthOnly;
    AddressMode: ClampToEdge, Repeat, MirrorRepeat;
    FilterMode: Nearest, Linear;
    CompareFunction: Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always;
    BufferBindingType: Uniform, Storage, ReadOnlyStorage;
    SampleType: Float, UnfilterableFloat, Depth, Sint, Uint;
    SamplerBindingType: Filtering, NonFiltering, Comparison;
    StorageTextureAccess: WriteOnly, ReadOnly, ReadWrite;
    PrimitiveTopology: PointList, LineList, LineStrip, TriangleList, TriangleStrip;
    IndexFormat: Uint16, Uint32;
    CullMode: None, Front, Back;
    StencilOperation: Keep, Zero, Replace, Invert, IncrementClamp, DecrementClamp, IncrementWrap, DecrementWrap;
    BlendFactor: Zero, One, Src, OneMinusSrc, SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha,
        OneMinusDstAlpha, SrcAlphaSaturated, Constant, OneMinusConstant, Src1, OneMinusSrc1, Src1Alpha,
        OneMinusSrc1Alpha;
    BlendOperation: Add, Subtract, ReverseSubtract, Min, Max;
    QueryKind: Occlusion, Timestamp;
}

macro_rules! wire_enums_all {
    ($($t:ident, $name:literal;)*) => {$(
        impl WireEnum for $t {
            const NAME: &'static str = $name;
            const ALL: &'static [Self] = $t::ALL;
            fn raw(self) -> u32 {
                self as u32
            }
            fn js_name(self) -> &'static str {
                self.as_str()
            }
        }
    )*};
}

// `TextureFormat` and `Feature` carry their own `ALL`; the inherent constant is found first.
wire_enums_all! {
    TextureFormat, "TextureFormat";
    Feature, "Feature";
}

macro_rules! vertex_format_all {
    ($($v:ident),+) => {
        impl WireEnum for VertexFormat {
            const NAME: &'static str = "VertexFormat";
            const ALL: &'static [Self] = &[$(VertexFormat::$v),+];
            fn raw(self) -> u32 {
                self as u32
            }
            fn js_name(self) -> &'static str {
                self.as_str()
            }
        }
    };
}

vertex_format_all! {
    Uint8, Uint8x2, Uint8x4, Sint8, Sint8x2, Sint8x4, Unorm8, Unorm8x2, Unorm8x4, Snorm8, Snorm8x2, Snorm8x4,
    Uint16, Uint16x2, Uint16x4, Sint16, Sint16x2, Sint16x4, Unorm16, Unorm16x2, Unorm16x4, Snorm16, Snorm16x2,
    Snorm16x4, Float16, Float16x2, Float16x4, Float32, Float32x2, Float32x3, Float32x4, Uint32, Uint32x2,
    Uint32x3, Uint32x4, Sint32, Sint32x2, Sint32x3, Sint32x4, Unorm10_10_10_2, Unorm8x4Bgra
}

fn js_table<T: WireEnum>(out: &mut String) {
    let _ = writeln!(out, "export const {} = {{", T::NAME);
    for v in T::ALL {
        let _ = writeln!(out, "  0x{:02x}: '{}',", v.raw(), v.js_name());
    }
    out.push_str("};\n\n");
}

/// The text of `gpu-web/js/gen/enums.mjs`: one `export const Name = { 0xNN: 'js-name', ... }` per wire enum, then `LimitNames`.
pub fn js_enums_module() -> String {
    let mut s = String::from(
        "// Generated by `cargo test -p gpu js_enums_up_to_date` with TWILIGHT_BLESS=1 from gpu/src/wire. Do not edit.\n\n",
    );
    js_table::<TextureFormat>(&mut s);
    js_table::<TextureDimension>(&mut s);
    js_table::<ViewDimension>(&mut s);
    js_table::<TextureAspect>(&mut s);
    js_table::<AddressMode>(&mut s);
    js_table::<FilterMode>(&mut s);
    js_table::<CompareFunction>(&mut s);
    js_table::<BufferBindingType>(&mut s);
    js_table::<SampleType>(&mut s);
    js_table::<SamplerBindingType>(&mut s);
    js_table::<StorageTextureAccess>(&mut s);
    js_table::<VertexFormat>(&mut s);
    js_table::<PrimitiveTopology>(&mut s);
    js_table::<IndexFormat>(&mut s);
    js_table::<CullMode>(&mut s);
    js_table::<StencilOperation>(&mut s);
    js_table::<BlendFactor>(&mut s);
    js_table::<BlendOperation>(&mut s);
    js_table::<QueryKind>(&mut s);
    js_table::<Feature>(&mut s);
    s.push_str("// The device limits by `for_each_limit!` index (`Limits::NAMES`).\nexport const LimitNames = [\n");
    for n in Limits::NAMES {
        let _ = writeln!(s, "  '{n}',");
    }
    s.push_str("];\n");
    while s.ends_with("\n\n") {
        s.pop();
    }
    s
}

/// Command opcodes (the first word of every command in [`encode_commands`]).
///
/// Fields follow in declaration order of the [`Command`] variant; nested types as in the table above.
/// Render pass: `BeginRenderPass` is `ncolor`, then per color slot `present` and (when present) `view`,
/// `opt resolve_target`, `opt depth_slice`, `load` (0 load, 1 clear + 4 × f64), `store`; then
/// `opt depth_stencil` = `view`, `opt depth` (`load` 0 load / 1 clear + f32, `store`), `opt stencil`
/// (`load` 0 / 1 + u32, `store`), `depth_read_only`, `stencil_read_only`; then `opt occlusion_query_set`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Opcode {
    BeginRenderPass = 1,
    EndRenderPass = 2,
    BeginComputePass = 3,
    EndComputePass = 4,
    SetRenderPipeline = 5,
    SetComputePipeline = 6,
    /// `index`, `group`, count + dynamic offsets.
    SetBindGroup = 7,
    /// `x y width height min_depth max_depth` (f32).
    SetViewport = 8,
    /// `x y width height`.
    SetScissorRect = 9,
    SetStencilReference = 10,
    /// 4 × f64.
    SetBlendConstant = 11,
    /// `slot buffer offset(u64) opt size(u64)`.
    SetVertexBuffer = 12,
    /// `buffer format offset(u64) opt size(u64)`.
    SetIndexBuffer = 13,
    /// `vertex_count instance_count first_vertex first_instance`.
    Draw = 14,
    /// `index_count instance_count first_index base_vertex(i32) first_instance`.
    DrawIndexed = 15,
    /// `x y z`.
    Dispatch = 16,
    /// `src src_offset(u64) dst dst_offset(u64) size(u64)`.
    CopyBufferToBuffer = 17,
    /// Buffer copy = `buffer offset(u64) bytes_per_row rows_per_image`; texture copy = `texture mip x y z aspect`;
    /// then the extent `w h d`. Order: source, destination, size.
    CopyBufferToTexture = 18,
    CopyTextureToBuffer = 19,
    CopyTextureToTexture = 20,
    /// `buffer offset(u64) opt size(u64)`.
    ClearBuffer = 21,
    /// `buffer offset(u64)`.
    DrawIndirect = 22,
    /// `buffer offset(u64)`.
    DrawIndexedIndirect = 23,
    /// `buffer offset(u64)`.
    DispatchIndirect = 24,
    /// `query_index`.
    BeginOcclusionQuery = 25,
    EndOcclusionQuery = 26,
    /// `set first count dst dst_offset(u64)`.
    ResolveQuerySet = 27,
    /// `set index`.
    WriteTimestamp = 28,
}

impl Opcode {
    /// Every opcode.
    pub const ALL: &'static [Opcode] = &[
        Opcode::BeginRenderPass,
        Opcode::EndRenderPass,
        Opcode::BeginComputePass,
        Opcode::EndComputePass,
        Opcode::SetRenderPipeline,
        Opcode::SetComputePipeline,
        Opcode::SetBindGroup,
        Opcode::SetViewport,
        Opcode::SetScissorRect,
        Opcode::SetStencilReference,
        Opcode::SetBlendConstant,
        Opcode::SetVertexBuffer,
        Opcode::SetIndexBuffer,
        Opcode::Draw,
        Opcode::DrawIndexed,
        Opcode::Dispatch,
        Opcode::CopyBufferToBuffer,
        Opcode::CopyBufferToTexture,
        Opcode::CopyTextureToBuffer,
        Opcode::CopyTextureToTexture,
        Opcode::ClearBuffer,
        Opcode::DrawIndirect,
        Opcode::DrawIndexedIndirect,
        Opcode::DispatchIndirect,
        Opcode::BeginOcclusionQuery,
        Opcode::EndOcclusionQuery,
        Opcode::ResolveQuerySet,
        Opcode::WriteTimestamp,
    ];

    /// The opcode with the given word.
    pub fn from_raw(raw: u32) -> Option<Opcode> {
        Self::ALL.iter().copied().find(|o| *o as u32 == raw)
    }
}
