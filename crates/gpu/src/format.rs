//! Texture formats. Discriminants are the `WGPUTextureFormat` values of the standard `webgpu.h`, names the
//! WebGPU JS API strings. Block-compressed formats (BC, ETC2 / EAC, ASTC; they need the matching optional
//! feature) report their bytes per *block* from [`TextureFormat::bytes_per_texel`]: use
//! [`TextureFormat::block_dim`] / [`TextureFormat::copy_bytes_per_row`] for copy layouts.

macro_rules! formats {
    ($($v:ident = $n:literal, $s:literal, $bytes:literal, $kind:ident;)*) => {
        /// A WebGPU texture format.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[repr(u32)]
        pub enum TextureFormat {
            $($v = $n,)*
        }

        impl TextureFormat {
            /// Every format, in discriminant order.
            pub const ALL: &'static [TextureFormat] = &[$(TextureFormat::$v,)*];

            /// The WebGPU JS API name (`"rgba8unorm"`).
            pub const fn as_str(self) -> &'static str {
                match self { $(TextureFormat::$v => $s,)* }
            }

            /// Bytes per texel of a copy (the depth or stencil aspect alone for combined formats: see
            /// [`TextureFormat::aspect_copy_bytes`]); bytes per block for block-compressed formats.
            pub const fn bytes_per_texel(self) -> u32 {
                match self { $(TextureFormat::$v => $bytes,)* }
            }

            /// The sample type of the format's color (or depth) aspect.
            pub const fn kind(self) -> FormatKind {
                match self { $(TextureFormat::$v => FormatKind::$kind,)* }
            }

            /// The format with the given `webgpu.h` value.
            pub fn from_raw(raw: u32) -> Option<TextureFormat> {
                Self::ALL.iter().copied().find(|f| *f as u32 == raw)
            }
        }
    };
}

/// What a format's texels hold (selects WGSL output / sample types).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FormatKind {
    /// Normalized or floating-point color (`f32` in WGSL).
    Float,
    /// Signed integer color (`i32`).
    Sint,
    /// Unsigned integer color (`u32`).
    Uint,
    /// Depth, optionally with stencil.
    Depth,
    /// Stencil only.
    Stencil,
}

formats! {
    R8Unorm = 0x01, "r8unorm", 1, Float;
    R8Snorm = 0x02, "r8snorm", 1, Float;
    R8Uint = 0x03, "r8uint", 1, Uint;
    R8Sint = 0x04, "r8sint", 1, Sint;
    R16Unorm = 0x05, "r16unorm", 2, Float;
    R16Snorm = 0x06, "r16snorm", 2, Float;
    R16Uint = 0x07, "r16uint", 2, Uint;
    R16Sint = 0x08, "r16sint", 2, Sint;
    R16Float = 0x09, "r16float", 2, Float;
    Rg8Unorm = 0x0A, "rg8unorm", 2, Float;
    Rg8Snorm = 0x0B, "rg8snorm", 2, Float;
    Rg8Uint = 0x0C, "rg8uint", 2, Uint;
    Rg8Sint = 0x0D, "rg8sint", 2, Sint;
    R32Float = 0x0E, "r32float", 4, Float;
    R32Uint = 0x0F, "r32uint", 4, Uint;
    R32Sint = 0x10, "r32sint", 4, Sint;
    Rg16Unorm = 0x11, "rg16unorm", 4, Float;
    Rg16Snorm = 0x12, "rg16snorm", 4, Float;
    Rg16Uint = 0x13, "rg16uint", 4, Uint;
    Rg16Sint = 0x14, "rg16sint", 4, Sint;
    Rg16Float = 0x15, "rg16float", 4, Float;
    Rgba8Unorm = 0x16, "rgba8unorm", 4, Float;
    Rgba8UnormSrgb = 0x17, "rgba8unorm-srgb", 4, Float;
    Rgba8Snorm = 0x18, "rgba8snorm", 4, Float;
    Rgba8Uint = 0x19, "rgba8uint", 4, Uint;
    Rgba8Sint = 0x1A, "rgba8sint", 4, Sint;
    Bgra8Unorm = 0x1B, "bgra8unorm", 4, Float;
    Bgra8UnormSrgb = 0x1C, "bgra8unorm-srgb", 4, Float;
    Rgb10a2Uint = 0x1D, "rgb10a2uint", 4, Uint;
    Rgb10a2Unorm = 0x1E, "rgb10a2unorm", 4, Float;
    Rg11b10Ufloat = 0x1F, "rg11b10ufloat", 4, Float;
    Rgb9e5Ufloat = 0x20, "rgb9e5ufloat", 4, Float;
    Rg32Float = 0x21, "rg32float", 8, Float;
    Rg32Uint = 0x22, "rg32uint", 8, Uint;
    Rg32Sint = 0x23, "rg32sint", 8, Sint;
    Rgba16Unorm = 0x24, "rgba16unorm", 8, Float;
    Rgba16Snorm = 0x25, "rgba16snorm", 8, Float;
    Rgba16Uint = 0x26, "rgba16uint", 8, Uint;
    Rgba16Sint = 0x27, "rgba16sint", 8, Sint;
    Rgba16Float = 0x28, "rgba16float", 8, Float;
    Rgba32Float = 0x29, "rgba32float", 16, Float;
    Rgba32Uint = 0x2A, "rgba32uint", 16, Uint;
    Rgba32Sint = 0x2B, "rgba32sint", 16, Sint;
    Stencil8 = 0x2C, "stencil8", 1, Stencil;
    Depth16Unorm = 0x2D, "depth16unorm", 2, Depth;
    Depth24Plus = 0x2E, "depth24plus", 4, Depth;
    Depth24PlusStencil8 = 0x2F, "depth24plus-stencil8", 4, Depth;
    Depth32Float = 0x30, "depth32float", 4, Depth;
    Depth32FloatStencil8 = 0x31, "depth32float-stencil8", 4, Depth;
    Bc1RgbaUnorm = 0x32, "bc1-rgba-unorm", 8, Float;
    Bc1RgbaUnormSrgb = 0x33, "bc1-rgba-unorm-srgb", 8, Float;
    Bc2RgbaUnorm = 0x34, "bc2-rgba-unorm", 16, Float;
    Bc2RgbaUnormSrgb = 0x35, "bc2-rgba-unorm-srgb", 16, Float;
    Bc3RgbaUnorm = 0x36, "bc3-rgba-unorm", 16, Float;
    Bc3RgbaUnormSrgb = 0x37, "bc3-rgba-unorm-srgb", 16, Float;
    Bc4RUnorm = 0x38, "bc4-r-unorm", 8, Float;
    Bc4RSnorm = 0x39, "bc4-r-snorm", 8, Float;
    Bc5RgUnorm = 0x3A, "bc5-rg-unorm", 16, Float;
    Bc5RgSnorm = 0x3B, "bc5-rg-snorm", 16, Float;
    Bc6hRgbUfloat = 0x3C, "bc6h-rgb-ufloat", 16, Float;
    Bc6hRgbFloat = 0x3D, "bc6h-rgb-float", 16, Float;
    Bc7RgbaUnorm = 0x3E, "bc7-rgba-unorm", 16, Float;
    Bc7RgbaUnormSrgb = 0x3F, "bc7-rgba-unorm-srgb", 16, Float;
    Etc2Rgb8Unorm = 0x40, "etc2-rgb8unorm", 8, Float;
    Etc2Rgb8UnormSrgb = 0x41, "etc2-rgb8unorm-srgb", 8, Float;
    Etc2Rgb8a1Unorm = 0x42, "etc2-rgb8a1unorm", 8, Float;
    Etc2Rgb8a1UnormSrgb = 0x43, "etc2-rgb8a1unorm-srgb", 8, Float;
    Etc2Rgba8Unorm = 0x44, "etc2-rgba8unorm", 16, Float;
    Etc2Rgba8UnormSrgb = 0x45, "etc2-rgba8unorm-srgb", 16, Float;
    EacR11Unorm = 0x46, "eac-r11unorm", 8, Float;
    EacR11Snorm = 0x47, "eac-r11snorm", 8, Float;
    EacRg11Unorm = 0x48, "eac-rg11unorm", 16, Float;
    EacRg11Snorm = 0x49, "eac-rg11snorm", 16, Float;
    Astc4x4Unorm = 0x4A, "astc-4x4-unorm", 16, Float;
    Astc4x4UnormSrgb = 0x4B, "astc-4x4-unorm-srgb", 16, Float;
    Astc5x4Unorm = 0x4C, "astc-5x4-unorm", 16, Float;
    Astc5x4UnormSrgb = 0x4D, "astc-5x4-unorm-srgb", 16, Float;
    Astc5x5Unorm = 0x4E, "astc-5x5-unorm", 16, Float;
    Astc5x5UnormSrgb = 0x4F, "astc-5x5-unorm-srgb", 16, Float;
    Astc6x5Unorm = 0x50, "astc-6x5-unorm", 16, Float;
    Astc6x5UnormSrgb = 0x51, "astc-6x5-unorm-srgb", 16, Float;
    Astc6x6Unorm = 0x52, "astc-6x6-unorm", 16, Float;
    Astc6x6UnormSrgb = 0x53, "astc-6x6-unorm-srgb", 16, Float;
    Astc8x5Unorm = 0x54, "astc-8x5-unorm", 16, Float;
    Astc8x5UnormSrgb = 0x55, "astc-8x5-unorm-srgb", 16, Float;
    Astc8x6Unorm = 0x56, "astc-8x6-unorm", 16, Float;
    Astc8x6UnormSrgb = 0x57, "astc-8x6-unorm-srgb", 16, Float;
    Astc8x8Unorm = 0x58, "astc-8x8-unorm", 16, Float;
    Astc8x8UnormSrgb = 0x59, "astc-8x8-unorm-srgb", 16, Float;
    Astc10x5Unorm = 0x5A, "astc-10x5-unorm", 16, Float;
    Astc10x5UnormSrgb = 0x5B, "astc-10x5-unorm-srgb", 16, Float;
    Astc10x6Unorm = 0x5C, "astc-10x6-unorm", 16, Float;
    Astc10x6UnormSrgb = 0x5D, "astc-10x6-unorm-srgb", 16, Float;
    Astc10x8Unorm = 0x5E, "astc-10x8-unorm", 16, Float;
    Astc10x8UnormSrgb = 0x5F, "astc-10x8-unorm-srgb", 16, Float;
    Astc10x10Unorm = 0x60, "astc-10x10-unorm", 16, Float;
    Astc10x10UnormSrgb = 0x61, "astc-10x10-unorm-srgb", 16, Float;
    Astc12x10Unorm = 0x62, "astc-12x10-unorm", 16, Float;
    Astc12x10UnormSrgb = 0x63, "astc-12x10-unorm-srgb", 16, Float;
    Astc12x12Unorm = 0x64, "astc-12x12-unorm", 16, Float;
    Astc12x12UnormSrgb = 0x65, "astc-12x12-unorm-srgb", 16, Float;
}

impl TextureFormat {
    /// Whether the format has a depth aspect.
    pub const fn has_depth(self) -> bool {
        matches!(self.kind(), FormatKind::Depth)
    }

    /// Whether the format has a stencil aspect.
    pub const fn has_stencil(self) -> bool {
        matches!(
            self,
            TextureFormat::Stencil8 | TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8
        )
    }

    /// Whether the format is block-compressed (BC, ETC2 / EAC or ASTC).
    pub const fn is_compressed(self) -> bool {
        (self as u32) >= TextureFormat::Bc1RgbaUnorm as u32
    }

    /// The block size in texels (`(1, 1)` for uncompressed formats).
    pub const fn block_dim(self) -> (u32, u32) {
        use TextureFormat as T;
        match self {
            T::Astc4x4Unorm | T::Astc4x4UnormSrgb => (4, 4),
            T::Astc5x4Unorm | T::Astc5x4UnormSrgb => (5, 4),
            T::Astc5x5Unorm | T::Astc5x5UnormSrgb => (5, 5),
            T::Astc6x5Unorm | T::Astc6x5UnormSrgb => (6, 5),
            T::Astc6x6Unorm | T::Astc6x6UnormSrgb => (6, 6),
            T::Astc8x5Unorm | T::Astc8x5UnormSrgb => (8, 5),
            T::Astc8x6Unorm | T::Astc8x6UnormSrgb => (8, 6),
            T::Astc8x8Unorm | T::Astc8x8UnormSrgb => (8, 8),
            T::Astc10x5Unorm | T::Astc10x5UnormSrgb => (10, 5),
            T::Astc10x6Unorm | T::Astc10x6UnormSrgb => (10, 6),
            T::Astc10x8Unorm | T::Astc10x8UnormSrgb => (10, 8),
            T::Astc10x10Unorm | T::Astc10x10UnormSrgb => (10, 10),
            T::Astc12x10Unorm | T::Astc12x10UnormSrgb => (12, 10),
            T::Astc12x12Unorm | T::Astc12x12UnormSrgb => (12, 12),
            _ if self.is_compressed() => (4, 4),
            _ => (1, 1),
        }
    }

    /// Bytes of one row of blocks covering `width` texels of one aspect (`None`: the aspect cannot be copied):
    /// the `bytes_per_row` of a buffer copy before alignment.
    pub const fn copy_bytes_per_row(self, width: u32, aspect: TextureAspect) -> Option<u32> {
        match self.aspect_copy_bytes(aspect) {
            Some(b) => Some(width.div_ceil(self.block_dim().0) * b),
            None => None,
        }
    }

    /// Rows of blocks covering `height` texels.
    pub const fn block_rows(self, height: u32) -> u32 {
        height.div_ceil(self.block_dim().1)
    }

    /// Bytes per texel of a copy of one aspect (`None`: the aspect cannot be copied, e.g. depth24plus); bytes per
    /// block for compressed formats.
    pub const fn aspect_copy_bytes(self, aspect: TextureAspect) -> Option<u32> {
        match (self, aspect) {
            (TextureFormat::Depth24Plus, TextureAspect::DepthOnly | TextureAspect::All) => None,
            (TextureFormat::Depth24PlusStencil8, TextureAspect::DepthOnly | TextureAspect::All) => None,
            (TextureFormat::Depth32FloatStencil8, TextureAspect::DepthOnly) => Some(4),
            (TextureFormat::Depth32FloatStencil8, TextureAspect::All) => None,
            (_, TextureAspect::StencilOnly) => Some(1),
            _ => Some(self.bytes_per_texel()),
        }
    }
}

/// The aspect of a texture a view or copy addresses.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)]
pub enum TextureAspect {
    #[default]
    All = 1,
    StencilOnly = 2,
    DepthOnly = 3,
}

impl TextureAspect {
    /// The WebGPU JS API name.
    pub const fn as_str(self) -> &'static str {
        match self {
            TextureAspect::All => "all",
            TextureAspect::StencilOnly => "stencil-only",
            TextureAspect::DepthOnly => "depth-only",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_values_round_trip() {
        for f in TextureFormat::ALL {
            assert_eq!(TextureFormat::from_raw(*f as u32), Some(*f));
        }
        assert_eq!(TextureFormat::Rgba8Unorm as u32, 0x16);
        assert_eq!(TextureFormat::from_raw(0), None);
    }

    #[test]
    fn compressed_formats() {
        use TextureFormat as T;
        assert_eq!(T::Bc1RgbaUnorm as u32, 0x32);
        assert_eq!(T::Astc12x12UnormSrgb as u32, 0x65);
        assert!(T::Bc7RgbaUnorm.is_compressed() && !T::Depth32FloatStencil8.is_compressed());
        assert_eq!(T::Astc10x6Unorm.block_dim(), (10, 6));
        assert_eq!(T::Bc3RgbaUnorm.block_dim(), (4, 4));
        assert_eq!(T::Rgba8Unorm.block_dim(), (1, 1));
        // 9 texels = 3 blocks of 8 bytes; 5 rows = 2 block rows
        assert_eq!(T::Bc1RgbaUnorm.copy_bytes_per_row(9, TextureAspect::All), Some(24));
        assert_eq!(T::Bc1RgbaUnorm.block_rows(5), 2);
        assert_eq!(T::Astc8x8Unorm.copy_bytes_per_row(9, TextureAspect::All), Some(32));
        assert_eq!(T::Rgba8Unorm.copy_bytes_per_row(9, TextureAspect::All), Some(36));
        assert_eq!(T::Bc1RgbaUnorm.as_str(), "bc1-rgba-unorm");
        assert_eq!(T::Bc6hRgbUfloat.as_str(), "bc6h-rgb-ufloat");
        assert_eq!(T::Etc2Rgb8a1UnormSrgb.as_str(), "etc2-rgb8a1unorm-srgb");
    }

    #[test]
    fn aspects() {
        assert!(TextureFormat::Depth24PlusStencil8.has_depth());
        assert!(TextureFormat::Depth24PlusStencil8.has_stencil());
        assert!(!TextureFormat::Depth32Float.has_stencil());
        assert_eq!(TextureFormat::Depth24PlusStencil8.aspect_copy_bytes(TextureAspect::StencilOnly), Some(1));
        assert_eq!(TextureFormat::Depth24PlusStencil8.aspect_copy_bytes(TextureAspect::DepthOnly), None);
    }
}
