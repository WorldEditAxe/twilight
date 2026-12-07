//! Optional WebGPU features. Discriminants are the standard `WGPUFeatureName` values, names the JS API strings.

macro_rules! features {
    ($($v:ident = $n:literal, $s:literal;)*) => {
        /// An optional WebGPU feature.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[repr(u32)]
        pub enum Feature {
            $($v = $n,)*
        }

        impl Feature {
            /// Every feature, in discriminant order.
            pub const ALL: &'static [Feature] = &[$(Feature::$v,)*];

            /// The WebGPU JS API name (`"depth-clip-control"`).
            pub const fn as_str(self) -> &'static str {
                match self { $(Feature::$v => $s,)* }
            }
        }
    };
}

features! {
    CoreFeaturesAndLimits = 0x01, "core-features-and-limits";
    DepthClipControl = 0x02, "depth-clip-control";
    Depth32FloatStencil8 = 0x03, "depth32float-stencil8";
    TextureCompressionBc = 0x04, "texture-compression-bc";
    TextureCompressionBcSliced3d = 0x05, "texture-compression-bc-sliced-3d";
    TextureCompressionEtc2 = 0x06, "texture-compression-etc2";
    TextureCompressionAstc = 0x07, "texture-compression-astc";
    TextureCompressionAstcSliced3d = 0x08, "texture-compression-astc-sliced-3d";
    TimestampQuery = 0x09, "timestamp-query";
    IndirectFirstInstance = 0x0A, "indirect-first-instance";
    ShaderF16 = 0x0B, "shader-f16";
    Rg11b10UfloatRenderable = 0x0C, "rg11b10ufloat-renderable";
    Bgra8UnormStorage = 0x0D, "bgra8unorm-storage";
    Float32Filterable = 0x0E, "float32-filterable";
    Float32Blendable = 0x0F, "float32-blendable";
    ClipDistances = 0x10, "clip-distances";
    DualSourceBlending = 0x11, "dual-source-blending";
    Subgroups = 0x12, "subgroups";
    TextureFormatsTier1 = 0x13, "texture-formats-tier1";
    TextureFormatsTier2 = 0x14, "texture-formats-tier2";
    PrimitiveIndex = 0x15, "primitive-index";
}

/// The features the GL engine asks for when the adapter has them (the TS engine's `requestGL46Device`).
pub const WANTED_FEATURES: &[Feature] = &[
    Feature::DepthClipControl,
    Feature::Depth32FloatStencil8,
    Feature::TextureCompressionBc,
    Feature::TextureCompressionBcSliced3d,
    Feature::TextureCompressionEtc2,
    Feature::TextureCompressionAstc,
    Feature::TextureCompressionAstcSliced3d,
    Feature::Float32Filterable,
    Feature::Float32Blendable,
    Feature::Rg11b10UfloatRenderable,
    Feature::Bgra8UnormStorage,
    Feature::ClipDistances,
    Feature::DualSourceBlending,
    Feature::TextureFormatsTier1,
    Feature::TextureFormatsTier2,
    Feature::IndirectFirstInstance,
    Feature::PrimitiveIndex,
    Feature::Subgroups,
    Feature::ShaderF16,
];

/// A set of [`Feature`]s.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Features(u64);

impl Features {
    /// The empty set.
    pub const fn empty() -> Self {
        Features(0)
    }

    /// Whether `f` is in the set.
    pub const fn has(self, f: Feature) -> bool {
        self.0 & (1 << f as u32) != 0
    }

    /// Adds `f`.
    pub fn insert(&mut self, f: Feature) {
        self.0 |= 1 << f as u32;
    }

    /// The features in the set.
    pub fn iter(self) -> impl Iterator<Item = Feature> {
        Feature::ALL.iter().copied().filter(move |f| self.has(*f))
    }
}

impl FromIterator<Feature> for Features {
    fn from_iter<I: IntoIterator<Item = Feature>>(iter: I) -> Self {
        let mut s = Features::empty();
        for f in iter {
            s.insert(f);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_operations() {
        let s: Features = [Feature::ShaderF16, Feature::Subgroups].into_iter().collect();
        assert!(s.has(Feature::ShaderF16));
        assert!(!s.has(Feature::DepthClipControl));
        assert_eq!(s.iter().count(), 2);
    }
}
