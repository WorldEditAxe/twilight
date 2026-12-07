//! Device limits.

/// Calls `$m! { (rust_field, webgpuName), ... }` with every WebGPU limit: the Rust field of [`Limits`] and the
/// limit's name in the JS API and in `webgpu.h`'s `WGPULimits` (they are the same identifier).
#[macro_export]
macro_rules! for_each_limit {
    ($m:ident) => {
        $m! {
            (max_texture_dimension_1d, maxTextureDimension1D),
            (max_texture_dimension_2d, maxTextureDimension2D),
            (max_texture_dimension_3d, maxTextureDimension3D),
            (max_texture_array_layers, maxTextureArrayLayers),
            (max_bind_groups, maxBindGroups),
            (max_bind_groups_plus_vertex_buffers, maxBindGroupsPlusVertexBuffers),
            (max_bindings_per_bind_group, maxBindingsPerBindGroup),
            (max_dynamic_uniform_buffers_per_pipeline_layout, maxDynamicUniformBuffersPerPipelineLayout),
            (max_dynamic_storage_buffers_per_pipeline_layout, maxDynamicStorageBuffersPerPipelineLayout),
            (max_sampled_textures_per_shader_stage, maxSampledTexturesPerShaderStage),
            (max_samplers_per_shader_stage, maxSamplersPerShaderStage),
            (max_storage_buffers_per_shader_stage, maxStorageBuffersPerShaderStage),
            (max_storage_textures_per_shader_stage, maxStorageTexturesPerShaderStage),
            (max_uniform_buffers_per_shader_stage, maxUniformBuffersPerShaderStage),
            (max_uniform_buffer_binding_size, maxUniformBufferBindingSize),
            (max_storage_buffer_binding_size, maxStorageBufferBindingSize),
            (min_uniform_buffer_offset_alignment, minUniformBufferOffsetAlignment),
            (min_storage_buffer_offset_alignment, minStorageBufferOffsetAlignment),
            (max_vertex_buffers, maxVertexBuffers),
            (max_buffer_size, maxBufferSize),
            (max_vertex_attributes, maxVertexAttributes),
            (max_vertex_buffer_array_stride, maxVertexBufferArrayStride),
            (max_inter_stage_shader_variables, maxInterStageShaderVariables),
            (max_color_attachments, maxColorAttachments),
            (max_color_attachment_bytes_per_sample, maxColorAttachmentBytesPerSample),
            (max_compute_workgroup_storage_size, maxComputeWorkgroupStorageSize),
            (max_compute_invocations_per_workgroup, maxComputeInvocationsPerWorkgroup),
            (max_compute_workgroup_size_x, maxComputeWorkgroupSizeX),
            (max_compute_workgroup_size_y, maxComputeWorkgroupSizeY),
            (max_compute_workgroup_size_z, maxComputeWorkgroupSizeZ),
            (max_compute_workgroups_per_dimension, maxComputeWorkgroupsPerDimension),
        }
    };
}

macro_rules! define_limits {
    ($(($f:ident, $js:ident)),* $(,)?) => {
        /// The limits of a device (all values widened to `u64`).
        #[derive(Clone, PartialEq, Eq, Debug)]
        pub struct Limits {
            $(pub $f: u64,)*
        }

        impl Limits {
            /// The JS API names, in field order.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($js),)*];

            /// The index of the limit called `name` (a JS API name) in [`Limits::NAMES`].
            pub fn index_of(name: &str) -> Option<usize> {
                Self::NAMES.iter().position(|n| *n == name)
            }

            /// The value of the limit `NAMES[index]`; `None` for an unknown index.
            pub fn get_by_index(&self, index: usize) -> Option<u64> {
                let mut i = 0usize;
                $(
                    if i == index {
                        return Some(self.$f);
                    }
                    i += 1;
                )*
                let _ = i;
                None
            }

            /// Sets the limit `NAMES[index]`; false for an unknown index.
            pub fn set_by_index(&mut self, index: usize, value: u64) -> bool {
                let mut i = 0usize;
                $(
                    if i == index {
                        self.$f = value;
                        return true;
                    }
                    i += 1;
                )*
                let _ = i;
                false
            }
        }
    };
}

for_each_limit!(define_limits);

impl Limits {
    /// Parses `name=value` pairs separated by `;` or newlines (JS API limit names) into the (index, value) pairs
    /// [`Limits::lowered`] takes; `Err(name)` for the first unknown name or malformed value.
    pub fn parse_overrides(text: &str) -> Result<Vec<(usize, u64)>, String> {
        let mut out = Vec::new();
        for item in text.split([';', '\n']).map(str::trim).filter(|s| !s.is_empty()) {
            let (name, value) = item.split_once('=').ok_or_else(|| item.to_string())?;
            let index = Limits::index_of(name.trim()).ok_or_else(|| name.trim().to_string())?;
            let value = value.trim().parse::<u64>().map_err(|_| item.to_string())?;
            out.push((index, value));
        }
        Ok(out)
    }

    /// These limits lowered by `overrides` (`NAMES` index, value): a value above the current one is ignored (limits
    /// are never raised), as are unknown indices and the `min*` limits (alignments, where lower is not a restriction).
    pub fn lowered(&self, overrides: &[(usize, u64)]) -> Limits {
        let mut out = self.clone();
        for &(i, v) in overrides {
            let is_min = Limits::NAMES.get(i).is_some_and(|n| n.starts_with("min"));
            if !is_min && out.get_by_index(i).is_some_and(|cur| v < cur) {
                out.set_by_index(i, v);
            }
        }
        out
    }
}

impl Default for Limits {
    /// The WebGPU default limits (what a device requested without `requiredLimits` gets).
    fn default() -> Self {
        Limits {
            max_texture_dimension_1d: 8192,
            max_texture_dimension_2d: 8192,
            max_texture_dimension_3d: 2048,
            max_texture_array_layers: 256,
            max_bind_groups: 4,
            max_bind_groups_plus_vertex_buffers: 24,
            max_bindings_per_bind_group: 1000,
            max_dynamic_uniform_buffers_per_pipeline_layout: 8,
            max_dynamic_storage_buffers_per_pipeline_layout: 4,
            max_sampled_textures_per_shader_stage: 16,
            max_samplers_per_shader_stage: 16,
            max_storage_buffers_per_shader_stage: 8,
            max_storage_textures_per_shader_stage: 4,
            max_uniform_buffers_per_shader_stage: 12,
            max_uniform_buffer_binding_size: 65536,
            max_storage_buffer_binding_size: 134_217_728,
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 256,
            max_vertex_buffers: 8,
            max_buffer_size: 268_435_456,
            max_vertex_attributes: 16,
            max_vertex_buffer_array_stride: 2048,
            max_inter_stage_shader_variables: 16,
            max_color_attachments: 8,
            max_color_attachment_bytes_per_sample: 32,
            max_compute_workgroup_storage_size: 16384,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_compute_workgroups_per_dimension: 65535,
        }
    }
}

/// The limits the GL engine requests at their adapter maximum (the TS engine's `requestGL46Device`); the others
/// keep their defaults.
pub const RAISED_LIMITS: &[&str] = &[
    "maxTextureDimension2D",
    "maxTextureDimension3D",
    "maxTextureArrayLayers",
    "maxBindGroups",
    "maxSampledTexturesPerShaderStage",
    "maxSamplersPerShaderStage",
    "maxStorageBuffersPerShaderStage",
    "maxStorageTexturesPerShaderStage",
    "maxUniformBuffersPerShaderStage",
    "maxUniformBufferBindingSize",
    "maxStorageBufferBindingSize",
    "maxVertexBuffers",
    "maxVertexAttributes",
    "maxBufferSize",
    "maxColorAttachments",
    "maxComputeWorkgroupStorageSize",
    "maxComputeInvocationsPerWorkgroup",
    "maxComputeWorkgroupSizeX",
    "maxComputeWorkgroupSizeY",
    "maxComputeWorkgroupSizeZ",
    "maxInterStageShaderVariables",
    "maxBindingsPerBindGroup",
    "maxDynamicUniformBuffersPerPipelineLayout",
    "maxColorAttachmentBytesPerSample",
    "minUniformBufferOffsetAlignment",
    "minStorageBufferOffsetAlignment",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_indices_agree() {
        let mut l = Limits::default();
        let i = Limits::NAMES.iter().position(|n| *n == "maxBufferSize").unwrap();
        assert!(l.set_by_index(i, 7));
        assert_eq!(l.max_buffer_size, 7);
        assert!(!l.set_by_index(Limits::NAMES.len(), 1));
        for n in RAISED_LIMITS {
            assert!(Limits::NAMES.contains(n), "{n}");
        }
    }
}
