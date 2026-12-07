//! The limit helpers program linking needs (from `src/gl/programs/modules.ts`: `maxUniformComponents`,
//! `maxBlocks`, `maxTextureUnits`, `maxImageUniforms`). The rest of `modules.ts` is a later wave.

use gl_shader::linker::{StageLimits, StageLimitsCombined};
use gl_shader::translator::ShaderStage;

use crate::enums::*;
use crate::Context;

/// Which block limits [`Context::max_blocks`] reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockKind {
    Uniform,
    ShaderStorage,
}

impl Context {
    fn stage_limits(&mut self, pnames: [(ShaderStage, u32); 6]) -> StageLimits {
        let mut m = StageLimits::new();
        for (st, p) in pnames {
            let v = self.get_limit(p);
            m.insert(st, v);
        }
        m
    }

    /// `GL_MAX_*_UNIFORM_COMPONENTS` by stage (link-time check of the default uniform block).
    pub(crate) fn max_uniform_components(&mut self) -> StageLimits {
        self.stage_limits([
            (ShaderStage::Vertex, GL_MAX_VERTEX_UNIFORM_COMPONENTS),
            (ShaderStage::TessControl, GL_MAX_TESS_CONTROL_UNIFORM_COMPONENTS),
            (ShaderStage::TessEvaluation, GL_MAX_TESS_EVALUATION_UNIFORM_COMPONENTS),
            (ShaderStage::Geometry, GL_MAX_GEOMETRY_UNIFORM_COMPONENTS),
            (ShaderStage::Fragment, GL_MAX_FRAGMENT_UNIFORM_COMPONENTS),
            (ShaderStage::Compute, GL_MAX_COMPUTE_UNIFORM_COMPONENTS),
        ])
    }

    /// `GL_MAX_*_UNIFORM_BLOCKS` or `GL_MAX_*_SHADER_STORAGE_BLOCKS` by stage and combined (link-time check).
    pub(crate) fn max_blocks(&mut self, kind: BlockKind) -> StageLimitsCombined {
        let (p, combined) = match kind {
            BlockKind::Uniform => (
                [
                    (ShaderStage::Vertex, GL_MAX_VERTEX_UNIFORM_BLOCKS),
                    (ShaderStage::TessControl, GL_MAX_TESS_CONTROL_UNIFORM_BLOCKS),
                    (ShaderStage::TessEvaluation, GL_MAX_TESS_EVALUATION_UNIFORM_BLOCKS),
                    (ShaderStage::Geometry, GL_MAX_GEOMETRY_UNIFORM_BLOCKS),
                    (ShaderStage::Fragment, GL_MAX_FRAGMENT_UNIFORM_BLOCKS),
                    (ShaderStage::Compute, GL_MAX_COMPUTE_UNIFORM_BLOCKS),
                ],
                GL_MAX_COMBINED_UNIFORM_BLOCKS,
            ),
            BlockKind::ShaderStorage => (
                [
                    (ShaderStage::Vertex, GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS),
                    (ShaderStage::TessControl, GL_MAX_TESS_CONTROL_SHADER_STORAGE_BLOCKS),
                    (ShaderStage::TessEvaluation, GL_MAX_TESS_EVALUATION_SHADER_STORAGE_BLOCKS),
                    (ShaderStage::Geometry, GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS),
                    (ShaderStage::Fragment, GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS),
                    (ShaderStage::Compute, GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS),
                ],
                GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS,
            ),
        };
        let stages = self.stage_limits(p);
        StageLimitsCombined { stages, combined: Some(self.get_limit(combined)) }
    }

    /// `GL_MAX_*TEXTURE_IMAGE_UNITS` by stage and combined (link-time check, OpenGL ES).
    pub(crate) fn max_texture_units(&mut self) -> StageLimitsCombined {
        let stages = self.stage_limits([
            (ShaderStage::Vertex, GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS),
            (ShaderStage::TessControl, GL_MAX_TESS_CONTROL_TEXTURE_IMAGE_UNITS),
            (ShaderStage::TessEvaluation, GL_MAX_TESS_EVALUATION_TEXTURE_IMAGE_UNITS),
            (ShaderStage::Geometry, GL_MAX_GEOMETRY_TEXTURE_IMAGE_UNITS),
            (ShaderStage::Fragment, GL_MAX_TEXTURE_IMAGE_UNITS),
            (ShaderStage::Compute, GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS),
        ]);
        StageLimitsCombined { stages, combined: Some(self.get_limit(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS)) }
    }

    /// `GL_MAX_*_IMAGE_UNIFORMS` by stage and `GL_MAX_COMBINED_IMAGE_UNIFORMS` (link-time check).
    pub(crate) fn max_image_uniforms(&mut self) -> StageLimitsCombined {
        let mut stages = StageLimits::new();
        // Not checked for compute shaders: read-only images there need no storage texture slot, and programs with
        // more image uniforms than units (sharing units) work (piglit arb_shader_image_load_store-indexing).
        for (st, p) in [
            (ShaderStage::Vertex, GL_MAX_VERTEX_IMAGE_UNIFORMS),
            (ShaderStage::TessControl, GL_MAX_TESS_CONTROL_IMAGE_UNIFORMS),
            (ShaderStage::TessEvaluation, GL_MAX_TESS_EVALUATION_IMAGE_UNIFORMS),
            (ShaderStage::Geometry, GL_MAX_GEOMETRY_IMAGE_UNIFORMS),
            (ShaderStage::Fragment, GL_MAX_FRAGMENT_IMAGE_UNIFORMS),
        ] {
            let v = self.get_limit(p);
            stages.insert(st, v);
        }
        StageLimitsCombined { stages, combined: Some(self.get_limit(GL_MAX_COMBINED_IMAGE_UNIFORMS)) }
    }
}
