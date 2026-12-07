//! `glTextureView`: a texture object that shares the GPU storage of an immutable texture (`ViewOf` records the
//! level and layer range). WebGPU views reinterpret only sRGB / linear pairs, so a view of another format of the
//! same view class joins the storage's alias group (`alias.rs`): one GPU texture per format, kept in sync by bit
//! copies at the sync points of the texture commands.

use super::alias::{alias_key_of, AliasMember};
use super::ms_emulated::MsObj;
use super::object::{LevelInfo, ViewOf};
use super::storage::srgb_pair;
use super::{is_texture_target, valid_view_targets};
use crate::enums::*;
use crate::formats::copy_image_compatible;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// `glTextureView`.
    #[allow(clippy::too_many_arguments)]
    pub fn texture_view(
        &mut self,
        texture: u32,
        target: GLenum,
        orig: u32,
        internalformat: GLenum,
        minlevel: u32,
        numlevels: u32,
        minlayer: u32,
        numlayers: u32,
    ) -> GlResult<()> {
        let cmd = "glTextureView";
        if texture == 0 {
            return Err(GlError::invalid_value(format!("{cmd}: texture is 0")));
        }
        let info = self.format_of(internalformat);
        let share = self.share_ref();
        let mut t = share.lock();
        if t.textures.get(texture).is_none_or(|x| x.target != 0) {
            return Err(GlError::invalid_operation(format!("{cmd}: texture must be a new, unbound name")));
        }
        let Some(o) = t.textures.get(orig).filter(|o| o.target != 0) else {
            return Err(GlError::invalid_value(format!("{cmd}: origtexture is not a texture object")));
        };
        let (Some(_), Some(oinfo), true) = (o.gpu, o.format, o.immutable) else {
            return Err(GlError::invalid_operation(format!("{cmd}: original texture must be immutable")));
        };
        if !is_texture_target(target) || target == GL_TEXTURE_BUFFER {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if !valid_view_targets(o.target).contains(&target) {
            return Err(GlError::invalid_operation(format!("{cmd}: target is incompatible with the original texture")));
        }
        let Some(info) = info.filter(|i| copy_image_compatible(i, &oinfo) && i.compressed.is_some() == oinfo.compressed.is_some()) else {
            return Err(GlError::invalid_operation(format!("{cmd}: internal format is incompatible with the original texture")));
        };
        let orig_levels = o.view_of.map_or(o.immutable_levels, |v| v.num_levels);
        let orig_layers = o.view_of.map_or(
            match o.target {
                GL_TEXTURE_CUBE_MAP => 6,
                GL_TEXTURE_3D => 1,
                _ => o.depth.max(1),
            },
            |v| v.num_layers,
        );
        if minlevel >= orig_levels {
            return Err(GlError::invalid_value(format!("{cmd}: minlevel exceeds the original texture's levels")));
        }
        if minlayer >= orig_layers {
            return Err(GlError::invalid_value(format!("{cmd}: minlayer exceeds the original texture's layers")));
        }
        if matches!(target, GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_3D | GL_TEXTURE_RECTANGLE | GL_TEXTURE_2D_MULTISAMPLE) && numlayers != 1 {
            return Err(GlError::invalid_value(format!("{cmd}: numlayers must be 1 for this target")));
        }
        // GL 4.6 8.18: the cube checks apply to the clamped layer count; empty level / layer ranges are errors.
        let clamped_layers = numlayers.min(orig_layers - minlayer);
        if target == GL_TEXTURE_CUBE_MAP && clamped_layers != 6 {
            return Err(GlError::invalid_value(format!("{cmd}: numlayers must be 6 for cube maps")));
        }
        if target == GL_TEXTURE_CUBE_MAP_ARRAY && !clamped_layers.is_multiple_of(6) {
            return Err(GlError::invalid_value(format!("{cmd}: numlayers must be a multiple of 6 for cube map arrays")));
        }
        if numlevels.min(orig_levels - minlevel) == 0 || clamped_layers == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: the view has no levels or no layers")));
        }
        if matches!(target, GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY) && o.width != o.height {
            return Err(GlError::invalid_operation(format!("{cmd}: cube map views need square images")));
        }
        let cross = alias_key_of(&info) != alias_key_of(&oinfo) && srgb_pair(oinfo.gpu) != Some(info.gpu);
        if cross {
            // Another format of the view class: a bit-synchronized copy of the storage in that format.
            let unit = |i: &crate::formats::FormatInfo| crate::formats::norm16_held(i).map_or_else(|| i.compressed.map_or(i.bytes_per_texel, |c| c.block_bytes), |h| h.n * 2);
            if unit(&info) != unit(&oinfo) || info.depth || info.stencil || oinfo.depth || oinfo.stencil {
                return Err(GlError::invalid_operation(format!(
                    "{cmd}: views of {} storage on {} storage are not supported",
                    info.gpu.as_str(),
                    oinfo.gpu.as_str()
                )));
            }
        }
        // Multisample storage: views of other formats (bit copies of the emulated layers) and array views need the
        // emulated representation (one single-sample array layer per sample): convert a natively multisampled root.
        if o.samples > 1 && o.ms_emu.is_none() && (cross || target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
            drop(t);
            self.convert_to_emulated(MsObj::Texture(orig));
            t = share.lock();
        }
        let Some(o) = t.textures.get(orig).filter(|o| o.target != 0) else {
            return Err(GlError::invalid_operation(format!("{cmd}: original texture has no storage")));
        };
        let Some(ogpu) = o.gpu else {
            return Err(GlError::invalid_operation(format!("{cmd}: original texture has no storage")));
        };
        if cross && o.root_geom.is_none() {
            return Err(GlError::invalid_operation(format!("{cmd}: the original texture has no storage")));
        }
        let o_ms_emu = o.ms_emu;
        let numlevels = numlevels.min(orig_levels - minlevel);
        let numlayers = numlayers.min(orig_layers - minlayer);
        let parent_view = o.view_of;
        let (ow, oh, od, osamples, olevels) = (o.width, o.height, o.depth, o.samples, o.immutable_levels);
        let (o_alias, o_geom, o_storage) = (o.alias.clone(), o.root_geom, o.storage_id().unwrap_or(ogpu));
        let width = (ow >> minlevel).max(1);
        let height = (oh >> minlevel).max(1);
        let one_d = matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY);
        t.texture_refs.add_user(o_storage);
        // The view's GPU texture and group: the storage's own copy for the same format (or the sRGB twin: a WebGPU
        // view), else the copy of the view's format, created on first use.
        let mut gpu = ogpu;
        let mut alias = o_alias.as_ref().map(|m| m.with_key(alias_key_of(&info)));
        if cross {
            let geom = o_geom.expect("checked above");
            let member = match &o_alias {
                Some(m) => m.clone(),
                None => {
                    let m = AliasMember::new_group(geom);
                    // The root and every view of the storage join the group.
                    let members: Vec<u32> = t.textures.iter().filter(|(_, x)| x.root_geom.is_some_and(|g| g.gpu == geom.gpu)).map(|(n, _)| n).collect();
                    for n in members {
                        if let Some(x) = t.textures.get_mut(n) {
                            let key = alias_key_of(&x.format.unwrap_or(geom.info));
                            x.alias = Some(m.with_key(key));
                        }
                    }
                    m
                }
            };
            gpu = self.alias_texture(&member, &info);
            alias = Some(member.with_key(alias_key_of(&info)));
        } else if let Some(o) = t.textures.get(orig) {
            // (`gpu` of the original is read: refresh its copy.)
            self.alias_sync(o);
        }
        let sparse_root = t.textures.get(orig).and_then(|o| o.sparse_root_name());
        let v = t.textures.get_mut(texture).expect("checked above");
        v.sparse_root = sparse_root;
        v.init_target(target);
        v.view_of = Some(ViewOf {
            parent: orig,
            min_level: parent_view.map_or(0, |p| p.min_level) + minlevel,
            num_levels: numlevels,
            min_layer: parent_view.map_or(0, |p| p.min_layer) + minlayer,
            num_layers: numlayers,
        });
        v.gpu = Some(gpu);
        v.alias = alias;
        v.root_geom = o_geom;
        v.format = Some(info);
        v.width = width;
        v.height = if one_d { 1 } else { height };
        v.depth = if target == GL_TEXTURE_3D { (od >> minlevel).max(1) } else { numlayers };
        v.levels = numlevels;
        v.samples = osamples;
        v.ms_emu = o_ms_emu;
        v.immutable = true;
        // GL 4.6 8.18: TEXTURE_IMMUTABLE_LEVELS is inherited from the original texture.
        v.immutable_levels = olevels;
        v.level_info.clear();
        for l in 0..numlevels {
            let w = (width >> l).max(1);
            let h = (height >> l).max(1);
            let li = match target {
                GL_TEXTURE_1D => LevelInfo::new(w, 1, 1, internalformat),
                GL_TEXTURE_1D_ARRAY => LevelInfo::new(w, numlayers, 1, internalformat),
                GL_TEXTURE_3D => LevelInfo::new(w, h, (v.depth >> l).max(1), internalformat),
                GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => LevelInfo::new(w, h, numlayers, internalformat),
                _ => LevelInfo::new(w, h, 1, internalformat),
            };
            v.set_level_info(l, li);
        }
        // The new copy sees the storage's data at once.
        if cross {
            self.alias_sync(v);
        }
        Ok(())
    }
}
