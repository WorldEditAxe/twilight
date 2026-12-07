//! EXT_memory_object / EXT_semaphore (+ `_fd`), port of `src/gl/external/memory-objects.ts`. Twilight has no
//! external memory: memory objects record their imported size and semaphores are trivially signalled.

use std::collections::{BTreeMap, BTreeSet};

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

const DEDICATED_MEMORY_OBJECT_EXT: GLenum = 0x9581;
const PROTECTED_MEMORY_OBJECT_EXT: GLenum = 0x959b;
const HANDLE_TYPE_OPAQUE_FD_EXT: GLenum = 0x9586;
const DRIVER_UUID_EXT: GLenum = 0x9598;
const DEVICE_UUID_EXT: GLenum = 0x9597;

/// DRIVER_UUID_EXT / DEVICE_UUID_EXT: the 16 bytes of Twilight's driver (one device).
pub const UUID: [u8; 16] = *b"twilight-webgpu!";

/// One memory object.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MemoryObject {
    pub imported: bool,
    pub size: u64,
    pub dedicated: bool,
    pub protected: bool,
}

/// Memory objects and semaphores of a context.
#[derive(Debug)]
pub(crate) struct MemoryState {
    objects: BTreeMap<u32, MemoryObject>,
    next_object: u32,
    semaphores: BTreeSet<u32>,
    next_semaphore: u32,
}

impl Default for MemoryState {
    fn default() -> Self {
        MemoryState { objects: BTreeMap::new(), next_object: 1, semaphores: BTreeSet::new(), next_semaphore: 1 }
    }
}

impl Context {
    /// `glCreateMemoryObjectsEXT`.
    pub fn create_memory_objects(&mut self, n: i32) -> GlResult<Vec<u32>> {
        if n < 0 {
            return Err(GlError::invalid_value("glCreateMemoryObjectsEXT: negative count"));
        }
        let m = &mut self.ext.memory;
        let mut out = Vec::new();
        for _ in 0..n {
            let id = m.next_object;
            m.next_object = m.next_object.wrapping_add(1);
            m.objects.insert(id, MemoryObject::default());
            out.push(id);
        }
        Ok(out)
    }

    /// `glDeleteMemoryObjectsEXT`.
    pub fn delete_memory_objects(&mut self, n: i32, names: &[u32]) -> GlResult<()> {
        if n < 0 {
            return Err(GlError::invalid_value("glDeleteMemoryObjectsEXT: negative count"));
        }
        for id in names.iter().take(n as usize) {
            self.ext.memory.objects.remove(id);
        }
        Ok(())
    }

    /// `glIsMemoryObjectEXT`.
    pub fn is_memory_object(&self, name: u32) -> bool {
        self.ext.memory.objects.contains_key(&name)
    }

    /// `glMemoryObjectParameterivEXT` (one value).
    pub fn memory_object_parameter(&mut self, name: u32, pname: GLenum, value: i32) -> GlResult<()> {
        const F: &str = "glMemoryObjectParameterivEXT";
        let Some(m) = self.ext.memory.objects.get_mut(&name) else {
            return Err(GlError::invalid_value(format!("{F}: invalid memory object")));
        };
        if pname != DEDICATED_MEMORY_OBJECT_EXT && pname != PROTECTED_MEMORY_OBJECT_EXT {
            return Err(GlError::invalid_enum(format!("{F}: invalid pname")));
        }
        if m.imported {
            return Err(GlError::invalid_operation(format!("{F}: the memory object is immutable")));
        }
        if pname == DEDICATED_MEMORY_OBJECT_EXT {
            m.dedicated = value != 0;
        } else {
            m.protected = value != 0;
        }
        Ok(())
    }

    /// `glGetMemoryObjectParameterivEXT`.
    pub fn get_memory_object_parameter(&mut self, name: u32, pname: GLenum) -> GlResult<i32> {
        const F: &str = "glGetMemoryObjectParameterivEXT";
        let Some(m) = self.ext.memory.objects.get(&name) else {
            return Err(GlError::invalid_value(format!("{F}: invalid memory object")));
        };
        match pname {
            DEDICATED_MEMORY_OBJECT_EXT => Ok(i32::from(m.dedicated)),
            PROTECTED_MEMORY_OBJECT_EXT => Ok(i32::from(m.protected)),
            _ => Err(GlError::invalid_enum(format!("{F}: invalid pname"))),
        }
    }

    /// `glImportMemoryFdEXT`: an opaque file descriptor of `size` bytes (its contents are not shared).
    pub fn import_memory_fd(&mut self, memory: u32, size: u64, handle_type: GLenum) -> GlResult<()> {
        const F: &str = "glImportMemoryFdEXT";
        if handle_type != HANDLE_TYPE_OPAQUE_FD_EXT {
            return Err(GlError::invalid_enum(format!("{F}: invalid handle type")));
        }
        let Some(m) = self.ext.memory.objects.get_mut(&memory) else {
            return Err(GlError::invalid_value(format!("{F}: invalid memory object")));
        };
        m.imported = true;
        m.size = size;
        Ok(())
    }

    /// The memory object of a `*StorageMem*EXT` command (`GL_INVALID_VALUE` for 0, `GL_INVALID_OPERATION` when it is
    /// not imported).
    pub fn memory_for(&mut self, cmd: &str, memory: u32, offset: u64) -> GlResult<()> {
        if memory == 0 {
            return Err(GlError::invalid_value(format!("{cmd}: memory is 0")));
        }
        let Some(m) = self.ext.memory.objects.get(&memory) else {
            return Err(GlError::invalid_value(format!("{cmd}: invalid memory object")));
        };
        if !m.imported {
            return Err(GlError::invalid_operation(format!("{cmd}: the memory object has no memory")));
        }
        if offset > m.size {
            return Err(GlError::invalid_value(format!("{cmd}: invalid offset")));
        }
        Ok(())
    }

    /// `glGetUnsignedBytevEXT`.
    pub fn get_unsigned_byte_ext(&mut self, pname: GLenum) -> GlResult<[u8; 16]> {
        if pname != DRIVER_UUID_EXT {
            return Err(GlError::invalid_enum("glGetUnsignedBytevEXT: invalid pname"));
        }
        Ok(UUID)
    }

    /// `glGetUnsignedBytei_vEXT`.
    pub fn get_unsigned_byte_indexed_ext(&mut self, target: GLenum, index: u32) -> GlResult<[u8; 16]> {
        if target != DEVICE_UUID_EXT {
            return Err(GlError::invalid_enum("glGetUnsignedBytei_vEXT: invalid target"));
        }
        if index != 0 {
            return Err(GlError::invalid_value("glGetUnsignedBytei_vEXT: invalid device index"));
        }
        Ok(UUID)
    }

    // -- semaphores

    /// `glGenSemaphoresEXT`.
    pub fn gen_semaphores(&mut self, n: i32) -> GlResult<Vec<u32>> {
        if n < 0 {
            return Err(GlError::invalid_value("glGenSemaphoresEXT: negative count"));
        }
        let m = &mut self.ext.memory;
        let mut out = Vec::new();
        for _ in 0..n {
            let id = m.next_semaphore;
            m.next_semaphore = m.next_semaphore.wrapping_add(1);
            m.semaphores.insert(id);
            out.push(id);
        }
        Ok(out)
    }

    /// `glDeleteSemaphoresEXT`.
    pub fn delete_semaphores(&mut self, n: i32, names: &[u32]) -> GlResult<()> {
        if n < 0 {
            return Err(GlError::invalid_value("glDeleteSemaphoresEXT: negative count"));
        }
        for id in names.iter().take(n as usize) {
            self.ext.memory.semaphores.remove(id);
        }
        Ok(())
    }

    /// `glIsSemaphoreEXT`.
    pub fn is_semaphore(&self, name: u32) -> bool {
        self.ext.memory.semaphores.contains(&name)
    }

    /// `glWaitSemaphoreEXT`: only validates the semaphore.
    pub fn wait_semaphore(&mut self, semaphore: u32) -> GlResult<()> {
        if !self.is_semaphore(semaphore) {
            return Err(GlError::invalid_value("glWaitSemaphoreEXT: invalid semaphore"));
        }
        Ok(())
    }

    /// `glSignalSemaphoreEXT`: flushes the recorded work.
    pub fn signal_semaphore(&mut self, semaphore: u32) -> GlResult<()> {
        if !self.is_semaphore(semaphore) {
            return Err(GlError::invalid_value("glSignalSemaphoreEXT: invalid semaphore"));
        }
        self.flush();
        Ok(())
    }

    /// `glImportSemaphoreFdEXT`.
    pub fn import_semaphore_fd(&mut self, semaphore: u32, handle_type: GLenum) -> GlResult<()> {
        if handle_type != HANDLE_TYPE_OPAQUE_FD_EXT {
            return Err(GlError::invalid_enum("glImportSemaphoreFdEXT: invalid handle type"));
        }
        if !self.is_semaphore(semaphore) {
            return Err(GlError::invalid_value("glImportSemaphoreFdEXT: invalid semaphore"));
        }
        Ok(())
    }

    /// `GL_DYNAMIC_STORAGE_BIT | GL_MAP_READ_BIT | GL_MAP_WRITE_BIT`: the flags of `glBufferStorageMemEXT` storage.
    pub const STORAGE_MEM_BUFFER_FLAGS: u32 = GL_DYNAMIC_STORAGE_BIT | GL_MAP_READ_BIT | GL_MAP_WRITE_BIT;
}
