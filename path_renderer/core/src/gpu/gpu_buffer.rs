//! A per-frame GPU buffer where each item can be addressed individually.
//!
//! Use `GpuBuffer` when the consumer needs to know where an item landed, for
//! example pattern parameters, render task data, transforms, or vertex data
//! indexed from a shader. Each push returns a [`GpuBufferAddress`] that can be
//! stored and passed to the GPU; the data is then read at that address. The
//! address is valid for the current frame only.
//!
//! Use [`crate::gpu::GpuStreams`] instead when items are consumed as a whole
//! (index and instance buffers) and individual addresses are not needed.
//!
//! # Usage
//!
//! Create a `GpuBufferResources` with a `GpuBufferDescriptor` (a dense 2D
//! texture or a storage/uniform buffer), then once per frame:
//!
//! 1. Call `begin_frame` to get a `GpuBuffer`. It can be cloned and shared
//!    between workers.
//! 2. Each worker gets a `GpuBufferWriter` with `write` or `write_items`, and
//!    pushes data with `push`, `push_slice` or `push_bytes`, getting back a
//!    `GpuBufferAddress` per push.
//! 3. Call `GpuBuffer::finish` on each writer to hand its transfer ops to the
//!    resource, then `GpuBufferResources::upload` to record the copies.
//!
//! Consecutive pushes from the same writer are usually contiguous in the
//! destination, but this is not guaranteed in general.
//!
//! # Internals
//!
//! Each writer owns chunks of a CPU-mapped staging buffer. Pushes memcpy into
//! the current chunk and bump a shared atomic allocation cursor that hands out
//! offsets in the destination resource.
//!

use std::fmt;
use std::cell::RefCell;
use std::num::NonZeroU64;
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc, Mutex,
};

use crate::gpu::staging_buffers::{StagingBufferId, StagingOffset};

use super::staging_buffers::StagingBufferPool;

#[derive(Copy, Clone, Debug, Default)]
pub struct UploadStats {
    pub bytes: u64,
    pub copy_ops: u32,
}

impl std::ops::Add for UploadStats {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        UploadStats {
            bytes: self.bytes + rhs.bytes,
            copy_ops: self.copy_ops + rhs.copy_ops,
        }
    }
}

impl std::ops::AddAssign for UploadStats {
    fn add_assign(&mut self, rhs: Self) {
        self.bytes += rhs.bytes;
        self.copy_ops += rhs.copy_ops;
    }
}

const GPU_BUFFER_WIDTH: u32 = 2048;

/// Optional offset in number of units (not necessarily bytes) into a
/// GPU buffer.
///
/// The unit size depends on the pixel format of the underlying resource.
///
/// A GpuBufferAddress value is only valid for duration of the current frame.
///
/// Only uses the lower 20 bits, leaving 12 bits unused so that it can be packed
/// with other data in GPU instances.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct GpuBufferAddress(pub(crate) u32);

unsafe impl bytemuck::Pod for GpuBufferAddress {}
unsafe impl bytemuck::Zeroable for GpuBufferAddress {}

impl GpuBufferAddress {
    const MASK: u32 = 0xFFFFF;
    pub const NONE: Self = GpuBufferAddress(Self::MASK);

    #[inline]
    pub fn is_some(&self) -> bool {
        *self != GpuBufferAddress::NONE
    }

    #[inline]
    pub fn is_none(&self) -> bool {
        *self == GpuBufferAddress::NONE
    }

    #[inline]
    pub fn to_u32(self) -> u32 {
        self.0
    }
}

impl std::fmt::Debug for GpuBufferAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}


// Offset in number of items (not necessarily bytes) into a buffer.
// TODO: this almost redundant with GpuBufferHandle, it should probably
// be refactored away.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct GpuOffset(u32);

fn round_up_to_power_of_two(val: u32) -> u32 {
    if val.is_power_of_two() {
        val
    } else {
        val.next_power_of_two()
    }
}

#[derive(Debug)]
struct TransferOp {
    staging_id: StagingBufferId,
    // In bytes.
    staging_offset: StagingOffset,
    // In bytes.
    size: u32,
    // In bytes.
    dst_offset: u32,
}

pub enum GpuBufferDescriptor {
    Texture {
        format: wgpu::TextureFormat,
        width: u32,
        label: Option<&'static str>,
        alignment: u32,
    },
    Buffers {
        usages: wgpu::BufferUsages,
        default_alignment: u32,
        min_size: u32,
        label: Option<&'static str>,
    },
}

impl GpuBufferDescriptor {
    pub fn rgba32_float_texture(label: &'static str) -> Self {
        GpuBufferDescriptor::Texture {
            format: wgpu::TextureFormat::Rgba32Float,
            width: GPU_BUFFER_WIDTH,
            label: Some(label),
            alignment: 16,
        }
    }

    pub fn rgba32_uint_texture(label: &'static str) -> Self {
        GpuBufferDescriptor::Texture {
            format: wgpu::TextureFormat::Rgba32Uint,
            width: GPU_BUFFER_WIDTH,
            label: Some(label),
            alignment: 16,
        }
    }

    pub fn rgba8_unorm_texture(label: &'static str) -> Self {
        GpuBufferDescriptor::Texture {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: GPU_BUFFER_WIDTH,
            label: Some(label),
            alignment: 4,
        }
    }
}

// Lives in the instance.
pub struct GpuBufferResources {
    storage: Storage,
    default_alignment: u32,
    chunk_size: u32,
    epoch: u32,
    label: Option<&'static str>,

    next_gpu_offset: Arc<AtomicU32>,
    ops: Vec<TransferOp>,
}

enum Storage {
    Texture {
        handle: Option<wgpu::Texture>,
        view: Option<wgpu::TextureView>,
        rows: u32,
        width: u32,
        bytes_per_px: u32,
        format: wgpu::TextureFormat,
    },
    Buffer {
        handle: Option<wgpu::Buffer>,
        allocated_size: u32,
        min_size: u32,
        usage: wgpu::BufferUsages,
    },
}

impl GpuBufferResources {
    pub fn new(desc: &GpuBufferDescriptor) -> Self {
        match desc {
            GpuBufferDescriptor::Texture {
                format,
                width,
                label,
                alignment,
            } => Self::new_texture(*format, *width, *alignment, *label),
            GpuBufferDescriptor::Buffers {
                usages,
                default_alignment,
                min_size,
                label,
            } => Self::new_buffers(*usages, *default_alignment, *min_size, *label),
        }
    }

    fn new_texture(format: wgpu::TextureFormat, width: u32, alignment: u32, label: Option<&'static str>) -> Self {
        let bytes_per_px: u32 = match format {
            wgpu::TextureFormat::Rgba32Uint
            | wgpu::TextureFormat::Rgba32Sint
            | wgpu::TextureFormat::Rgba32Float => 16,
            wgpu::TextureFormat::Rgba8Uint
            | wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Rgba8UnormSrgb
            | wgpu::TextureFormat::Rgba8Sint
            | wgpu::TextureFormat::R32Uint
            | wgpu::TextureFormat::R32Sint
            | wgpu::TextureFormat::R32Float => 4,
            wgpu::TextureFormat::R16Uint
            | wgpu::TextureFormat::R16Sint
            | wgpu::TextureFormat::R16Float
            => 2,
            _ => unimplemented!(),
        };

        GpuBufferResources {
            storage: Storage::Texture {
                handle: None,
                view: None,
                rows: 0,
                width,
                bytes_per_px,
                format,
            },
            chunk_size: width * bytes_per_px,
            default_alignment: alignment,
            epoch: 0,
            label,
            next_gpu_offset: Arc::new(AtomicU32::new(0)),
            ops: Vec::new(),
        }
    }

    fn new_buffers(
        usage: wgpu::BufferUsages,
        default_alignment: u32,
        min_size: u32,
        label: Option<&'static str>,
    ) -> Self {
        GpuBufferResources {
            storage: Storage::Buffer {
                handle: None,
                allocated_size: 0,
                min_size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
            },
            default_alignment,
            chunk_size: 8192,
            epoch: 0,
            label,
            next_gpu_offset: Arc::new(AtomicU32::new(0)),
            ops: Vec::new(),
        }
    }

    pub fn allocate(&mut self, size: u32, device: &wgpu::Device) {
        match &mut self.storage {
            Storage::Texture {
                handle,
                view,
                rows,
                width,
                format,
                bytes_per_px,
                ..
            } => {
                let bytes_per_row = *width * *bytes_per_px;
                let height = size / bytes_per_row + 1;

                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: self.label,
                    size: wgpu::Extent3d {
                        width: *width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    sample_count: 1,
                    mip_level_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: *format,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });

                *view = Some(tex.create_view(&wgpu::TextureViewDescriptor {
                    label: self.label,
                    format: None,
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    aspect: wgpu::TextureAspect::All,
                    base_mip_level: 0,
                    base_array_layer: 0,
                    mip_level_count: Some(1),
                    array_layer_count: Some(1),
                    usage: None,
                }));
                self.epoch += 1;
                *handle = Some(tex);
                *rows = height;
            }
            Storage::Buffer {
                handle,
                allocated_size,
                min_size,
                usage,
                ..
            } => {
                let usage = *usage;
                let size = size.min(*min_size);
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: self.label,
                    size: size as u64,
                    usage,
                    mapped_at_creation: false,
                });
                *handle = Some(buffer);
                *allocated_size = size;
            }
        }
    }

    pub fn begin_frame(&mut self, staging_buffers: Arc<Mutex<StagingBufferPool>>) -> GpuBuffer {
        debug_assert!(Arc::strong_count(&self.next_gpu_offset) == 1);
        self.next_gpu_offset.store(0, Ordering::Release);
        self.ops.clear();

        GpuBuffer {
            chunk_size: self.chunk_size,
            default_alignment: self.default_alignment,
            ops: RefCell::new(Vec::new()),
            next_gpu_offset: self.next_gpu_offset.clone(),
            staging_buffers,
        }
    }

    pub fn upload(
        &mut self,
        staging_buffers: &StagingBufferPool,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) -> UploadStats {
        let mut stats = UploadStats::default();
        let total_size_bytes = self.next_gpu_offset.load(Ordering::Acquire);
        if total_size_bytes == 0 {
            self.ops.clear();
            return stats;
        }

        match &mut self.storage {
            Storage::Texture {
                handle,
                view,
                rows,
                width,
                bytes_per_px,
                format,
            } => {
                let bytes_per_row = *width * *bytes_per_px;
                let cap = *rows * bytes_per_row;
                if cap < total_size_bytes {
                    let height = round_up_to_power_of_two(total_size_bytes / bytes_per_row + 1);
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: self.label,
                        size: wgpu::Extent3d {
                            width: *width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        sample_count: 1,
                        mip_level_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: *format,
                        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    });

                    *view = Some(texture.create_view(&wgpu::TextureViewDescriptor {
                        label: self.label,
                        format: Some(*format),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        aspect: wgpu::TextureAspect::All,
                        base_mip_level: 0,
                        base_array_layer: 0,
                        mip_level_count: Some(1),
                        array_layer_count: Some(1),
                        usage: None,
                    }));
                    *rows = height;
                    *handle = Some(texture);
                    self.epoch += 1;
                }

                let texture = handle.as_ref().unwrap();
                for op in &self.ops {
                    stats.copy_ops += 1;
                    stats.bytes += op.size as u64;
                    let staging_buffer = staging_buffers.get_handle(op.staging_id);
                    let first_row = op.dst_offset / bytes_per_row;
                    let num_rows = op.size / bytes_per_row + (op.size % bytes_per_row).min(1);
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: staging_buffer,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: op.staging_offset.0 as u64,
                                bytes_per_row: Some(bytes_per_row),
                                rows_per_image: Some(num_rows),
                            },
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: first_row,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: *width,
                            height: num_rows,
                            depth_or_array_layers: 1,
                        },
                    )
                }
            }
            Storage::Buffer {
                handle,
                allocated_size,
                min_size,
                usage,
                ..
            } => {
                if *allocated_size < total_size_bytes {
                    let size = total_size_bytes.max(*min_size);
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: self.label,
                        size: size as u64,
                        usage: *usage,
                        mapped_at_creation: false,
                    });
                    *handle = Some(buffer);
                    *allocated_size = size;
                    self.epoch += 1;
                }

                let dst = handle.as_ref().unwrap();
                for op in &self.ops {
                    stats.copy_ops += 1;
                    stats.bytes += op.size as u64;
                    let staging_buffer = staging_buffers.get_handle(op.staging_id);
                    encoder.copy_buffer_to_buffer(
                        staging_buffer,
                        op.staging_offset.0 as u64,
                        dst,
                        op.dst_offset as u64,
                        op.size as u64,
                    );
                }
            }
        }

        self.ops.clear();
        stats
    }

    pub fn needs_upload(&self) -> bool {
        !self.ops.is_empty()
    }

    /// The epoch changes when the texture is reallocated.
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn as_texture_view(&self) -> Option<&wgpu::TextureView> {
        match &self.storage {
            Storage::Texture { view, .. } => view.as_ref(),
            _ => None,
        }
    }

    pub fn as_buffer(&self) -> Option<&wgpu::Buffer> {
        match &self.storage {
            Storage::Buffer { handle, .. } => handle.as_ref(),
            _ => None,
        }
    }

    pub fn as_bind_group_entry(&self, binding: u32) -> Option<wgpu::BindGroupEntry> {
        let resource = match &self.storage {
            Storage::Texture { view, .. } => wgpu::BindingResource::TextureView(view.as_ref()?),
            Storage::Buffer { handle, allocated_size, .. } => wgpu::BindingResource::Buffer(
                wgpu::BufferBinding {
                    buffer: handle.as_ref()?,
                    offset: 0,
                    size: NonZeroU64::new(*allocated_size as u64),
                }
            ),
        };

        Some(wgpu::BindGroupEntry { binding, resource })
    }
}


// TODO: Add a reserve(size) API to GpuBufferWriter and GpuStreamWriter that
// asks for a larger staging buffer (and ensure in the case of GpuBuffer that
// the push within the reseved space will be contiguous).

// There can be multiple writers for a single store (for example to write multiple
// vertex streams into the same resource). Each writer will have its own staging
// buffer chunk.

// TODO: if each writer manages its own staging buffer chunks, then a lot of
// space will be wasted as they are rather short lived. So there needs to be
// a way to recycle chunks that have enough free space when a writer is dropped.
// It could be done in by the staging buffer pool, or using a worker-local
// pool of available chunks.

// Right now GpuBuffer is clonable and there is one per worker. This allows the
// TransferOp verctor to be accessible to writers without a mutex and maybe avoids
// lifetimes in the worker data. would it be better to have a single non-clonable one
// with a mutex aorund the transfer ops?

// TODO: either:
// - A GpuBuffer could map to a single resource and offsets are relative to the start of
//   the resource. It's the simplest approach, but it means that unrelated users must
//   either chose to be in different resources, or fit in the single common resource.
// - A GpuBuffer could map to multiple resources but just like with GpuStreams, an ID
//   could be provided to ensure that all pushes for the same ID go to the same resource.
//   The offsets would then be relative to a per-ID base offset which could be either
//   passed to the shader or in the case of vertex buffers, the buffers could be bound at
//   an offset. It looks like doing it at draw/binding time would not work for textures and
//   non-vertex buffers, but is the only way to make it work for vertex buffers.
//   This looks like the powerful but complicated approach.
// For now I'm going with the first (simpler) approach.

/// Used to push data to the GPU at known offsets in the destination resource.
/// For example pattern parameters or vertices.
///
/// GpuBuffer does not guarantee that all consecutive pushes are contiguous, but
/// consecutive pushes on the same writer tend to be contiguous because each writer
/// manages its own staging buffer chunk.
pub struct GpuBuffer {
    ops: RefCell<Vec<TransferOp>>,
    // In bytes.
    chunk_size: u32,
    // In bytes.
    default_alignment: u32,
    // In bytes.
    next_gpu_offset: Arc<AtomicU32>,
    staging_buffers: Arc<Mutex<StagingBufferPool>>,
}

impl GpuBuffer {
    pub fn write(&self) -> GpuBufferWriter {
        self.write_with_alignment(self.default_alignment)
    }

    pub fn write_items<T>(&self) -> GpuBufferWriter {
        let size = std::mem::size_of::<T>() as u32;
        debug_assert!(size.is_power_of_two());
        self.write_with_alignment(size)
    }

    pub fn write_with_alignment(&self, item_size: u32) -> GpuBufferWriter {
        debug_assert!(item_size.is_power_of_two());
        let offset_shift = item_size.trailing_zeros();
        let align_mask = (item_size - 1) as usize;

        GpuBufferWriter {
            store: self,
            chunk_start: std::ptr::null_mut(),
            chunk_gpu_offset: GpuOffset(0),
            cursor_gpu_offset: GpuOffset(0),
            // Initialze to chunk_size so that it triggers flush
            // at the first push.
            staging_local_offset: self.chunk_size,
            chunk_size: self.chunk_size,
            staging_buffer_id: StagingBufferId(0),
            staging_buffer_offset: StagingOffset(0),
            align_mask,
            offset_shift,
            pushed_bytes: 0,
            next_gpu_offset: self.next_gpu_offset.clone(),
            staging_buffers: self.staging_buffers.clone(),
        }
    }

    /// Move this writer's transfer ops into the destination resource.
    pub fn finish(&mut self, resource: &mut GpuBufferResources) {
        debug_assert!(Arc::ptr_eq(&self.next_gpu_offset, &resource.next_gpu_offset));
        let mut ops = self.ops.borrow_mut();
        resource.ops.append(&mut ops);
    }
}

unsafe impl Send for GpuBuffer {}

impl Clone for GpuBuffer {
    fn clone(&self) -> Self {
        GpuBuffer {
            ops: RefCell::new(Vec::new()),
            chunk_size: self.chunk_size,
            default_alignment: self.default_alignment,
            next_gpu_offset: self.next_gpu_offset.clone(),
            staging_buffers: self.staging_buffers.clone(),
        }
    }
}

// Associated with a specific resource.
pub struct GpuBufferWriter<'l> {
    store: &'l GpuBuffer,

    chunk_start: *mut u8,
    // Offset of the current chunk in the destination buffer (not necessarily in bytes)
    chunk_gpu_offset: GpuOffset,
    // Offset of the cursor in the destination buffer (not necessarily in bytes)
    cursor_gpu_offset: GpuOffset,
    // Offset of the cursor relative to the beginning of the current chunk.
    staging_local_offset: u32,
    // In bytes
    chunk_size: u32,
    // Offset of the current chunk in bytes.
    staging_buffer_offset: StagingOffset,
    staging_buffer_id: StagingBufferId,
    align_mask: usize,
    // Apply a right shift by this amount to a destination buffer offset in bytes
    // to obtain the final offset.
    offset_shift: u32,

    //
    pushed_bytes: u32,

    // In bytes
    next_gpu_offset: Arc<AtomicU32>,
    staging_buffers: Arc<Mutex<StagingBufferPool>>,
}

impl<'l> GpuBufferWriter<'l> {
    #[inline]
    pub fn push_bytes(&mut self, data: &[u8]) -> GpuBufferAddress {
        self.pushed_bytes += data.len() as u32;
        if data.len() > self.chunk_size as usize {
            return self.push_bytes_large(data);
        }

        let aligned_size = (data.len() + self.align_mask) & !self.align_mask;
        let mut new_local_offset = self.staging_local_offset + aligned_size as u32;

        if new_local_offset > self.chunk_size {
            self.replace_staging_buffer();
            new_local_offset = self.staging_local_offset + aligned_size as u32;
        }

        unsafe {
            let dst_ptr = self.chunk_start.add(self.staging_local_offset as usize);
            let dst = std::slice::from_raw_parts_mut(dst_ptr, data.len());
            dst.copy_from_slice(data);
        }

        let address = self.cursor_gpu_offset;
        self.cursor_gpu_offset.0 += aligned_size as u32 >> self.offset_shift;
        self.staging_local_offset = new_local_offset;

        GpuBufferAddress(address.0)
    }

    #[inline]
    pub fn push_slice<T: bytemuck::Pod>(&mut self, data: &[T]) -> GpuBufferAddress {
        self.push_bytes(bytemuck::cast_slice(data))
    }

    #[inline]
    pub fn push<T: bytemuck::Pod>(&mut self, data: T) -> GpuBufferAddress {
        let size_of = std::mem::size_of::<T>();
        let size = size_of as u32;
        self.pushed_bytes += size;

        let aligned_size = (size_of + self.align_mask) & !self.align_mask;
        let mut new_local_offset = self.staging_local_offset + aligned_size as u32;

        if new_local_offset > self.chunk_size {
            self.replace_staging_buffer();
            new_local_offset = self.staging_local_offset + aligned_size as u32;
        }

        unsafe {
            let dst_ptr = self.chunk_start.add(self.staging_local_offset as usize) as *mut T;
            std::ptr::write(dst_ptr, data);
        }

        let address = self.cursor_gpu_offset;
        self.cursor_gpu_offset.0 += aligned_size as u32 >> self.offset_shift;
        self.staging_local_offset = new_local_offset;

        GpuBufferAddress(address.0)
    }

    #[inline(never)]
    fn push_bytes_large(&mut self, data: &[u8]) -> GpuBufferAddress {
        self.flush_staging_buffer();
        self.chunk_start = std::ptr::null_mut();
        self.staging_buffer_offset = StagingOffset(0);
        self.staging_local_offset = self.chunk_size;

        let gpu_byte_offset = self
            .next_gpu_offset
            .fetch_add(data.len() as u32, Ordering::Relaxed);

        let mut src_offset = 0;
        let mut dst_offset = gpu_byte_offset;
        loop {
            let chunk = {
                self.store
                    .staging_buffers
                    .lock()
                    .unwrap()
                    .get_mapped_chunk(self.chunk_size)
            };

            let len = (self.chunk_size as usize).min(data.len() - src_offset);
            let src = &data[src_offset..(src_offset + len)];
            unsafe {
                let dst = std::slice::from_raw_parts_mut(chunk.ptr, len);
                dst.copy_from_slice(src);
            }

            // If we are writing to the staing buffer chunk directly after the
            // previous one, grow the previus copy op instead of pushing a new
            // one. This reduces the number of buffer copy operations submitted
            // to the GPU.
            let mut ops = self.store.ops.borrow_mut();
            let mut merged = false;
            if let Some(last) = ops.last_mut() {
                if last.staging_id == chunk.id
                    && (last.staging_offset.0 + last.size) == chunk.offset.0
                {
                    merged = true;
                    last.size += len as u32;
                }
            }

            if !merged {
                ops.push(TransferOp {
                    staging_id: chunk.id,
                    staging_offset: chunk.offset,
                    size: len as u32,
                    dst_offset: dst_offset,
                });
            }

            src_offset += len;
            dst_offset += len as u32;

            if src_offset >= data.len() {
                break;
            }
        }

        GpuBufferAddress(gpu_byte_offset >> self.offset_shift)
    }

    // Note: this does not reset the offsets and pointers into
    // the staging buffer.
    fn flush_staging_buffer(&mut self) {
        let size = (self.cursor_gpu_offset.0 - self.chunk_gpu_offset.0) << self.offset_shift;
        if size > 0 {
            self.store.ops.borrow_mut().push(TransferOp {
                staging_id: self.staging_buffer_id,
                staging_offset: self.staging_buffer_offset,
                size,
                dst_offset: self.chunk_gpu_offset.0 << self.offset_shift,
            });
        }
    }

    #[cold]
    fn replace_staging_buffer(&mut self) {
        self.flush_staging_buffer();

        let chunk = self
            .store
            .staging_buffers
            .lock()
            .unwrap()
            .get_mapped_chunk(self.chunk_size);

        //println!("GpuBufferWriter::flush_buffer ptr:{:?} size:{:?} id:{:?} offset:{:?}", chunk.ptr, chunk.size, chunk.id, chunk.offset);

        self.staging_buffer_id = chunk.id;
        self.staging_buffer_offset = chunk.offset;
        self.chunk_start = chunk.ptr;
        let gpu_byte_offset = self
            .next_gpu_offset
            .fetch_add(self.chunk_size, Ordering::Relaxed);
        self.chunk_gpu_offset = GpuOffset(gpu_byte_offset >> self.offset_shift);
        self.cursor_gpu_offset = self.chunk_gpu_offset;
        self.staging_local_offset = 0;
    }

    pub fn pushed_bytes(&self) -> u32 {
        self.pushed_bytes
    }

    pub fn pushed_items(&self) -> u32 {
        self.pushed_bytes >> self.offset_shift
    }
}

impl<'l> Drop for GpuBufferWriter<'l> {
    fn drop(&mut self) {
        self.flush_staging_buffer();
    }
}

impl<'l> Clone for GpuBufferWriter<'l> {
    fn clone(&self) -> Self {
        GpuBufferWriter {
            store: self.store,
            chunk_start: std::ptr::null_mut(),
            chunk_gpu_offset: GpuOffset(0),
            cursor_gpu_offset: GpuOffset(0),
            // Initialze to chunk_size so that it triggers flush
            // at the first push.
            staging_local_offset: self.chunk_size,
            chunk_size: self.chunk_size,
            staging_buffer_id: StagingBufferId(0),
            staging_buffer_offset: StagingOffset(0),
            align_mask: self.align_mask,
            offset_shift: self.offset_shift,
            next_gpu_offset: self.next_gpu_offset.clone(),
            staging_buffers: self.staging_buffers.clone(),
            pushed_bytes: 0,
        }
    }
}

#[test]
fn gpu_buffer_simple() {
    let staging_buffers = Arc::new(Mutex::new(StagingBufferPool::new_cpu_only(1024 * 32)));

    let mut resource = GpuBufferResources::new(&GpuBufferDescriptor::Texture {
        format: wgpu::TextureFormat::Rgba8Unorm,
        width: 128,
        label: Some("gpu buffer"),
        alignment: 8,
    });

    let store = resource.begin_frame(staging_buffers.clone());

    let mut stores = Vec::new();
    let mut writers = Vec::new();
    let mut expected = Vec::new();
    for _ in 0..4 {
        stores.push(store.clone());
        expected.push((0u8, 0u8));
    }
    for store in &stores {
        writers.push(store.write());
    }

    for c in 0..16 {
        for idx in 0..4 {
            //println!("\nwrite worker:{idx:?} run {c:?}");
            let writer = &mut writers[idx];
            let a = idx as u8;

            for b in 0..=255 {
                writer.push_bytes(&[a, b, c, 0, 1, 2, 3, 4]);
            }
        }
    }

    let pool = staging_buffers.lock().unwrap();
    for idx in 0..4 {
        let store = &stores[idx];
        let expected = &mut expected[idx];
        //println!("worker {idx:?}:");
        for op in &*store.ops.borrow() {
            let buf = &pool.cpu_buffers[op.staging_id.0 as usize];
            let start = op.staging_offset.0 as usize;
            let chunk = &buf[start..start + op.size as usize];
            //println!(" id: {:?} chunk {:?}..{:?}", op.staging_id, start, start + op.size as usize);
            //let mut count = 0;
            for item in chunk.chunks(8) {
                assert_eq!(item[0], idx as u8);
                assert_eq!(item[1], expected.0);
                assert_eq!(item[2], expected.1);
                assert_eq!(item[3], 0);
                assert_eq!(item[4], 1);
                assert_eq!(item[5], 2);
                assert_eq!(item[6], 3);
                assert_eq!(item[7], 4);
                if expected.0 == 255 {
                    expected.0 = 0;
                    expected.1 += 1;
                } else {
                    expected.0 += 1;
                }
                //count += 1;
            }
            //println!(" read {count} items");
        }
    }
}
