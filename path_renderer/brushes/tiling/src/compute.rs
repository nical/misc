//! Sorting and scanning the binned events in compute shaders.
//!
//! The CPU still flattens and bins the paths. The events of each path are
//! uploaded and the compute shaders in `tile_compute.wgsl` produce the edge
//! texture and the tile instances.

use core::bytemuck;
use core::gpu::{GpuBufferResources, StagingBufferId, StagingBufferPool};
use core::wgpu;
use core::wgpu_profiler::GpuProfiler;
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Paths with more events are sorted on the CPU or by the global sort (see
/// `ComputeTilingOptions::global_sort_above`). Must match MAX_SORTED_EVENTS
/// in tile_compute.wgsl.
pub(crate) const MAX_GPU_SORTED_EVENTS: usize = 1024;

// Must match the PATH_* flags in tile_compute.wgsl.
pub(crate) const COMPUTE_PATH_NON_ZERO: u32 = 1;
pub(crate) const COMPUTE_PATH_INVERTED: u32 = 2;
pub(crate) const COMPUTE_PATH_OPAQUE: u32 = 4;
pub(crate) const COMPUTE_PATH_PRESORTED: u32 = 8;
/// Set with `COMPUTE_PATH_PRESORTED` on the paths sorted by the global sort
/// before the main dispatch. Only used on the CPU.
pub(crate) const COMPUTE_PATH_GLOBAL_SORT: u32 = 16;

const EDGE_TEXTURE_WIDTH: u32 = 2048;
const INSTANCE_SIZE: u64 = 16;
/// One `DrawIndexedIndirectArgs` per batch, for its opaque instances.
const DRAW_ARGS_SIZE: u64 = 20;
const MAX_DISPATCH_X: u32 = 65535;
/// Size in bytes of the staging chunks the events are written into.
const EVENT_CHUNK_SIZE: u32 = 16 * 1024;

/// Each path writes its instances into a range sized by an upper bound
/// computed on the CPU, and the unused instances are drawn as degenerate
/// quads. All paths are processed in a single dispatch.
///
/// Requires `wgpu::FeaturesWGPU::SUBGROUP`: the events are sorted with
/// subgroup shuffles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ComputeTilingOptions {
    /// With the depth buffer: append the opaque instances of each batch
    /// through the instance count of an indirect draw instead of writing
    /// them into per-path reserved ranges padded with null instances, in
    /// frames with at least this many paths. The opaque instances of a batch
    /// are then in dispatch order rather than front to back, which the depth
    /// test makes correct but which rejects fewer fragments when the paths of
    /// a batch run concurrently. `u32::MAX` disables it.
    pub indirect_opaque_min_paths: u32,
    /// Paths with more events than this are sorted by the global GPU sort
    /// (`global_sort.wgsl`) before the main dispatch. The other paths with
    /// more than `MAX_GPU_SORTED_EVENTS` events are sorted on the CPU, which
    /// is the default (`u32::MAX`): with the few large paths of typical
    /// scenes, the global sort's dispatches cost more GPU time than the CPU
    /// sort costs CPU time.
    pub global_sort_above: u32,
}

impl Default for ComputeTilingOptions {
    fn default() -> Self {
        ComputeTilingOptions {
            indirect_opaque_min_paths: 500,
            global_sort_above: u32::MAX,
        }
    }
}

const WG_SIZE: u32 = 128;
/// Number of events processed per thread.
/// It affects the number of threads assigned to each path (between 8 and `WG_SIZE` threads).
/// Several small paths share a workgroup.
const EVENTS_PER_THREAD: u32 = 4;

/// The paths processed with the same number of threads.
#[derive(Copy, Clone, Debug)]
struct Bucket {
    /// Range of the path list.
    start: u32,
    count: u32,
    gpu_sort: bool,
    group_size: u32,
    workgroups: u32,
}

/// Must match `Path` in tile_compute.wgsl.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct ComputePath {
    /// In words of the events buffer: the path's event keys, followed by
    /// its edges.
    pub event_offset: u32,
    /// Index of the path's first event among all events of the frame. The
    /// edges are stored at this index in the edge texture.
    pub edge_base: u32,
    pub event_count: u32,
    pub mask_offset: u32,
    pub mask_capacity: u32,
    pub opaque_offset: u32,
    pub opaque_capacity: u32,
    pub path_index: u32,
    pub flags: u32,
    pub max_tiles: u32,
    /// Index of the path's batch.
    pub batch: u32,
    /// For the global sort: the min corner of the tile box of the path's
    /// events, x | y << 16, and its size in tiles, w | h << 16.
    pub tile_min: u32,
    pub tile_size: u32,
}

impl ComputePath {
    fn encode(&self) -> [u32; 12] {
        [
            self.event_offset,
            self.event_count,
            self.mask_offset,
            self.mask_capacity,
            self.opaque_offset,
            self.opaque_capacity,
            self.path_index,
            self.flags,
            self.max_tiles,
            self.edge_base,
            self.batch,
            0,
        ]
    }
}

/// The instance ranges of a batch.
pub(crate) struct ComputeBatch {
    /// Index of the batch's draw parameters in the indirect buffer.
    pub index: u32,
    pub opaque: Range<u32>,
    pub mask: Range<u32>,
}

/// A copy from a staging buffer into the events buffer. Offsets and size
/// in bytes.
#[derive(Copy, Clone)]
struct EventCopy {
    staging_id: StagingBufferId,
    staging_offset: u32,
    dst_offset: u32,
    size: u32,
}

/// Per-frame input of the compute tiling, filled during `prepare`.
///
/// The events are written directly into mapped staging memory, in chunks
/// of `EVENT_CHUNK_SIZE` bytes, and copied into the events buffer during
/// the upload.
pub(crate) struct ComputeTilingInput {
    /// The pool the event chunks are allocated from. Must be set before
    /// pushing events.
    pub staging: Option<Arc<Mutex<StagingBufferPool>>>,
    /// Number of events pushed this frame.
    pub event_count: u32,
    /// Number of 32-bit words pushed this frame (event keys and edges).
    pub word_count: u32,
    event_copies: Vec<EventCopy>,
    /// Write cursor in the current staging chunk, valid for
    /// `chunk_remaining` words. The last of `event_copies` covers the
    /// chunk's words.
    chunk_ptr: *mut u32,
    chunk_remaining: u32,
    pub paths: Vec<ComputePath>,
    /// first_path, path_count, mask_offset, opaque_offset.
    pub batches: Vec<[u32; 4]>,
    pub instance_count: u32,
    /// Lay out the opaque instances of each batch in reverse path order, so
    /// that with the depth buffer the front-most tiles are drawn first and
    /// the depth test rejects the fragments they hide.
    pub front_to_back_opaque: bool,
    /// See `ComputeTilingOptions::global_sort_above`.
    pub global_sort_above: u32,
}

// Safety: `chunk_ptr` points into a mapped staging chunk owned by this
// input until the upload. It is only accessed through `&mut self`.
unsafe impl Send for ComputeTilingInput {}
unsafe impl Sync for ComputeTilingInput {}

impl ComputeTilingInput {
    pub fn new() -> Self {
        ComputeTilingInput {
            staging: None,
            event_count: 0,
            word_count: 0,
            event_copies: Vec::new(),
            chunk_ptr: std::ptr::null_mut(),
            chunk_remaining: 0,
            paths: Vec::new(),
            batches: Vec::new(),
            instance_count: 0,
            front_to_back_opaque: false,
            global_sort_above: u32::MAX,
        }
    }

    pub fn clear(&mut self) {
        self.clear_events();
        self.paths.clear();
        self.batches.clear();
        self.instance_count = 0;
    }

    fn clear_events(&mut self) {
        self.event_count = 0;
        self.word_count = 0;
        self.event_copies.clear();
        self.chunk_ptr = std::ptr::null_mut();
        self.chunk_remaining = 0;
    }

    /// Write words at the end of the input's events buffer.
    #[inline]
    pub fn push_words(&mut self, mut words: &[u32]) {
        while !words.is_empty() {
            if self.chunk_remaining == 0 {
                self.next_chunk();
            }
            let n = (self.chunk_remaining as usize).min(words.len());
            // Safety: the chunk has room for `chunk_remaining` words and
            // stays mapped until the upload.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), self.chunk_ptr, n) };
            self.chunk_ptr = unsafe { self.chunk_ptr.add(n) };
            self.chunk_remaining -= n as u32;
            self.event_copies.last_mut().unwrap().size += n as u32 * 4;
            self.word_count += n as u32;
            words = &words[n..];
        }
    }

    #[cold]
    fn next_chunk(&mut self) {
        let chunk = self.staging
            .as_ref()
            .expect("No staging buffer pool for the compute tiling events")
            .lock()
            .unwrap()
            .get_mapped_chunk(EVENT_CHUNK_SIZE);
        self.chunk_ptr = chunk.ptr as *mut u32;
        self.chunk_remaining = EVENT_CHUNK_SIZE / 4;
        self.event_copies.push(EventCopy {
            staging_id: chunk.id,
            staging_offset: chunk.offset.0,
            dst_offset: self.word_count * 4,
            size: 0,
        });
    }

    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    /// Copy the binning options of `other`.
    pub fn copy_options(&mut self, other: &ComputeTilingInput) {
        self.front_to_back_opaque = other.front_to_back_opaque;
        self.global_sort_above = other.global_sort_above;
        self.staging = other.staging.clone();
    }

    /// Move the events and paths of `other` to the end of this input.
    /// `other` must not have batches.
    ///
    /// Only the staging copies of the events move: their destination is
    /// offset to follow this input's events. Events pushed to this input
    /// afterwards start a new staging chunk.
    pub fn append(&mut self, other: &mut ComputeTilingInput) {
        debug_assert!(other.batches.is_empty());
        let base = self.event_count;
        let word_base = self.word_count;
        self.event_copies.extend(other.event_copies.iter().map(|c| EventCopy {
            dst_offset: c.dst_offset + word_base * 4,
            ..*c
        }));
        self.event_count += other.event_count;
        self.word_count += other.word_count;
        self.chunk_ptr = std::ptr::null_mut();
        self.chunk_remaining = 0;
        self.paths.extend(other.paths.iter().map(|p| ComputePath {
            event_offset: p.event_offset + word_base,
            edge_base: p.edge_base + base,
            ..*p
        }));
        other.clear_events();
        other.paths.clear();
    }

    /// Assign the instance ranges of the paths pushed since `first_path`
    /// and register them as a batch.
    ///
    /// The opaque instances of the batch come first, then the mask ones,
    /// each in path order.
    pub fn end_batch(&mut self, first_path: usize) -> Option<ComputeBatch> {
        let paths = &mut self.paths[first_path..];
        if paths.is_empty() {
            return None;
        }

        let opaque_start = self.instance_count;
        let mut offset = opaque_start;
        if self.front_to_back_opaque {
            for path in paths.iter_mut().rev() {
                path.opaque_offset = offset;
                offset += path.opaque_capacity;
            }
        } else {
            for path in paths.iter_mut() {
                path.opaque_offset = offset;
                offset += path.opaque_capacity;
            }
        }
        let index = self.batches.len() as u32;
        let mask_start = offset;
        for path in paths.iter_mut() {
            path.mask_offset = offset;
            path.batch = index;
            offset += path.mask_capacity;
        }
        self.instance_count = offset;

        self.batches.push([
            first_path as u32,
            paths.len() as u32,
            mask_start,
            opaque_start,
        ]);

        Some(ComputeBatch {
            index,
            opaque: opaque_start..mask_start,
            mask: mask_start..offset,
        })
    }
}

struct Pipelines {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tiling::compute"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, false),
                storage(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                storage(5, true),
                storage(6, false),
                storage(7, true),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tiling::compute"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });

        assert!(
            device.features().features_wgpu.contains(wgpu::FeaturesWGPU::SUBGROUP),
            "The compute tiling requires wgpu::FeaturesWGPU::SUBGROUP",
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tiling::compute"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/tile_compute.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tiling::reserved"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Pipelines { bind_group_layout, pipeline }
    }
}

/// A buffer that grows as needed and is re-created rather than resized.
struct GrowableBuffer {
    buffer: Option<wgpu::Buffer>,
    label: &'static str,
    usage: wgpu::BufferUsages,
}

impl GrowableBuffer {
    fn new(label: &'static str, usage: wgpu::BufferUsages) -> Self {
        GrowableBuffer { buffer: None, label, usage }
    }

    /// Returns true if the buffer was re-created.
    fn ensure(&mut self, device: &wgpu::Device, size: u64) -> bool {
        let size = size.max(4096);
        if self.buffer.as_ref().map_or(false, |b| b.size() >= size) {
            return false;
        }
        self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: size.next_power_of_two(),
            usage: self.usage,
            mapped_at_creation: false,
        }));
        true
    }

    fn get(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().unwrap()
    }
}


/// Radix digits, entries per block and threads per workgroup of
/// `global_sort.wgsl`.
const GSORT_RADIX: u32 = 256;
const GSORT_BLOCK: u32 = 1024;
const GSORT_MAX_PASSES: u32 = 4;
const GSORT_PARAMS_STRIDE: u64 = 256;
/// Up to this many blocks, the scatter sums the histograms itself instead of
/// reading the output of a scan dispatch.
const GSORT_INLINE_SCAN_BLOCKS: u32 = 64;

/// The segmented radix sort of the events of the paths flagged with
/// `COMPUTE_PATH_GLOBAL_SORT`, see `global_sort.wgsl`.
struct GlobalSort {
    bind_group_layout: wgpu::BindGroupLayout,
    init: wgpu::ComputePipeline,
    histogram: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    params: GrowableBuffer,
    paths: GrowableBuffer,
    keys: [GrowableBuffer; 2],
    vals: [GrowableBuffer; 2],
    hist: GrowableBuffer,
    src: GrowableBuffer,
    /// Reading from buffers 0 and writing to buffers 1, and the opposite.
    bind_groups: Option<[wgpu::BindGroup; 2]>,
    /// The entries of this frame's sort, 0 if there is none.
    count: u32,
    num_blocks: u32,
    passes: u32,
}

impl GlobalSort {
    fn new(device: &wgpu::Device) -> Self {
        use wgpu::BufferUsages as U;
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tiling::global_sort"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, false),
                storage(3, true),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                storage(8, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tiling::global_sort"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tiling::global_sort"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/global_sort.wgsl").into()),
        });
        let pipeline = |entry_point: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
        let storage_buffer = |label| GrowableBuffer::new(label, U::STORAGE | U::COPY_DST);
        GlobalSort {
            init: pipeline("gsort_init"),
            histogram: pipeline("gsort_histogram"),
            scan: pipeline("gsort_scan"),
            scatter: pipeline("gsort_scatter"),
            bind_group_layout,
            params: GrowableBuffer::new("tiling::global_sort::params", U::UNIFORM | U::COPY_DST),
            paths: storage_buffer("tiling::global_sort::paths"),
            keys: [storage_buffer("tiling::global_sort::keys0"), storage_buffer("tiling::global_sort::keys1")],
            vals: [storage_buffer("tiling::global_sort::vals0"), storage_buffer("tiling::global_sort::vals1")],
            hist: storage_buffer("tiling::global_sort::hist"),
            src: storage_buffer("tiling::global_sort::src"),
            bind_groups: None,
            count: 0,
            num_blocks: 0,
            passes: 0,
        }
    }

    /// Set up the sort of the paths flagged with `COMPUTE_PATH_GLOBAL_SORT`.
    /// Returns the number of bytes uploaded.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeTilingInput,
        events: &wgpu::Buffer,
        events_realloc: bool,
    ) -> u64 {
        // LargePath in global_sort.wgsl.
        let mut table: Vec<[u32; 8]> = Vec::new();
        let mut count = 0u32;
        let mut key_range = 0u64;
        for path in &input.paths {
            if path.flags & COMPUTE_PATH_GLOBAL_SORT == 0 {
                continue;
            }
            let (w, h) = (path.tile_size & 0xFFFF, path.tile_size >> 16);
            table.push([count, path.event_count, path.event_offset, key_range as u32, path.tile_min, w, 0, 0]);
            count += path.event_count;
            key_range += 2 * w as u64 * h as u64;
        }
        self.count = count;
        if count == 0 {
            return 0;
        }
        assert!(key_range <= 1 << 32, "Too many tiles in the global sort: {key_range}");
        let key_bits = 64 - (key_range - 1).leading_zeros();
        self.passes = key_bits.div_ceil(8).clamp(1, GSORT_MAX_PASSES);
        self.num_blocks = count.div_ceil(GSORT_BLOCK);
        assert!(self.num_blocks <= MAX_DISPATCH_X);

        let mut realloc = events_realloc;
        realloc |= self.params.ensure(device, GSORT_PARAMS_STRIDE * GSORT_MAX_PASSES as u64);
        realloc |= self.paths.ensure(device, table.len() as u64 * 32);
        for b in self.keys.iter_mut().chain(self.vals.iter_mut()) {
            realloc |= b.ensure(device, count as u64 * 4);
        }
        realloc |= self.hist.ensure(device, (GSORT_RADIX * (self.num_blocks + 1)) as u64 * 4);
        realloc |= self.src.ensure(device, count as u64 * 8);

        let mut params = vec![0u32; (GSORT_PARAMS_STRIDE / 4) as usize * GSORT_MAX_PASSES as usize];
        for pass in 0..self.passes {
            let p = &mut params[(pass as u64 * GSORT_PARAMS_STRIDE / 4) as usize..];
            p[0] = count;
            p[1] = self.num_blocks;
            p[2] = pass * 8;
            p[3] = (pass + 1 == self.passes) as u32;
            p[4] = table.len() as u32;
            p[5] = self.inline_scan() as u32;
        }
        queue.write_buffer(self.params.get(), 0, bytemuck::cast_slice(&params));
        queue.write_buffer(self.paths.get(), 0, bytemuck::cast_slice(&table));

        if realloc || self.bind_groups.is_none() {
            fn buffer(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
            }
            let bind_group = |from: usize| {
                let to = 1 - from;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tiling::global_sort"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.params.get(),
                                offset: 0,
                                size: wgpu::BufferSize::new(32),
                            }),
                        },
                        buffer(1, self.paths.get()),
                        buffer(2, events),
                        buffer(3, self.keys[from].get()),
                        buffer(4, self.vals[from].get()),
                        buffer(5, self.keys[to].get()),
                        buffer(6, self.vals[to].get()),
                        buffer(7, self.hist.get()),
                        buffer(8, self.src.get()),
                    ],
                })
            };
            self.bind_groups = Some([bind_group(0), bind_group(1)]);
        }

        (params.len() * 4 + table.len() * 32) as u64
    }

    fn inline_scan(&self) -> bool {
        self.num_blocks <= GSORT_INLINE_SCAN_BLOCKS
    }

    fn encode(&self, pass: &mut wgpu::ComputePass) {
        if self.count == 0 {
            return;
        }
        let bind_groups = self.bind_groups.as_ref().unwrap();
        let offset = |p: u32| [(p as u64 * GSORT_PARAMS_STRIDE) as u32];
        // The init pass writes buffers 1, and each pass's scatter writes the
        // other buffers than the ones it reads.
        let reading = |p: u32| &bind_groups[1 - (p as usize & 1)];
        pass.set_pipeline(&self.init);
        pass.set_bind_group(0, &bind_groups[0], &offset(0));
        pass.dispatch_workgroups(self.num_blocks, 1, 1);
        for p in 0..self.passes {
            if p > 0 {
                pass.set_pipeline(&self.histogram);
                pass.set_bind_group(0, reading(p), &offset(p));
                pass.dispatch_workgroups(self.num_blocks, 1, 1);
            }
            if !self.inline_scan() {
                pass.set_pipeline(&self.scan);
                pass.set_bind_group(0, reading(p), &offset(p));
                pass.dispatch_workgroups(GSORT_RADIX, 1, 1);
            }
            pass.set_pipeline(&self.scatter);
            pass.set_bind_group(0, reading(p), &offset(p));
            pass.dispatch_workgroups(self.num_blocks, 1, 1);
        }
    }
}

/// GPU resources of the compute tiling.
pub(crate) struct ComputeTiling {
    pub options: ComputeTilingOptions,
    pub input: ComputeTilingInput,
    pipelines: Option<Pipelines>,
    params: GrowableBuffer,
    paths: GrowableBuffer,
    path_list: GrowableBuffer,
    /// Number of workgroups of the dispatch.
    workgroups: u32,
    events: GrowableBuffer,
    instances: GrowableBuffer,
    batches: GrowableBuffer,
    draw_args: GrowableBuffer,
    edge_texture: Option<(wgpu::Texture, wgpu::TextureView)>,
    bind_group: Option<wgpu::BindGroup>,
    /// Same layout as the regular tiling bind group with the edge texture
    /// written by the compute shaders.
    pub render_bind_group: Option<wgpu::BindGroup>,
    render_bind_group_paths_epoch: u32,
    global_sort: Option<GlobalSort>,
}

impl ComputeTiling {
    pub fn new(options: ComputeTilingOptions) -> Self {
        use wgpu::BufferUsages as U;
        ComputeTiling {
            options,
            input: ComputeTilingInput::new(),
            pipelines: None,
            params: GrowableBuffer::new("tiling::compute::params", U::UNIFORM | U::COPY_DST),
            paths: GrowableBuffer::new("tiling::compute::paths", U::STORAGE | U::COPY_DST),
            path_list: GrowableBuffer::new("tiling::compute::path_list", U::STORAGE | U::COPY_DST),
            workgroups: 0,
            events: GrowableBuffer::new("tiling::compute::events", U::STORAGE | U::COPY_DST),
            instances: GrowableBuffer::new("tiling::compute::instances", U::STORAGE | U::VERTEX),
            batches: GrowableBuffer::new("tiling::compute::batches", U::STORAGE | U::COPY_DST),
            draw_args: GrowableBuffer::new("tiling::compute::draw_args", U::STORAGE | U::INDIRECT | U::COPY_DST),
            edge_texture: None,
            bind_group: None,
            render_bind_group: None,
            render_bind_group_paths_epoch: u32::MAX,
            global_sort: None,
        }
    }

    pub fn begin_frame(&mut self) {
        self.input.clear();
    }

    /// Upload the input and make sure the resources are large enough.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        staging_buffers: &StagingBufferPool,
        paths_store: &GpuBufferResources,
        render_layout: &wgpu::BindGroupLayout,
    ) -> u64 {
        if self.input.is_empty() {
            return 0;
        }

        if self.pipelines.is_none() {
            self.pipelines = Some(Pipelines::new(device));
        }

        let (path_list, table_start) = self.build_path_list();

        let input = &self.input;
        let mut realloc = false;
        realloc |= self.params.ensure(device, 16);
        realloc |= self.path_list.ensure(device, path_list.len() as u64 * 4);
        realloc |= self.paths.ensure(device, input.paths.len() as u64 * 48);
        realloc |= self.events.ensure(device, input.word_count as u64 * 4);
        realloc |= self.instances.ensure(device, input.instance_count as u64 * INSTANCE_SIZE);
        realloc |= self.batches.ensure(device, input.batches.len() as u64 * 16);
        realloc |= self.draw_args.ensure(device, input.batches.len() as u64 * DRAW_ARGS_SIZE);

        let rows = input.event_count.div_ceil(EDGE_TEXTURE_WIDTH).max(1);
        let current_rows = self.edge_texture.as_ref().map_or(0, |(t, _)| t.height());
        if current_rows < rows {
            let max_rows = device.limits().max_texture_dimension_2d;
            assert!(rows <= max_rows, "Too many edges for the compute tiling: {}", input.event_count);
            let height = rows.next_power_of_two().min(max_rows);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("tiling::compute::edges"),
                size: wgpu::Extent3d { width: EDGE_TEXTURE_WIDTH, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            self.edge_texture = Some((texture, view));
            realloc = true;
            self.render_bind_group = None;
        }

        let params = [table_start, self.workgroups, 0, self.opaque_mode(device)];
        queue.write_buffer(self.params.get(), 0, bytemuck::cast_slice(&params));
        queue.write_buffer(self.path_list.get(), 0, bytemuck::cast_slice(&path_list));
        let paths: Vec<[u32; 12]> = input.paths.iter().map(ComputePath::encode).collect();
        queue.write_buffer(self.paths.get(), 0, bytemuck::cast_slice(&paths));
        // Copies of consecutive chunks of a staging buffer that land next to
        // each other are merged.
        let mut pending: Option<EventCopy> = None;
        for copy in input.event_copies.iter().copied().chain(std::iter::once(EventCopy {
            staging_id: StagingBufferId(u32::MAX),
            staging_offset: 0,
            dst_offset: 0,
            size: 0,
        })) {
            if let Some(p) = &mut pending {
                if p.staging_id == copy.staging_id
                    && p.staging_offset + p.size == copy.staging_offset
                    && p.dst_offset + p.size == copy.dst_offset
                {
                    p.size += copy.size;
                    continue;
                }
                encoder.copy_buffer_to_buffer(
                    staging_buffers.get_handle(p.staging_id),
                    p.staging_offset as u64,
                    self.events.get(),
                    p.dst_offset as u64,
                    p.size as u64,
                );
            }
            pending = Some(copy);
        }
        queue.write_buffer(self.batches.get(), 0, bytemuck::cast_slice(&input.batches));
        if self.indirect_opaque() {
            // The shader increments the opaque instance counts and, allocating
            // downwards, decrements first_instance from the batch's capacity.
            let downwards = self.opaque_mode(device) == 2;
            let args: Vec<u32> = input.batches.iter().flat_map(|b| {
                let first = if downwards { b[2] - b[3] } else { 0 };
                [6, 0, 0, 0, first]
            }).collect();
            queue.write_buffer(self.draw_args.get(), 0, bytemuck::cast_slice(&args));
        }
        let mut uploaded = 0;
        if input.paths.iter().any(|p| p.flags & COMPUTE_PATH_GLOBAL_SORT != 0) || self.global_sort.is_some() {
            let global_sort = self.global_sort.get_or_insert_with(|| GlobalSort::new(device));
            uploaded += global_sort.upload(device, queue, input, self.events.get(), realloc) as usize;
        }
        uploaded += 16 + paths.len() * 48 + input.word_count as usize * 4 + input.batches.len() * 16;

        if realloc || self.bind_group.is_none() {
            fn buffer(binding: u32, b: &GrowableBuffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry { binding, resource: b.get().as_entire_binding() }
            }
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tiling::compute"),
                layout: &self.pipelines.as_ref().unwrap().bind_group_layout,
                entries: &[
                    buffer(0, &self.params),
                    buffer(1, &self.paths),
                    buffer(2, &self.events),
                    buffer(3, &self.instances),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.edge_texture.as_ref().unwrap().1),
                    },
                    buffer(5, &self.batches),
                    buffer(6, &self.draw_args),
                    buffer(7, &self.path_list),
                ],
            }));
        }

        if self.render_bind_group.is_none() || self.render_bind_group_paths_epoch != paths_store.epoch() {
            self.render_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tiling::compute::render"),
                layout: render_layout,
                entries: &[
                    paths_store.as_bind_group_entry(0).unwrap(),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.edge_texture.as_ref().unwrap().1),
                    },
                ],
            }));
            self.render_bind_group_paths_epoch = paths_store.epoch();
        }

        uploaded as u64
    }

    /// The path list followed by the workgroup table, and the start of the
    /// table. Entry i of the table holds the path list index of workgroup i's
    /// first path, then its path count | log2(group size) << 16. Sets
    /// `workgroups`.
    ///
    /// The workgroups with one path per workgroup go first, so that the
    /// longest ones don't start last. The others are in path order: nearby
    /// paths have nearby events and instance ranges, and workgroups that run
    /// together access memory with better locality than in group size order.
    fn build_path_list(&mut self) -> (Vec<u32>, u32) {
        // Indexed by gpu_sort as usize * 5 + log2(group_size / 8).
        let mut lists: [Vec<u32>; 10] = Default::default();
        for (idx, path) in self.input.paths.iter().enumerate() {
            let n = path.event_count;
            let sort = path.flags & COMPUTE_PATH_PRESORTED == 0;
            let mut group_size = n.div_ceil(EVENTS_PER_THREAD).next_power_of_two();
            if sort {
                // A group of N threads sorts in a slice of 8 * N events.
                group_size = group_size.max(n.div_ceil(8).next_power_of_two());
            }
            let group_size = group_size.clamp(8, WG_SIZE);
            let class = (group_size / 8).trailing_zeros() as usize;
            lists[sort as usize * 5 + class].push(idx as u32);
        }

        let mut buckets = Vec::new();
        let mut path_list = Vec::with_capacity(self.input.paths.len() * 2);
        for (i, list) in lists.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            buckets.push(Bucket {
                start: path_list.len() as u32,
                count: list.len() as u32,
                gpu_sort: i >= 5,
                group_size: 8 << (i % 5),
                workgroups: 0,
            });
            path_list.extend_from_slice(list);
        }

        let table_start = path_list.len() as u32;
        // (has several paths, first path, path list index, table entry)
        let mut entries = Vec::new();
        for bucket in &mut buckets {
            let groups = WG_SIZE / bucket.group_size;
            let log2 = bucket.group_size.trailing_zeros();
            bucket.workgroups = bucket.count.div_ceil(groups);
            for w in 0..bucket.workgroups {
                let first = w * groups;
                let first_path = path_list[(bucket.start + first) as usize];
                entries.push((
                    bucket.group_size != WG_SIZE,
                    first_path,
                    bucket.start + first,
                    groups.min(bucket.count - first) | log2 << 16,
                ));
            }
        }
        entries.sort_unstable_by_key(|e| (e.0, e.1));
        for e in &entries {
            path_list.push(e.2);
            path_list.push(e.3);
        }
        self.workgroups = entries.len() as u32;

        if crate::cpu_profile::level() > 0 {
            for bucket in &buckets {
                let list = &path_list[bucket.start as usize..(bucket.start + bucket.count) as usize];
                let paths = list.iter().map(|&p| &self.input.paths[p as usize]);
                let events: u32 = paths.clone().map(|p| p.event_count).sum();
                let slots: u32 = paths.map(|p| p.mask_capacity + p.opaque_capacity).sum();
                println!(
                    "tiling-bucket: {}{} paths={} events={} slots={} workgroups={}",
                    if bucket.gpu_sort { "sort" } else { "presorted" },
                    bucket.group_size,
                    bucket.count,
                    events,
                    slots,
                    bucket.workgroups,
                );
            }
        }

        (path_list, table_start)
    }

    /// Record the dispatch, in a profiler query if a profiler is provided.
    pub fn encode(&self, pass: &mut wgpu::ComputePass, profiler: Option<&GpuProfiler>) {
        if self.input.is_empty() {
            return;
        }

        if let Some(global_sort) = self.global_sort.as_ref().filter(|s| s.count > 0) {
            let query = profiler.map(|p| p.begin_query("tiling::global sort", &mut *pass));
            global_sort.encode(pass);
            if let (Some(p), Some(q)) = (profiler, query) {
                p.end_query(&mut *pass, q);
            }
        }

        let query = profiler.map(|p| p.begin_query("tiling::reserved", &mut *pass));
        pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
        pass.set_pipeline(&self.pipelines.as_ref().unwrap().pipeline);
        dispatch(pass, self.workgroups);
        if let (Some(p), Some(q)) = (profiler, query) {
            p.end_query(&mut *pass, q);
        }
    }

    /// Whether the opaque instances are drawn with the indirect draw
    /// arguments (see `ComputeTilingOptions::indirect_opaque_min_paths`). Requires the
    /// depth buffer: without it, the opaque instances must be drawn in path
    /// order.
    pub fn indirect_opaque(&self) -> bool {
        self.input.paths.len() >= self.options.indirect_opaque_min_paths as usize
            && self.input.front_to_back_opaque
    }

    /// `Params::opaque_mode` of the reserved dispatches: 0 for the reserved
    /// ranges, 1 to append the opaque instances, 2 to allocate them
    /// downwards (front-most paths first), which needs non-zero
    /// first_instance in indirect draws.
    fn opaque_mode(&self, device: &wgpu::Device) -> u32 {
        if !self.indirect_opaque() {
            return 0;
        }
        let first_instance = wgpu::FeaturesWebGPU::INDIRECT_FIRST_INSTANCE;
        if device.features().features_webgpu.contains(first_instance) { 2 } else { 1 }
    }

    pub fn instances(&self) -> &wgpu::Buffer {
        self.instances.get()
    }

    pub fn draw_args(&self) -> &wgpu::Buffer {
        self.draw_args.get()
    }
}

/// Dispatch one workgroup per item, wrapping into the second dimension
/// past the per-dimension limit.
fn dispatch(pass: &mut wgpu::ComputePass, count: u32) {
    if count == 0 {
        return;
    }
    let x = count.min(MAX_DISPATCH_X);
    let y = count.div_ceil(MAX_DISPATCH_X);
    pass.dispatch_workgroups(x, y, 1);
}

/// Byte offset of a batch's draw parameters in the indirect buffer.
pub(crate) fn draw_args_offset(batch: u32) -> u64 {
    batch as u64 * DRAW_ARGS_SIZE
}

pub(crate) fn instance_byte_range(range: &Range<u32>) -> Range<u64> {
    range.start as u64 * INSTANCE_SIZE..range.end as u64 * INSTANCE_SIZE
}
