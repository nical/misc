use core::allocator::frame::{FrameAllocator, FrameVec};
use core::batching::{BatchFlags, BatchHandle, BatchId, BatchIndex, BatchStore};
use core::compute_request::{ComputeRequest, RenderPassIndex};
use core::render_pass::{BuiltRenderPass, PassKind, RenderCommandId, RenderCommands, RenderPassConfig, RenderPassContext, BrushId, ZIndex};
use core::shading::{
    GeometryId, BlendMode, PrepareRenderPipelines, RenderPipelineIndex, RenderPipelineKey,
};
use core::gpu::{GpuBuffer, GpuBufferWriter, StreamId, TransferOps, UploadStats};
use core::pattern::BuiltPattern;
use core::shape::FilledPath;
use core::render_task::RenderTask;
use core::transform::{Transform, TransformId, Transforms};
use core::units::{point, LocalRect, SurfaceIntRect, SurfaceRect};
use core::{wgpu, PrepareContext, UploadContext};
use core::utils::DrawHelper;

use crate::compute::{self, ComputeTiling, ComputeTilingInput};
use crate::cpu_profile::{self, FrameProfile, StepTicks};
use crate::occlusion::OcclusionBuffer;
use crate::tiler::{EncodedTileInstance, Tiler, TilerOutput};
use crate::{FillOptions, Occlusion, RendererOptions, TileGpuResources};

use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) struct BatchInfo {
    pattern: BuiltPattern,
    opaque_draw: Option<Draw>,
    masked_draw: Option<Draw>,
    blend_mode: BlendMode,
    /// Index of the batch's draw parameters in the compute tiling's indirect
    /// buffer, if the batch's tiles are produced by the compute tiling.
    compute_batch: Option<u32>,
}

struct Draw {
    stream_id: Option<StreamId>,
    tiles: Range<u32>,
    pipeline: RenderPipelineIndex,
}

#[derive(Clone)]
enum Shape {
    Path(FilledPath),
    Surface,
}

impl Shape {
    pub fn aabb(&self) -> Option<LocalRect> {
        match self {
            // TODO: return the correct aabb for inverted shapes.
            Shape::Path(shape) => Some(*shape.path.aabb()),
            Shape::Surface => None,
        }
    }
}

pub(crate) struct Fill {
    shape: Shape,
    task: RenderTask,
    pattern: BuiltPattern,
    transform: TransformId,
    z_index: ZIndex,
}

#[derive(Default)]
pub(crate) struct PassData {
    pub(crate) mask_instances: Option<StreamId>,
    pub(crate) opaque_instances: Option<StreamId>,
}

pub struct TileBrush {
    pub(crate) brush_id: BrushId,
    pub tolerance: f32,
    pub(crate) occlusion: Occlusion,
    pub(crate) no_opaque_batches: bool,
    pub(crate) back_to_front: bool,
    pub(crate) tiler: Tiler,

    pub(crate) batches: BatchHandle<Fill, BatchInfo, PassData>,
    pub(crate) geometry: GeometryId,

    pub path_transfer_ops: FrameVec<TransferOps>,
    pub edge_transfer_ops: FrameVec<TransferOps>,

    pub(crate) resources: TileGpuResources,
    pub parallel: bool,

    // Recycled between frames to avoid re-growing them from scratch.
    pub(crate) mask_tiles_scratch: Vec<EncodedTileInstance>,
    pub(crate) occlusion_scratch: OcclusionBuffer,
    /// The workers' tilers and chunk outputs of the parallel compute binning.
    pub(crate) compute_tilers: Vec<Tiler>,
    pub(crate) compute_chunks: Vec<ComputeTilingInput>,

    /// Set when the sort and scan run in compute shaders.
    pub(crate) compute: Option<ComputeTiling>,

    pub(crate) profile: FrameProfile,
}

impl TileBrush {
    pub fn begin_frame(&mut self) {
        self.path_transfer_ops.clear();
        self.edge_transfer_ops.clear();
        if let Some(compute) = &mut self.compute {
            compute.begin_frame();
        }
    }

    pub fn uses_compute_tiling(&self) -> bool {
        self.compute.is_some()
    }

    pub fn fill_path<P: Into<FilledPath>>(
        &self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: P,
        pattern: BuiltPattern,
    ) {
        self.fill_shape(ctx, transform, Shape::Path(path.into()), pattern);
    }

    pub fn fill_surface(
        &self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        pattern: BuiltPattern,
    ) {
        self.fill_shape(ctx, transform, Shape::Surface, pattern);
    }

    fn fill_shape(
        &self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        shape: Shape,
        mut pattern: BuiltPattern,
    ) {
        let transform_id = transform.id();
        let z_index = ctx.z_indices.push();

        let aabb = if let Some(aabb) = shape.aabb() {
            transform
                .matrix()
                .outer_transformed_box(&aabb)
        } else {
            SurfaceRect {
                min: point(f32::MIN, f32::MIN),
                max: point(f32::MAX, f32::MAX),
            }
        };

        if self.no_opaque_batches {
            pattern.is_opaque = false;
        }

        self.batches.add(ctx, &pattern.batch_key(), &aabb, BatchFlags::empty(),
            || BatchInfo {
                pattern,
                opaque_draw: None,
                masked_draw: None,
                blend_mode: pattern.blend_mode,
                compute_batch: None,
            },
            |mut batch, task| {
                batch.push(Fill {
                    shape,
                    task: *task,
                    pattern,
                    transform: transform_id,
                    z_index,
                });
            }
        )
    }

    pub fn set_options(&mut self, options: &RendererOptions) {
        self.tolerance = options.tolerance;
        self.occlusion = options.occlusion;
        self.no_opaque_batches = options.no_opaque_batches;
        let current = self.compute.as_ref().map(|c| c.options);
        if current != options.compute_tiling {
            match (&mut self.compute, options.compute_tiling) {
                (Some(compute), Some(opts)) => compute.options = opts,
                (compute, opts) => *compute = opts.map(ComputeTiling::new),
            }
        }
    }

    /// Bin the fills on the CPU and leave the sort and scan to the compute
    /// shaders.
    ///
    /// With `parallel`, the batches are split into chunks of fills that the
    /// workers bin into their own inputs. The chunks are then appended in
    /// order, so the compute input is the same as when binning on one thread.
    ///
    /// The dispatches produce the instances of all of the frame's tiling
    /// batches, so they are requested before the first pass that draws one.
    fn prepare_compute(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        self.path_transfer_ops = FrameVec::new_in(ctx.allocator.clone());
        self.edge_transfer_ops = FrameVec::new_in(ctx.allocator.clone());
        let mut path_store = self.resources.paths.begin_frame(ctx.staging_buffers.clone());

        let mut compute = self.compute.take().unwrap();
        compute.input.front_to_back_opaque = self.occlusion.gpu;
        compute.input.global_sort_above = compute.options.global_sort_above;
        compute.input.staging = Some(ctx.staging_buffers.clone());

        // Render pass batches in drawing order, with the size of their target.
        let mut batch_ids: Vec<(usize, BatchIndex, SurfaceIntRect)> = Vec::new();
        let mut first_consumer: Option<RenderPassIndex> = None;
        for (pass_index, pass) in passes.iter().enumerate() {
            if pass.kind() != PassKind::Render {
                continue;
            }
            if self.occlusion.gpu {
                debug_assert!(pass.config().depth);
            }
            let size = SurfaceIntRect::from_size(pass.surface_size());
            for batch_id in pass.batches().iter().filter(|batch| batch.brush == self.brush_id) {
                first_consumer.get_or_insert(pass_index);
                batch_ids.push((pass_index, batch_id.index, size));
            }
        }

        if let Some(pass) = first_consumer {
            let command = RenderCommandId::new(self.brush_id, 0);
            ctx.compute.request(ComputeRequest::new(command).before(pass));
        }

        self.path_transfer_ops.clear();
        self.edge_transfer_ops.clear();

        if self.parallel && ctx.workers.num_workers() > 1 {
            self.bin_compute_parallel(ctx, &batch_ids, passes, &path_store, &mut compute);
        } else {
            let mut paths = path_store.write();
            for &(pass_index, batch_index, size) in &batch_ids {
                let first_path = compute.input.paths.len();
                self.tiler.begin_target(size);
                let (fills, _, _) = self.batches.get(passes[pass_index].batch_store(), batch_index);
                for fill in fills {
                    Self::bin_fill_compute(
                        &mut self.tiler,
                        fill,
                        ctx.transforms,
                        self.tolerance,
                        self.occlusion.gpu,
                        &mut paths,
                        &mut compute.input,
                    );
                }
                self.end_compute_batch(ctx, passes[pass_index].batch_store_mut(), batch_index, first_path, &mut compute.input);
            }
        }

        self.compute = Some(compute);
        self.path_transfer_ops.push(path_store.finish());
    }

    fn bin_compute_parallel(
        &mut self,
        ctx: &mut PrepareContext,
        batch_ids: &[(usize, BatchIndex, SurfaceIntRect)],
        passes: &mut [BuiltRenderPass],
        path_store: &GpuBuffer,
        compute: &mut ComputeTiling,
    ) {
        struct WorkerData {
            tiler: Tiler,
            paths: GpuBuffer,
        }

        struct Chunk<'a> {
            fills: &'a [Fill],
            target: SurfaceIntRect,
            output: ComputeTilingInput,
        }

        let num_workers = ctx.workers.num_workers();
        let mut worker_data = Vec::with_capacity(num_workers);
        let mut tilers = std::mem::take(&mut self.compute_tilers);
        for _ in 0..num_workers {
            // The per-step timings are only collected when binning on one thread.
            let tiler = tilers.pop().unwrap_or_else(Tiler::new);
            worker_data.push(WorkerData { tiler, paths: path_store.clone() });
        }
        let mut scratch = std::mem::take(&mut self.compute_chunks);

        // Enough chunks per worker to balance the load between paths of
        // different sizes, and big enough to amortize the per-chunk costs.
        let total_fills: usize = batch_ids
            .iter()
            .map(|(pass_index, b, _)| self.batches.get(passes[*pass_index].batch_store(), *b).0.len())
            .sum();
        let chunk_size = (total_fills / (num_workers * 8)).max(MIN_COMPUTE_CHUNK);

        let mut chunks = Vec::new();
        // Index of each batch's first chunk, and one past the last batch.
        let mut batch_chunks = Vec::with_capacity(batch_ids.len() + 1);
        for &(pass_index, batch_index, target) in batch_ids {
            batch_chunks.push(chunks.len());
            let (fills, _, _) = self.batches.get(passes[pass_index].batch_store(), batch_index);
            for fills in fills.chunks(chunk_size) {
                let mut output = scratch.pop().unwrap_or_else(ComputeTilingInput::new);
                output.copy_options(&compute.input);
                chunks.push(Chunk { fills, target, output });
            }
        }
        batch_chunks.push(chunks.len());

        {
            let transforms = ctx.transforms;
            let tolerance = self.tolerance;
            let gpu_occlusion = self.occlusion.gpu;
            let mut workers = ctx.workers.with_data(&mut worker_data);
            workers.slice_for_each_mut(&mut chunks, &|ctx, chunks| {
                let (_, worker) = ctx.data();
                let mut paths = worker.paths.write();
                for chunk in chunks {
                    worker.tiler.begin_target(chunk.target);
                    for fill in chunk.fills {
                        Self::bin_fill_compute(
                            &mut worker.tiler,
                            fill,
                            transforms,
                            tolerance,
                            gpu_occlusion,
                            &mut paths,
                            &mut chunk.output,
                        );
                    }
                }
            });
        }

        let mut outputs: Vec<ComputeTilingInput> = chunks.into_iter().map(|c| c.output).collect();
        for (i, &(pass_index, batch_index, _)) in batch_ids.iter().enumerate() {
            let first_path = compute.input.paths.len();
            for output in &mut outputs[batch_chunks[i]..batch_chunks[i + 1]] {
                compute.input.append(output);
            }
            self.end_compute_batch(ctx, passes[pass_index].batch_store_mut(), batch_index, first_path, &mut compute.input);
        }

        outputs.append(&mut scratch);
        self.compute_chunks = outputs;
        for mut worker in worker_data {
            self.path_transfer_ops.push(worker.paths.finish());
            self.compute_tilers.push(worker.tiler);
        }
    }

    fn bin_fill_compute(
        tiler: &mut Tiler,
        fill: &Fill,
        transforms: &Transforms,
        tolerance: f32,
        gpu_occlusion: bool,
        paths: &mut GpuBufferWriter,
        input: &mut ComputeTilingInput,
    ) {
        // Drawing a batch's opaque tiles before its mask tiles is only
        // correct if occlusion culling discards the content they cover.
        // The compute tiling can't do CPU occlusion culling, so solid
        // tiles are only opaque with the depth buffer.
        let mut pattern = fill.pattern;
        pattern.is_opaque &= gpu_occlusion;

        tiler.set_scissor_rect(fill.task.bounds.to_i32());
        let transform = transforms.get(fill.transform).matrix();
        match &fill.shape {
            Shape::Path(shape) => {
                let aabb = transform.outer_transformed_box(shape.path.aabb());
                let options = FillOptions::new()
                    .with_transform(Some(transform))
                    .with_fill_rule(shape.fill_rule)
                    .with_z_index(fill.z_index)
                    .with_tolerance(tolerance)
                    .with_inverted(shape.inverted)
                    .with_render_task(fill.task.gpu_address)
                    .with_aabb(Some(aabb));
                tiler.fill_path_compute(shape.path.iter(), &options, &pattern, paths, input);
            }
            Shape::Surface => {
                let opacity = 1.0; // TODO
                tiler.fill_surface_compute(&pattern, opacity, fill.z_index, fill.task.gpu_address, paths, input);
            }
        }
    }

    /// Register the paths pushed since `first_path` as the batch's compute
    /// batch and set up its draws.
    fn end_compute_batch(
        &mut self,
        ctx: &mut PrepareContext,
        batch_store: &mut BatchStore,
        batch_index: BatchIndex,
        first_path: usize,
        input: &mut ComputeTilingInput,
    ) {
        let Some(ranges) = input.end_batch(first_path) else {
            return;
        };

        let shaders = &mut ctx.workers.data().pipelines;
        let (_, surface, info) = self.batches.get_mut(batch_store, batch_index);
        let draw_config = surface.draw_config(true, None);
        info.compute_batch = Some(ranges.index);
        if !ranges.opaque.is_empty() {
            info.opaque_draw = Some(Draw {
                stream_id: None,
                tiles: ranges.opaque,
                pipeline: shaders.prepare(RenderPipelineKey::new(
                    self.geometry,
                    info.pattern.shader,
                    BlendMode::Overwrite,
                    draw_config,
                )),
            });
        }
        if !ranges.mask.is_empty() {
            info.masked_draw = Some(Draw {
                stream_id: None,
                tiles: ranges.mask,
                pipeline: shaders.prepare(RenderPipelineKey::new(
                    self.geometry,
                    info.pattern.shader,
                    info.blend_mode.with_alpha(true),
                    draw_config,
                )),
            });
        }
    }

    pub fn prepare_single_thread(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        if passes.iter().all(|pass| self.batches.is_empty(pass.batch_store())) {
            return;
        }

        self.path_transfer_ops = FrameVec::new_in(ctx.allocator.clone());
        self.edge_transfer_ops = FrameVec::new_in(ctx.allocator.clone());
        let transforms = &ctx.transforms;
        let worker_data = &mut ctx.workers.data();
        let shaders = &mut worker_data.pipelines;
        let instances = &mut worker_data.instances;

        let mut edge_store = self.resources.edges.begin_frame(ctx.staging_buffers.clone());
        let mut path_store = self.resources.paths.begin_frame(ctx.staging_buffers.clone());

        let opaque_stream = instances.next_stream_id();
        self.mask_tiles_scratch.clear();
        let mut tiles = TilerOutput {
            opaque_tiles: instances.write(opaque_stream, 0),
            mask_tiles: std::mem::take(&mut self.mask_tiles_scratch),
            paths: path_store.write(),
            edges: edge_store.write(),
            occlusion: std::mem::replace(&mut self.occlusion_scratch, OcclusionBuffer::disabled()),
        };

        for pass in passes {
            if pass.kind() != PassKind::Render {
                continue;
            }
            if self.occlusion.gpu {
                debug_assert!(pass.config().depth);
            }

            let size = pass.surface_size();
            self.tiler.begin_target(SurfaceIntRect::from_size(size));
            if self.occlusion.cpu {
                tiles.occlusion.init(size.width as u32, size.height as u32);
            } else {
                tiles.occlusion.disable();
            }

            let id = self.brush_id;
            let (batch_ids, batch_store) = pass.batches_and_store_mut();
            let batches = batch_ids.iter().filter(|batch| batch.brush == id);
            if self.back_to_front {
                for batch_id in batches.rev() {
                    self.prepare_batch(*batch_id, transforms, &mut tiles, shaders, batch_store);
                }
            } else {
                for batch_id in batches {
                    self.prepare_batch(*batch_id, transforms, &mut tiles, shaders, batch_store);
                }
            }

            let masked_stream = if tiles.mask_tiles.len() > 0 {
                let masked_stream = instances.next_stream_id();
                let mut mask_tile_writer = instances.write(masked_stream, 0);
                mask_tile_writer.push_slice(&tiles.mask_tiles);
                Some(masked_stream)
            } else {
                None
            };

            if let Some(pass_data) = self.batches.pass_data_mut(batch_store) {
                pass_data.mask_instances = masked_stream;
                pass_data.opaque_instances = if tiles.opaque_tiles.pushed_bytes() > 0 {
                    Some(opaque_stream)
                } else {
                    None
                };
            }
        }

        self.profile.instances = tiles.opaque_tiles.pushed_items::<EncodedTileInstance>()
            + tiles.mask_tiles.len() as u32;
        self.mask_tiles_scratch = std::mem::take(&mut tiles.mask_tiles);
        self.occlusion_scratch = std::mem::replace(&mut tiles.occlusion, OcclusionBuffer::disabled());
        std::mem::drop(tiles);

        self.edge_transfer_ops.push(edge_store.finish());
        self.path_transfer_ops.push(path_store.finish());
    }

    pub fn prepare_parallel(&mut self, prep_ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        self.path_transfer_ops = FrameVec::new_in(prep_ctx.allocator.clone());
        self.edge_transfer_ops = FrameVec::new_in(prep_ctx.allocator.clone());
        struct WorkerData {
            tiler: Tiler,
            edges: GpuBuffer,
            paths: GpuBuffer,
        }

        let edge_store = self.resources.edges.begin_frame(prep_ctx.staging_buffers.clone());
        let path_store = self.resources.paths.begin_frame(prep_ctx.staging_buffers.clone());

        let num_workers = prep_ctx.workers.num_workers();
        let mut worker_data = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            worker_data.push(WorkerData {
                tiler: Tiler::new(),
                edges: edge_store.clone(),
                paths: path_store.clone(),
            });
        }

        for pass in passes {
            if pass.kind() != PassKind::Render {
                continue;
            }
            let size = pass.surface_size();
            for wd in &mut worker_data {
                wd.tiler.begin_target(SurfaceIntRect::from_size(size));
            }

            unsafe {
                self.batches.par_iter_mut(
                    pass,
                    &mut prep_ctx.workers.with_data(&mut worker_data),
                    &|ctx, _batch, commands, surface, info| {
                        let added_opaque_tiles: AtomicU32 = AtomicU32::new(0);
                        let added_mask_tiles: AtomicU32 = AtomicU32::new(0);
                        let opaque_stream = ctx.data().0.instances.next_stream_id();
                        let masked_stream = ctx.data().0.instances.next_stream_id();

                        ctx.slice_for_each(&commands, &|ctx, fills, fill_idx| {
                            let (worker_data, tiler_data) = ctx.data();

                            let opaque_tiles = worker_data.instances.write(opaque_stream, fill_idx);
                            let mut tiles = TilerOutput {
                                opaque_tiles,
                                mask_tiles: Vec::new(),
                                paths: tiler_data.paths.write(),
                                edges: tiler_data.edges.write(),
                                occlusion: OcclusionBuffer::disabled(),
                            };

                            let sort_key = fills[0].z_index;

                            for fill in fills {
                                Self::prepare_fill(
                                    &mut tiler_data.tiler,
                                    &mut tiles,
                                    fill,
                                    prep_ctx.transforms,
                                    self.tolerance,
                                );
                            }
                            let opaque_tiles_count = tiles.opaque_tiles.pushed_items::<EncodedTileInstance>();
                            let mask_tiles_count = tiles.mask_tiles.len() as u32;

                            if opaque_tiles_count > 0 {
                                added_opaque_tiles.fetch_add(opaque_tiles_count, Ordering::Relaxed);
                            }
                            if mask_tiles_count > 0 {
                                added_mask_tiles.fetch_add(mask_tiles_count, Ordering::Relaxed);
                                // TODO: if processing front-to-back, reverse the instances.
                                let mut mask_tiles = worker_data.instances.write(masked_stream, sort_key);
                                mask_tiles.push_slice(&tiles.mask_tiles);
                            }
                        });

                        let draw_config = surface.draw_config(true, None);

                        let (core_data, _tiler_data) = ctx.data();

                        let opaque_tile_count = added_opaque_tiles.load(Ordering::Relaxed);
                        if opaque_tile_count > 0 {
                            info.opaque_draw = Some(Draw {
                                stream_id: Some(opaque_stream),
                                tiles: 0..opaque_tile_count,
                                pipeline: core_data.pipelines.prepare(RenderPipelineKey::new(
                                    self.geometry,
                                    info.pattern.shader,
                                    BlendMode::Overwrite,
                                    draw_config,
                                )),
                            });
                        }

                        let mask_tile_count = added_mask_tiles.load(Ordering::Relaxed);
                        if mask_tile_count > 0 {
                            info.masked_draw = Some(Draw {
                                stream_id: Some(masked_stream),
                                tiles: 0..mask_tile_count,
                                pipeline: core_data.pipelines.prepare(RenderPipelineKey::new(
                                    self.geometry,
                                    info.pattern.shader,
                                    info.blend_mode.with_alpha(true),
                                    draw_config,
                                )),
                            });
                        }
                    },
                );
            } // unsafe
        }

        self.edge_transfer_ops.clear();
        self.path_transfer_ops.clear();
        for worker in &mut worker_data {
            self.edge_transfer_ops.push(worker.edges.finish());
            self.path_transfer_ops.push(worker.paths.finish());
        }
    }

    fn prepare_batch(
        &mut self,
        batch_id: BatchId,
        transforms: &Transforms,
        tiles: &mut TilerOutput,
        shaders: &mut PrepareRenderPipelines,
        batches: &mut BatchStore,
    ) {
        let (commands, surface, info) = self.batches.get_mut(batches, batch_id.index);

        let opaque_tiles_start = tiles.opaque_tiles.pushed_items::<EncodedTileInstance>();
        let mask_tiles_start = tiles.mask_tiles.len() as u32;

        if self.back_to_front {
            for fill in commands.iter().rev() {
                Self::prepare_fill(
                    &mut self.tiler,
                    tiles,
                    fill,
                    transforms,
                    self.tolerance,
                );
            }
        } else {
            for fill in commands.iter() {
                Self::prepare_fill(
                    &mut self.tiler,
                    tiles,
                    fill,
                    transforms,
                    self.tolerance,
                );
            }
        }

        let opaque_tiles_end = tiles.opaque_tiles.pushed_items::<EncodedTileInstance>();
        let mask_tiles_end = tiles.mask_tiles.len() as u32;

        let draw_config = surface.draw_config(true, None);
        if opaque_tiles_end > opaque_tiles_start {
            info.opaque_draw = Some(Draw {
                stream_id: None,
                tiles: opaque_tiles_start..opaque_tiles_end,
                pipeline: shaders.prepare(RenderPipelineKey::new(
                    self.geometry,
                    info.pattern.shader,
                    BlendMode::Overwrite,
                    draw_config,
                )),
            })
        }

        if mask_tiles_end > mask_tiles_start {
            if self.back_to_front {
                // TODO: we can do better: instead of reversing and then copying, we can
                // copy each path's tile range into the writer in the right (reversed) order
                // since we don't rely on the ordering of the instances within a path.
                tiles.mask_tiles[mask_tiles_start as usize..mask_tiles_end as usize].reverse();
            }
            info.masked_draw = Some(Draw {
                stream_id: None,
                tiles: mask_tiles_start..mask_tiles_end,
                pipeline: shaders.prepare(RenderPipelineKey::new(
                    self.geometry,
                    info.pattern.shader,
                    info.blend_mode.with_alpha(true),
                    draw_config,
                )),
            })
        }
    }

    fn prepare_fill(
        tiler: &mut Tiler,
        tiles: &mut TilerOutput,
        fill: &Fill,
        transforms: &Transforms,
        tolerance: f32,
    ) {
        tiler.set_scissor_rect(fill.task.bounds.to_i32());
        let transform = transforms.get(fill.transform).matrix();

        match &fill.shape {
            Shape::Path(shape) => {
                let aabb = transform.outer_transformed_box(shape.path.aabb());
                let options = FillOptions::new()
                    .with_transform(Some(transform))
                    .with_fill_rule(shape.fill_rule)
                    .with_z_index(fill.z_index)
                    .with_tolerance(tolerance)
                    .with_inverted(shape.inverted)
                    .with_render_task(fill.task.gpu_address)
                    .with_aabb(Some(aabb));
                tiler.fill_path(shape.path.iter(), &options, &fill.pattern, tiles);
            }
            Shape::Surface => {
                let opacity = 1.0; // TODO
                tiler.fill_surface(&fill.pattern, opacity, fill.z_index, fill.task.gpu_address, tiles);
            }
        }
    }

    fn prepare_impl(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        if self.compute.is_some() {
            if passes.iter().any(|pass| !self.batches.is_empty(pass.batch_store())) {
                self.prepare_compute(ctx, passes);
            }
        } else if self.parallel {
            self.prepare_parallel(ctx, passes);
        } else {
            self.prepare_single_thread(ctx, passes);
        }
    }

    pub fn upload(&mut self, ctx: &mut UploadContext) -> UploadStats {
        let start = (cpu_profile::level() > 0).then(std::time::Instant::now);
        let mut compute_upload_ms = 0.0;
        let stats = self.upload_impl(ctx, &mut compute_upload_ms);
        if let Some(start) = start {
            self.profile.print(start.elapsed().as_secs_f64() * 1000.0, compute_upload_ms);
        }
        if std::env::var("TILING_CHECK_BOUNDS").is_ok() {
            let n = crate::tiler::CHECKED_PATHS.load(std::sync::atomic::Ordering::Relaxed);
            println!("tiling-check: {n} paths checked");
        }
        stats
    }

    fn upload_impl(&mut self, ctx: &mut UploadContext, compute_upload_ms: &mut f64) -> UploadStats {
        let mut stats = UploadStats::default();
        if self.path_transfer_ops.is_empty() && self.edge_transfer_ops.is_empty() {
            return stats;
        }

        let staging_buffers = ctx.resources.common.staging_buffers.lock().unwrap();

        stats += self.resources.paths.upload(
            &self.path_transfer_ops,
            &*staging_buffers,
            ctx.wgpu.device,
            ctx.wgpu.encoder
        );

        stats += self.resources.edges.upload(
            &self.edge_transfer_ops,
            &*staging_buffers,
            ctx.wgpu.device,
            ctx.wgpu.encoder
        );

        if let Some(compute) = &mut self.compute {
            let layout = &ctx.shaders.get_bind_group_layout(self.resources.bind_group_layout).handle;
            let start = std::time::Instant::now();
            let bytes = compute.upload(
                ctx.wgpu.device,
                ctx.wgpu.queue,
                ctx.wgpu.encoder,
                &*staging_buffers,
                &self.resources.paths,
                layout,
            );
            *compute_upload_ms = start.elapsed().as_secs_f64() * 1000.0;
            stats += UploadStats { bytes, copy_ops: 0 };
        }

        if self.resources.edges_epoch != self.resources.edges.epoch()
            || self.resources.paths_epoch != self.resources.paths.epoch() {
            self.resources.bind_group = ctx.wgpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tiling2::geom"),
                layout: &ctx.shaders.get_bind_group_layout(self.resources.bind_group_layout).handle,
                entries: &[
                    self.resources.paths.as_bind_group_entry(0).unwrap(),
                    self.resources.edges.as_bind_group_entry(1).unwrap(),
                ],
            });
            self.resources.edges_epoch = self.resources.edges.epoch();
            self.resources.paths_epoch = self.resources.paths.epoch();
        }

        stats
    }
}

/// Minimum number of fills per chunk of the parallel compute binning.
const MIN_COMPUTE_CHUNK: usize = 16;

const CMD_FLAGS_OPAQUE: u8 = 1;
const CMD_FLAGS_MASKED: u8 = 2;

impl core::Brush for TileBrush {
    fn name(&self) -> &'static str { "tiles" }

    fn prepare(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        let profile_level = cpu_profile::level();
        let start = (profile_level > 0).then(|| (std::time::Instant::now(), cpu_profile::ticks()));
        self.tiler.profile_steps = profile_level > 1;
        self.tiler.steps = StepTicks::default();
        self.profile = FrameProfile::default();

        self.prepare_impl(ctx, passes);

        if let Some((instant, ticks)) = start {
            self.profile.prepare_ms = instant.elapsed().as_secs_f64() * 1000.0;
            self.profile.prepare_ticks = cpu_profile::ticks() - ticks;
            self.profile.steps = self.tiler.steps;
            if let Some(pass) = passes.iter().find(|p| p.kind() == PassKind::Render) {
                let size = pass.surface_size();
                self.profile.target = (size.width, size.height);
            }
            if let Some(compute) = &self.compute {
                self.profile.paths = compute.input.paths.len() as u32;
                self.profile.events = compute.input.event_count;
                self.profile.instances = compute.input.instance_count;
            }
        }
    }

    fn add_render_commands(&self, batch_id: BatchId, commands: &mut RenderCommands) {
        let mut cmd: RenderCommandId = batch_id.into();
        if self.occlusion.gpu {
            let mut opaque_cmd = cmd;
            let mut masked_cmd = cmd;
            opaque_cmd.flags = CMD_FLAGS_OPAQUE;
            masked_cmd.flags = CMD_FLAGS_MASKED;
            commands.push_order_independent(opaque_cmd);
            commands.push(masked_cmd);
        } else {
            cmd.flags = CMD_FLAGS_OPAQUE | CMD_FLAGS_MASKED;
            commands.push(cmd);
        }
    }

    fn upload(&mut self, ctx: &mut UploadContext) -> UploadStats {
        self.upload(ctx)
    }

    fn end_frame(&mut self) {
        let allocator = FrameAllocator::fallback();
        self.path_transfer_ops = FrameVec::new_in(allocator.clone());
        self.edge_transfer_ops = FrameVec::new_in(allocator);
    }

    fn compute<'pass, 'resources: 'pass, 'tmp>(
        &self,
        _commands: &[RenderCommandId],
        ctx: core::RenderContext<'resources, 'tmp>,
        compute_pass: &mut wgpu::ComputePass<'pass>,
    ) {
        if let Some(compute) = &self.compute {
            compute.encode(compute_pass, Some(ctx.gpu_profiler));
        }
    }

    fn render<'pass, 'resources: 'pass, 'tmp>(
        &self,
        commands: &[RenderCommandId],
        _surface_info: &RenderPassConfig,
        ctx: core::RenderContext<'resources, 'tmp>,
        render_pass: &mut wgpu::RenderPass<'pass>,
    ) {
        let common_resources = &ctx.resources.common;
        let store = ctx.batch_store.expect("tiling: missing batch store");
        let (opaque_stream, mask_stream) = self.batches
            .pass_data(store)
            .map(|data| (data.opaque_instances, data.mask_instances))
            .unwrap_or((None, None));

        // TODO: previous version was grouping the mask and opaque instances
        // in a single instance range which avoided the need to re-bind.
        let opaque_buffer = common_resources.instances.resolve_buffer_slice(opaque_stream);
        let mask_buffer = common_resources.instances.resolve_buffer_slice(mask_stream);

        render_pass.set_index_buffer(
            common_resources.quad_ibo.slice(..),
            wgpu::IndexFormat::Uint16,
        );

        let compute = self.compute.as_ref().filter(|c| !c.input.is_empty());
        match compute {
            Some(compute) => {
                render_pass.set_bind_group(1, compute.render_bind_group.as_ref().unwrap(), &[]);
            }
            None => {
                render_pass.set_bind_group(1, &self.resources.bind_group, &[]);
            }
        }

        let mut helper = DrawHelper::new();

        for cmd in commands {
            let (_, _, batch) = self.batches.get(store, cmd.index);
            helper.resolve_and_bind(2, batch.pattern.bindings, ctx.bindings, render_pass);

            if let (Some(compute), Some(compute_batch)) = (compute, batch.compute_batch) {
                let draws = [
                    (CMD_FLAGS_OPAQUE, &batch.opaque_draw, false, "opaque tiles"),
                    (CMD_FLAGS_MASKED, &batch.masked_draw, true, "masked tiles"),
                ];
                for (flag, draw, is_mask, label) in draws {
                    let Some(draw) = draw else { continue };
                    if (cmd.flags & flag) == 0 {
                        continue;
                    }

                    let query = ctx.gpu_profiler.begin_query(label, render_pass);
                    render_pass.set_pipeline(ctx.render_pipelines.get(draw.pipeline).unwrap());
                    if !is_mask && compute.indirect_opaque() {
                        // The instances are packed at the start of the range
                        // and the count is only known on the GPU.
                        let range = compute::instance_byte_range(&draw.tiles);
                        render_pass.set_vertex_buffer(0, compute.instances().slice(range));
                        render_pass.draw_indexed_indirect(
                            compute.draw_args(),
                            compute::draw_args_offset(compute_batch),
                        );
                    } else {
                        render_pass.set_vertex_buffer(0, compute.instances().slice(..));
                        render_pass.draw_indexed(0..6, 0, draw.tiles.clone());
                    }
                    ctx.stats.draw_calls += 1;
                    ctx.gpu_profiler.end_query(render_pass, query);
                }
                continue;
            }

            if (cmd.flags & CMD_FLAGS_OPAQUE) != 0 {
                if let Some(opaque) = &batch.opaque_draw {
                    let opaque_buffer = opaque_buffer.or_else(&|| {
                        common_resources.instances.resolve_buffer_slice(opaque.stream_id)
                    });

                    let query = ctx.gpu_profiler.begin_query("opaque tiles", render_pass);

                    render_pass.set_vertex_buffer(0, opaque_buffer.unwrap());

                    let pipeline = ctx.render_pipelines.get(opaque.pipeline).unwrap();
                    let instances = opaque.tiles.clone();

                    render_pass.set_pipeline(pipeline);
                    render_pass.draw_indexed(0..6, 0, instances);
                    ctx.stats.draw_calls += 1;

                    ctx.gpu_profiler.end_query(render_pass, query);
                }
            }

            if (cmd.flags & CMD_FLAGS_MASKED) != 0 {
                if let Some(masked) = &batch.masked_draw {
                    let mask_buffer = mask_buffer.or_else(&|| {
                        common_resources.instances.resolve_buffer_slice(masked.stream_id)
                    });

                    let query = ctx.gpu_profiler.begin_query("masked tiles", render_pass);

                    render_pass.set_vertex_buffer(0, mask_buffer.unwrap());

                    let pipeline = ctx.render_pipelines.get(masked.pipeline).unwrap();
                    let instances = masked.tiles.clone();

                    render_pass.set_pipeline(pipeline);
                    render_pass.draw_indexed(0..6, 0, instances);
                    ctx.stats.draw_calls += 1;

                    ctx.gpu_profiler.end_query(render_pass, query);
                }
            }
        }
    }
}
