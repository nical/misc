use core::{
    BindingsId, Point, PrepareContext, UploadContext, bytemuck, gpu::{
        GpuBufferDescriptor, GpuBufferResources, GpuBufferWriter, GpuStreamWriter, StreamId, UploadStats,
    }, pattern::BuiltPattern, render_pass::{BuiltRenderPass, RenderCommandId}, render_task::RenderTaskAdress, shape::FilledPath, transform::Transform, units::LocalRect, wgpu
};
use core::transform::{TransformId, Transforms};
use core::allocator::frame::{FrameAllocator, FrameVec};
use core::batching::{BatchFlags, BatchHandle};
use core::render_pass::{RenderPassContext, BrushId, RenderPassConfig, ZIndex};
use core::shading::{GeometryId, BindGroupLayoutId, BlendMode, RenderPipelineIndex, RenderPipelineKey};
use core::utils::{DrawHelper, usize_range};

use core::lyon::{
    geom::{QuadraticBezierSegment, CubicBezierSegment, LineSegment},
    path::{PathSlice, PathEvent},
};
use std::ops::Range;

pub const PATTERN_KIND_COLOR: u32 = 0;
pub const PATTERN_KIND_SIMPLE_LINEAR_GRADIENT: u32 = 1;

struct BatchInfo {
    draws: Range<u32>,
    blend_mode: BlendMode,
}

#[derive(Clone)]
enum Shape {
    Path(FilledPath, f32),
    //Rect(LocalRect, f32),
    //Circle(Circle, f32),
}

impl Shape {
    pub fn aabb(&self) -> LocalRect {
        match self {
            // TODO: return the correct aabb for inverted shapes.
            Shape::Path(shape, r) => shape.path.aabb().inflate(*r, *r),
            //Shape::Rect(rect) => *rect,
            //Shape::Circle(circle) => circle.aabb(),
            //Shape::Mesh(mesh) => mesh.aabb,
            //Shape::StrokePath(path, width) => path.aabb().inflate(*width, *width),
        }
    }
}

struct Stroke {
    transform: TransformId,
    shape: Shape,
    pattern: BuiltPattern,
    z_index: ZIndex,
    render_task: RenderTaskAdress,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PathData {
    pub transform: [f32; 6],
    pub width: f32,
    pub pad0: f32,
    pub pattern: u32,
    pub z_index: u32,
    pub render_task: u32,
    pub pad2: u32,
    // Padding so that the size is a power of two (64 bytes), which lets the
    // GpuBuffer offset in items be used directly as an index in the shader.
    pub pad3: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CurveInstance {
    pub from: Point,
    pub ctrl1: Point,
    pub ctrl2: Point,
    pub to: Point,
    pub prev_ctrl: Point,
    pub path_index: u32,
    pub segment_counts: u32,
}

unsafe impl bytemuck::Zeroable for CurveInstance {}
unsafe impl bytemuck::Pod for CurveInstance {}
unsafe impl bytemuck::Zeroable for PathData {}
unsafe impl bytemuck::Pod for PathData {}

struct Draw {
    segment_count: u32,
    instances: Range<u32>,
    pattern_inputs: BindingsId,
    pipeline_idx: RenderPipelineIndex,
}

#[derive(Default)]
struct PassData {
    instances: Option<StreamId>,
}

pub struct MsaaStrokeBrush {
    brush_id: BrushId,
    pub tolerance: f32,

    batches: BatchHandle<Stroke, BatchInfo, PassData>,
    draws: FrameVec<Draw>,
    geometry: GeometryId,

    paths: GpuBufferResources,
    paths_epoch: u32,
    geom_bind_group: Option<wgpu::BindGroup>,
    geom_bind_group_layout: BindGroupLayoutId,
}

impl MsaaStrokeBrush {
    pub(crate) fn new(
        device: &wgpu::Device,
        brush_id: BrushId,
        geometry: GeometryId,
        geom_bind_group_layout: BindGroupLayoutId,
    ) -> Self {
        const MIN_SIZE: u32 = 1024 * 64;
        let paths_desc = GpuBufferDescriptor::Buffers {
            usages: wgpu::BufferUsages::STORAGE,
            default_alignment: std::mem::size_of::<PathData>() as u32,
            min_size: MIN_SIZE,
            label: Some("msaa-stroke::paths"),
        };
        let mut paths = GpuBufferResources::new(&paths_desc);
        paths.allocate(MIN_SIZE, device);
        let paths_epoch = paths.epoch();

        MsaaStrokeBrush {
            brush_id,
            tolerance: 0.25,

            draws: FrameVec::new_in(FrameAllocator::fallback()),
            batches: BatchHandle::new(brush_id),
            geometry,

            paths,
            paths_epoch,
            geom_bind_group: None,
            geom_bind_group_layout,
        }
    }

    pub fn supports_surface(&self, _surface: RenderPassConfig) -> bool {
        true
    }

    pub fn begin_frame(&mut self) {
        self.draws.clear();
    }

    pub fn stroke_path<P: Into<FilledPath>>(
        &self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: P,
        pattern: BuiltPattern,
        width: f32,
    ) {
        self.stroke_shape(ctx, transform, Shape::Path(path.into(), width), pattern);
    }

//    pub fn stroke_rect(&mut self, ctx: &mut Context, rect: LocalRect, pattern: BuiltPattern) {
//        self.stroke_shape(ctx, Shape::Rect(rect), pattern);
//    }
//
//    pub fn stroke_circle(&mut self, ctx: &mut Context, circle: Circle, pattern: BuiltPattern) {
//        self.stroke_shape(ctx, Shape::Circle(circle), pattern);
//    }

    fn stroke_shape(&self, ctx: &mut RenderPassContext, transform: &Transform, shape: Shape, pattern: BuiltPattern) {
        let transform_id = transform.id();
        let z_index = ctx.z_indices.push();

        let aabb = transform
            .matrix()
            .outer_transformed_box(&shape.aabb());

        let mut batch_flags = BatchFlags::empty();
        if pattern.is_opaque && ctx.config.depth {
            batch_flags |= BatchFlags::ORDER_INDEPENDENT;
        }
        self.batches.add(
            ctx,
            &pattern.batch_key(),
            &aabb,
            batch_flags,
            || BatchInfo {
                draws: 0..0,
                blend_mode: pattern.blend_mode,
            },
            |mut batch, task| {
                batch.push(Stroke {
                    shape: shape.clone(),
                    pattern,
                    transform: transform_id,
                    z_index,
                    render_task: task.gpu_address,
                });
            }
        );
    }

    pub fn prepare_impl(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        if passes.iter().all(|pass| self.batches.is_empty(pass.batch_store())) {
            return;
        }

        self.draws = FrameVec::new_in(ctx.allocator.clone());
        let transforms = &ctx.transforms;
        let worker_data = &mut ctx.workers.data();
        let shaders = &mut worker_data.pipelines;
        let instance_stream = worker_data.instances.next_stream_id();
        let mut instances = worker_data.instances.write(instance_stream, 0);
        let mut path_store = self.paths.begin_frame(ctx.staging_buffers.clone());
        let mut path_writer = path_store.write_items::<PathData>();

        let id = self.brush_id;

        for pass in passes {
            let (batch_ids, batch_store) = pass.batches_and_store_mut();
            if let Some(data) = self.batches.pass_data_mut(batch_store) {
                data.instances = Some(instance_stream);
            }
            for batch_id in batch_ids.iter().filter(|batch| batch.brush == id) {
                let (commands, surface, info) = self.batches.get_mut(batch_store, batch_id.index);

                let draw_start = self.draws.len() as u32;
                let mut key = commands
                    .first()
                    .as_ref()
                    .unwrap()
                    .pattern
                    .shader_and_bindings();

                let mut geom_start = instances.pushed_items::<CurveInstance>();

                let mut max_segments_per_instance = 1;
                for stroke in commands.iter() {
                    if key != stroke.pattern.shader_and_bindings() {
                        let end = instances.pushed_items::<CurveInstance>();
                        if end > geom_start {
                            self.draws.push(Draw {
                                segment_count: max_segments_per_instance,
                                instances: geom_start..end,
                                pattern_inputs: key.1,
                                pipeline_idx: shaders.prepare(RenderPipelineKey::new(
                                    self.geometry,
                                    key.0,
                                    info.blend_mode,
                                    surface.draw_config(true, None),
                                )),
                            });
                        }
                        geom_start = end;
                        key = stroke.pattern.shader_and_bindings();
                        max_segments_per_instance = 1;
                    }
                    self.prepare_stroke(stroke, transforms, &mut max_segments_per_instance, &mut instances, &mut path_writer);
                }

                let end = instances.pushed_items::<CurveInstance>();
                if end > geom_start {
                    self.draws.push(Draw {
                        segment_count: max_segments_per_instance, // TODO
                        instances: geom_start..end,
                        pattern_inputs: key.1,
                        pipeline_idx: shaders.prepare(RenderPipelineKey::new(
                            self.geometry,
                            key.0,
                            info.blend_mode,
                            surface.draw_config(true, None),
                        )),
                    });
                }

                let draws = draw_start..self.draws.len() as u32;
                info.draws = draws;
            }
        }

        drop(path_writer);
        path_store.finish(&mut self.paths);
    }

    fn prepare_stroke(
        &mut self,
        shape: &Stroke,
        transforms: &Transforms,
        max_segments_per_instance: &mut u32,
        instances: &mut GpuStreamWriter,
        paths: &mut GpuBufferWriter,
    ) {
        let transform = transforms.get(shape.transform).matrix();
        let z_index = shape.z_index;
        let pattern = shape.pattern.data;

        let &Shape::Path(.., width) = &shape.shape;

        let path_idx = paths
            .push(PathData {
                transform: transform.to_array(),
                width,
                pad0: 0.0,
                pattern,
                z_index,
                render_task: shape.render_task.to_u32(),
                pad2: 0,
                pad3: [0.0; 4],
            })
            .to_u32();

        match &shape.shape {
            Shape::Path(shape, ..) => {
                let scale = f32::max(transform.m11, transform.m22);
                let tolerance = self.tolerance / scale;
                write_curves(shape.path.as_slice(), path_idx, tolerance, instances, max_segments_per_instance);
            }
        }
    }

    pub fn upload(&mut self, ctx: &mut UploadContext) -> UploadStats {
        if !self.paths.needs_upload() {
            return UploadStats::default();
        }

        let staging_buffers = ctx.resources.common.staging_buffers.lock().unwrap();
        let stats = self
            .paths
            .upload(&staging_buffers, ctx.wgpu.device, ctx.wgpu.encoder);

        if self.paths_epoch != self.paths.epoch() || self.geom_bind_group.is_none() {
            self.geom_bind_group = Some(ctx.wgpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("msaa stroker geom"),
                layout: &ctx
                    .shaders
                    .get_bind_group_layout(self.geom_bind_group_layout)
                    .handle,
                entries: &[self.paths.as_bind_group_entry(0).unwrap()],
            }));
            self.paths_epoch = self.paths.epoch();
        }

        stats
    }
}

impl core::Brush for MsaaStrokeBrush {
    fn name(&self) -> &'static str { "msaa-stroke" }

    fn prepare(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        self.prepare_impl(ctx, passes);
    }

    fn upload(&mut self, ctx: &mut UploadContext) -> UploadStats {
        self.upload(ctx)
    }

    fn end_frame(&mut self) {
        let allocator = FrameAllocator::fallback();
        self.draws = FrameVec::new_in(allocator);
    }

    fn render<'pass, 'resources: 'pass, 'tmp>(
        &self,
        commands: &[RenderCommandId],
        _surface_info: &RenderPassConfig,
        ctx: core::RenderContext<'resources, 'tmp>,
        render_pass: &mut wgpu::RenderPass<'pass>,
    ) {
        let store = ctx.batch_store.expect("msaa-stroke: missing batch store");
        let Some(instance_stream) = self
            .batches
            .pass_data(store)
            .and_then(|data| data.instances) else {
            return;
        };
        render_pass.set_bind_group(
            1,
            self.geom_bind_group.as_ref().unwrap(),
            &[],
        );

        let (instance_buf, instance_range) = ctx.resources.common.instances.resolve(instance_stream).unwrap();
        let instance_buf = instance_buf.slice(instance_range.start as u64 .. instance_range.end as u64);
        render_pass.set_vertex_buffer(0, instance_buf);

        let mut helper = DrawHelper::new();
        for batch_id in commands {
            let (_, _, batch_info) = self.batches.get(store, batch_id.index);
            for draw in &self.draws[usize_range(batch_info.draws.clone())] {
                let pipeline = ctx.render_pipelines.get(draw.pipeline_idx).unwrap();

                helper.resolve_and_bind(2, draw.pattern_inputs, ctx.bindings, render_pass);

                render_pass.set_pipeline(pipeline);
                let vertex_count = draw.segment_count * 2 + 2;
                render_pass.draw(0..vertex_count, draw.instances.clone());
                ctx.stats.draw_calls += 1;
            }
        }
    }
}

fn write_curves(path: PathSlice, path_index: u32, tolerance: f32, instances: &mut GpuStreamWriter, max_segments_per_instance: &mut u32) {
    // TODO: cull curves that are outside of the view.

    let mut builder = InstanceBuilder::new(instances, path_index, tolerance);
    for evt in path {
        match evt {
            PathEvent::Begin { at } => {
                builder.begin(at);
            }
            PathEvent::End { last, first, close } => {
                builder.end(last, first, close);
            }
            PathEvent::Line { from, to } => {
                builder.line(&LineSegment { from, to });
            }
            PathEvent::Quadratic { from, ctrl, to } => {
                builder.quadratic_bezier(&QuadraticBezierSegment { from, ctrl, to });
            }
            PathEvent::Cubic { from, ctrl1, ctrl2, to } => {
                builder.cubic_bezier(&CubicBezierSegment { from, ctrl1, ctrl2, to });
            }
        }
    }

    *max_segments_per_instance = u32::max(*max_segments_per_instance, builder.max_segments);
}

const MAX_SEGMENTS_PER_INSTANCE: u32 = 32;
pub struct InstanceBuilder<'a, 'b> {
    prev_ctrl: Point,
    path_index: u32,
    output: &'a mut GpuStreamWriter<'b>,
    max_segments: u32,
    tolerance: f32,
    is_first: bool,
}

impl<'a, 'b> InstanceBuilder<'a, 'b> {
    fn new(output: &'a mut GpuStreamWriter<'b>, path_index: u32, tolerance: f32) -> Self {
        InstanceBuilder {
            prev_ctrl: Point::new(0.0, 0.0),
            path_index,
            output,
            max_segments: 0,
            tolerance,
            is_first: true,
        }
    }

    fn begin(&mut self, at: Point) {
        self.is_first = true;
        self.prev_ctrl = at;
    }

    fn end(&mut self, last: Point, first: Point, close: bool) {
        if close {
            self.line(&LineSegment { from: last, to: first });
            // TODO last to first join
            return;
        }

        // TODO: caps
    }

    fn line(&mut self, line: &LineSegment<f32>) {
        let join_segments = self.compute_segments_per_join(line.from, line.to);
        self.output.push(CurveInstance {
            from: line.from,
            ctrl1: line.from,
            ctrl2: line.to,
            to: line.to,
            prev_ctrl: self.prev_ctrl,
            path_index: self.path_index,
            segment_counts: join_segments | (1 << 16),
        });
        self.prev_ctrl = line.from;
    }

    fn cubic_bezier(&mut self, curve: &CubicBezierSegment<f32>) {
        let join_segments = self.compute_segments_per_join(curve.from, curve.ctrl1);
        // TODO: cusps
        self.push_curve_no_cusp(curve, join_segments);
    }

    fn quadratic_bezier(&mut self, curve: &QuadraticBezierSegment<f32>) {
        let join_segments = self.compute_segments_per_join(curve.from, curve.ctrl);
        // TODO: cusps
        let curve = &curve.to_cubic();
        self.push_curve_no_cusp(curve, join_segments);
    }

    fn compute_segments_per_join(&self, _join: Point, _next: Point) -> u32 {
        if self.is_first {
            return 0;
        }

        // TODO
        2
    }

    fn push_curve_no_cusp(&mut self, curve: &CubicBezierSegment<f32>, mut join_segments: u32) {
        let mut remainging_curve_segments = num_segments_wang(curve, self.tolerance); // TODO
        debug_assert!(join_segments < MAX_SEGMENTS_PER_INSTANCE);
        let mut t0 = 0.0;
        while remainging_curve_segments > 0 {
            let current_curve_segments = (MAX_SEGMENTS_PER_INSTANCE - join_segments).min(remainging_curve_segments);

            let t1 = current_curve_segments as f32 / remainging_curve_segments as f32;

            let subcurve = curve.split_range(t0..t1);

            self.output.push(CurveInstance {
                from: subcurve.from,
                ctrl1: subcurve.ctrl1,
                ctrl2: subcurve.ctrl2,
                to: subcurve.to,
                prev_ctrl: self.prev_ctrl,
                path_index: self.path_index,
                segment_counts: join_segments | (current_curve_segments << 16),
            });

            self.prev_ctrl = subcurve.ctrl2;

            self.max_segments = u32::max(self.max_segments, current_curve_segments + join_segments + 1);
            remainging_curve_segments -= current_curve_segments;
            join_segments = 0;
            t0 = t1;
        }
    }
}

/// Computes the number of line segments required to build a flattened approximation
/// of the curve with segments placed at regular `t` intervals.
pub fn num_segments_wang(curve: &CubicBezierSegment<f32>, tolerance: f32) -> u32 {
    let from = curve.from.to_vector();
    let ctrl1 = curve.ctrl1.to_vector();
    let ctrl2 = curve.ctrl2.to_vector();
    let to = curve.to.to_vector();
    let l = (from - ctrl1 * 2.0 + to).max(ctrl1 - ctrl2 * 2.0 + to) * 6.0;
    let num_steps = f32::sqrt(l.length() / (8.0 * tolerance)).ceil() as u32;

    u32::max(num_steps, 1)
}
