#![allow(unused)]
//! An empty render that serves as a template for quickly adding new renderers

use core::allocator::frame::{FrameAllocator, FrameVec};
use core::pattern::BuiltPattern;
use core::resources::{CommonGpuResources, GpuResources};
use core::transform::{Transform, TransformId, Transforms};
use core::shape::FilledPath;
use core::units::LocalRect;
use core::render_pass::{
    BuiltRenderPass, RenderCommandId, RenderPassConfig, RenderPassContext, RendererId, ZIndex
};
use core::batching::{BatchFlags, BatchHandle, BatchId};
use core::shading::{PrepareRenderPipelines, RenderPipelineIndex};
use core::{wgpu, BindingsId, PrepareContext, UploadContext};
use core::utils::{DrawHelper, usize_range};
use std::ops::Range;

struct BatchInfo {
    draws: Range<u32>,
}

#[derive(Clone)]
enum Shape {
    Path(FilledPath),
}

impl Shape {
    pub fn aabb(&self) -> LocalRect {
        match self {
            // TODO: return the correct aabb for inverted shapes.
            Shape::Path(shape) => *shape.path.aabb(),
        }
    }
}

struct Fill {
    shape: Shape,
    pattern: BuiltPattern,
    transform: TransformId,
    z_index: ZIndex,
}

struct Draw {
    indices: Range<u32>,
    pattern_inputs: BindingsId,
    pipeline_idx: RenderPipelineIndex,
}

pub struct TemplateRenderer {
    renderer_id: RendererId,

    batches: BatchHandle<Fill, BatchInfo>,
    draws: FrameVec<Draw>,
}

impl TemplateRenderer {
    pub(crate) fn new(
        renderer_id: RendererId,
    ) -> Self {
        TemplateRenderer {
            renderer_id,

            draws: FrameVec::new_in(FrameAllocator::fallback()),
            batches: BatchHandle::new(renderer_id),
        }
    }

    pub fn supports_surface(&self, _surface: RenderPassConfig) -> bool {
        true
    }

    pub fn begin_frame(&mut self) {
        self.draws.clear();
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

    fn fill_shape(&self, ctx: &mut RenderPassContext, transform: &Transform, shape: Shape, pattern: BuiltPattern) {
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
            &mut || BatchInfo {
                draws: 0..0,
            },
            &mut |mut batch, _clip| {
                batch.push(Fill {
                    shape: shape.clone(),
                    pattern,
                    transform: transform_id,
                    z_index,
                });
            }
        );
    }

    fn prepare_fill(&mut self, fill: &Fill, transforms: &Transforms) {
        let transform = transforms.get(fill.transform).matrix();
        let z_index = fill.z_index;
        let pattern = fill.pattern.data;

        // ...
    }
}

impl core::Renderer for TemplateRenderer {
    fn name(&self) -> &'static str { "TODO" }

    fn prepare(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        if passes.iter().all(|pass| self.batches.is_empty(pass.batch_store())) {
            return;
        }

        self.draws = FrameVec::new_in(ctx.allocator.clone());
        let id = self.renderer_id;
        for pass in passes {
            let (batch_ids, batch_store) = pass.batches_and_store_mut();
            for batch_id in batch_ids.iter().filter(|batch| batch.renderer == id) {
                let (commands, surface, info) = self.batches.get_mut(batch_store, batch_id.index);

                let draw_start = self.draws.len() as u32;
                let key = commands
                    .first()
                    .as_ref()
                    .unwrap()
                    .pattern
                    .shader_and_bindings();

                for fill in commands.iter() {
                    if key != fill.pattern.shader_and_bindings() {
                        // self.draws.push(...)
                    }

                    self.prepare_fill(fill, &ctx.transforms);
                }

                // if commands to flush...

                let draws = draw_start..self.draws.len() as u32;
                info.draws = draws;
            }
        }

    }

    fn end_frame(&mut self) {
        self.draws = FrameVec::new_in(FrameAllocator::fallback());
    }

    fn render<'pass, 'resources: 'pass, 'tmp>(
        &self,
        commands: &[RenderCommandId],
        _surface_info: &RenderPassConfig,
        ctx: core::RenderContext<'resources, 'tmp>,
        render_pass: &mut wgpu::RenderPass<'pass>,
    ) {
        let mut helper = DrawHelper::new();

        let store = ctx.batch_store.expect("template: missing batch store");
        for batch_id in commands {
            let (_, _, batch_info) = self.batches.get(store, batch_id.index);

            for draw in &self.draws[usize_range(batch_info.draws.clone())] {
                let pipeline = ctx.render_pipelines.get(draw.pipeline_idx).unwrap();

                helper.resolve_and_bind(1, draw.pattern_inputs, ctx.bindings, render_pass);

                render_pass.set_pipeline(pipeline);
                render_pass.draw_indexed(draw.indices.clone(), 0, 0..1);
            }
        }
    }
}
