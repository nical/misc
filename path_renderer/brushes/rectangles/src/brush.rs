use crate::{resources::Instance, InstanceFlags};
use core::transform::{GpuTransformAddress, Transform};
use core::units::SurfaceRect;
use core::{Sides, wgpu};
use core::{
    pattern::BuiltPattern,
    units::LocalRect,
    PrepareContext
};
use core::shading::{RenderPipelineIndex, RenderPipelineKey};
use core::batching::{BatchFlags, BatchHandle};
use core::render_pass::{BuiltRenderPass, RenderCommandId, RenderPassConfig, RenderPassContext, BrushId};
use core::gpu::{GpuBufferWriter, StreamId};
use core::utils::DrawHelper;

use std::ops::Range;

use super::resources::Geometries;

pub const PATTERN_KIND_COLOR: u32 = 0;
pub const PATTERN_KIND_SIMPLE_LINEAR_GRADIENT: u32 = 1;

pub struct Batch {
    instances: Range<u32>,
    edge_aa: bool,
    // TODO: pattern, surface and opaque are only kept so that we can
    // create the pipeline index later in the prepare pass.
    pattern: BuiltPattern,
    opaque: bool,
    pipeline_idx: Option<RenderPipelineIndex>,
}

#[derive(Default)]
struct PassData {
    instances: Option<StreamId>,
}

pub struct RectangleBrush {
    batches: BatchHandle<Instance, Batch, PassData>,
    pipelines: crate::resources::Geometries,
}

impl RectangleBrush {
    pub(crate) fn new(
        brush_id: BrushId,
        pipelines: Geometries,
    ) -> Self {
        RectangleBrush {
            batches: BatchHandle::new(brush_id),
            pipelines,
        }
    }

    pub fn begin_frame(&mut self) {}

    pub fn supports_surface(&self, _surface: RenderPassConfig) -> bool {
        true
    }

    pub fn geometries(&self) -> &Geometries {
        &self.pipelines
    }

    pub fn fill_transformed_rect(
        &self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        local_rect: &LocalRect,
        aa: Sides,
        pattern: BuiltPattern,
        f32_buffer: &mut GpuBufferWriter,
    ) {
        let aabb = transform
            .matrix()
            .outer_transformed_box(&local_rect.cast_unit());

        let transform_handle = transform.request_gpu_handle(f32_buffer);

        self.fill_rect_impl(
            ctx,
            &local_rect,
            &aabb,
            transform_handle,
            aa,
            pattern,
        );
    }

    pub fn fill_rect(
        &self,
        ctx: &mut RenderPassContext,
        local_rect: &SurfaceRect,
        aa: Sides,
        pattern: BuiltPattern,
    ) {
        self.fill_rect_impl(
            ctx,
            &local_rect.cast_unit(),
            &local_rect,
            GpuTransformAddress::NONE,
            aa,
            pattern,
        );
    }

    fn fill_rect_impl(
        &self,
        ctx: &mut RenderPassContext,
        local_rect: &LocalRect,
        aabb: &SurfaceRect,
        transform_handle: GpuTransformAddress,
        mut aa: Sides,
        pattern: BuiltPattern,
    ) {
        let z_index = ctx.z_indices.push();
        let instance_flags = InstanceFlags::aa_from_sides(aa);
        let pass_cfg = ctx.config;

        if pass_cfg.msaa {
            aa = Sides::NONE;
        }

        // Inner rect.
        // This one is pushed as an optimization to avoid rendering large opaque patterns
        // with blending enabled when we only require blending near the edges for anti-aliasing.
        // We push a rect to render in the opaque pass with AaCenter bit set so that the shader
        // deflate the rect to only the opaque portion. The depth test will prevent the subsequent
        // blended rect from evaluating and blending fragments in that area.
        if pattern.is_opaque
            && aa != Sides::NONE
            && pass_cfg.depth
            && aabb.width() > 50.0
            && aabb.height() > 50.0
        {
            self.batches.add(
                ctx,
                &pattern.batch_key(),
                &aabb,
                BatchFlags::ORDER_INDEPENDENT,
                || Batch {
                    instances: 0..0,
                    pattern,
                    opaque: true,
                    edge_aa: true,
                    pipeline_idx: None,
                },
                |mut batch, task| {
                    batch.push(Instance {
                        local_rect: local_rect.cast_unit(),
                        z_index,
                        pattern: pattern.data,
                        flags_transform: transform_handle.to_u32()
                            | (instance_flags | InstanceFlags::AaCenter).bits(),
                        render_task: task.gpu_address.to_u32(),
                    });
                }
            );
        }

        // Main rect
        let use_opaque_pass =
            pattern.is_opaque && (aa == Sides::NONE || pass_cfg.msaa) && pass_cfg.depth;

        let batch_flags = if use_opaque_pass {
            BatchFlags::ORDER_INDEPENDENT
        } else {
            BatchFlags::empty()
        };

        self.batches.add(
            ctx,
            &pattern.batch_key(),
            &aabb,
            batch_flags,
            || Batch {
                instances: 0..0,
                pattern,
                opaque: use_opaque_pass,
                edge_aa: false,
                pipeline_idx: None,
            },
            |mut batch, task| {
                batch.batch_data().edge_aa |= aa != Sides::NONE;
                batch.push(Instance {
                    local_rect: local_rect.cast_unit(),
                    z_index,
                    pattern: pattern.data,
                    flags_transform: transform_handle.to_u32() | instance_flags.bits(),
                    render_task: task.gpu_address.to_u32(),
                });
            }
        );
    }
}

impl core::Brush for RectangleBrush {
    fn name(&self) -> &'static str { "rectangles" }

    fn prepare(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        let worker_data = &mut ctx.workers.data();
        let shaders = &mut worker_data.pipelines;
        let instance_streams = &mut worker_data.instances;

        for pass in passes {
            let store = pass.batch_store_mut();
            if self.batches.is_empty(store) {
                continue;
            }

            let stream = instance_streams.next_stream_id();
            let mut instances = instance_streams.write(stream, 0);
            self.batches
                .pass_data_mut(store)
                .expect("rectangles: batch list is missing from the pass")
                .instances = Some(stream);

            for (items, surface, batch) in self.batches.iter_mut(store) {
                if batch.opaque && surface.depth {
                    items.reverse();
                }
                const SIZE: u32 = std::mem::size_of::<Instance>() as u32;
                let start = instances.pushed_bytes() / SIZE;
                instances.push_slice(items);
                let end = instances.pushed_bytes() / SIZE;
                batch.instances = start..end;

                let pipeline = self.pipelines.get(batch.opaque, batch.edge_aa);
                let idx = shaders.prepare(RenderPipelineKey::new(
                    pipeline,
                    batch.pattern.shader,
                    batch.pattern.blend_mode.with_alpha(!batch.opaque),
                    surface.draw_config(true, None),
                ));
                batch.pipeline_idx = Some(idx);
            }
        }
    }

    fn render<'pass, 'resources: 'pass, 'stats>(
        &self,
        commands: &[RenderCommandId],
        _surface_info: &RenderPassConfig,
        ctx: core::RenderContext<'resources, 'stats>,
        render_pass: &mut wgpu::RenderPass<'pass>,
    ) {
        let common_resources = &ctx.resources.common;
        let store = ctx.batch_store.expect("rectangles: missing batch store");
        let instances = self
            .batches
            .pass_data(store)
            .and_then(|data| data.instances);
        let Some(instance_buffer) = common_resources.instances.resolve_buffer_slice(instances)
            else { return; };

        let mut helper = DrawHelper::new();
        render_pass.set_index_buffer(
            common_resources.quad_ibo.slice(..),
            wgpu::IndexFormat::Uint16,
        );

        render_pass.set_vertex_buffer(0, instance_buffer);

        for batch_id in commands {
            let (_, _, batch) = self.batches.get(store, batch_id.index);
            let pipeline = ctx
                .render_pipelines
                .get(batch.pipeline_idx.unwrap())
                .unwrap();

            helper.resolve_and_bind(1, batch.pattern.bindings, ctx.bindings, render_pass);

            render_pass.set_pipeline(pipeline);
            render_pass.draw_indexed(0..6, 0, batch.instances.clone());
            ctx.stats.draw_calls += 1;
        }
    }
}
