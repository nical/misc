//! A minimal compute renderer that fills rectangles of a storage texture
//! with a solid color.
//!
//! It exists to exercise compute passes: commands are recorded with a
//! `ComputePassContext` and the target is a `BindingsId` resolved at
//! encoding time.

use core::allocator::frame::{FrameAllocator, FrameVec};
use core::batching::BatchHandle;
use core::bytemuck;
use core::compute_pass::ComputePassContext;
use core::render_pass::{BuiltRenderPass, RenderCommandId, RendererId};
use core::units::SurfaceIntRect;
use core::wgpu;
use core::{BindingsId, Color, PrepareContext, RenderContext, Renderer, UploadContext};
use core::gpu::UploadStats;

const WORKGROUP_SIZE: u32 = 8;

/// Size of the GPU representation of a fill: a `vec4<u32>` rectangle
/// followed by a `vec4<f32>` color. Each fill is stored in a uniform buffer
/// and selected with a dynamic offset.
const GPU_FILL_SIZE: usize = 32;

struct Fill {
    rect: SurfaceIntRect,
    color: Color,
}

struct Batch {
    target: BindingsId,
    /// Index of the first fill of the batch in the uniform buffer.
    first_fill: u32,
}

/// Shared resources for `ComputeFillRenderer`.
pub struct ComputeFill {
    pipeline: wgpu::ComputePipeline,
    target_layout: wgpu::BindGroupLayout,
    fill_layout: wgpu::BindGroupLayout,
    target_format: wgpu::TextureFormat,
    uniform_stride: u32,
}

impl ComputeFill {
    /// `target_format` is the format of the textures this renderer writes to.
    /// They must be created with storage usage (see `TextureKind::with_storage`).
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let target_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_fill::target"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: target_format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });

        let fill_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_fill::fill"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(GPU_FILL_SIZE as u64),
                },
                count: None,
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute_fill"),
            bind_group_layouts: &[&target_layout, &fill_layout],
            immediate_size: 0,
        });

        let src = SHADER_SRC.replace("$FORMAT", wgsl_storage_format(target_format));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("compute_fill"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compute_fill"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let align = device.limits().min_uniform_buffer_offset_alignment;
        let size = GPU_FILL_SIZE as u32;
        let uniform_stride = (size + align - 1) / align * align;

        ComputeFill {
            pipeline,
            target_layout,
            fill_layout,
            target_format,
            uniform_stride,
        }
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    pub fn new_renderer(&self, id: RendererId) -> ComputeFillRenderer {
        ComputeFillRenderer {
            batches: BatchHandle::new(id),
            targets: FrameVec::new_in(FrameAllocator::fallback()),
            fill_data: FrameVec::new_in(FrameAllocator::fallback()),
            uniforms: None,
            fill_bind_group: None,
            pipeline: self.pipeline.clone(),
            target_layout: self.target_layout.clone(),
            fill_layout: self.fill_layout.clone(),
            uniform_stride: self.uniform_stride,
        }
    }
}

pub struct ComputeFillRenderer {
    batches: BatchHandle<Fill, Batch>,
    /// Targets used this frame. The batch key is the index in this list.
    targets: FrameVec<BindingsId>,
    /// Uniform data for all fills, with `uniform_stride` bytes per fill.
    fill_data: FrameVec<u8>,
    uniforms: Option<wgpu::Buffer>,
    fill_bind_group: Option<wgpu::BindGroup>,
    pipeline: wgpu::ComputePipeline,
    target_layout: wgpu::BindGroupLayout,
    fill_layout: wgpu::BindGroupLayout,
    uniform_stride: u32,
}

impl ComputeFillRenderer {
    pub fn begin_frame(&mut self, allocator: FrameAllocator) {
        self.targets = FrameVec::new_in(allocator);
    }

    /// Fill `rect` (in pixels of the target texture) with a solid color.
    pub fn fill_rect(
        &mut self,
        ctx: &mut ComputePassContext,
        target: BindingsId,
        rect: SurfaceIntRect,
        color: Color,
    ) {
        if rect.is_empty() {
            return;
        }

        let key = match self.targets.iter().position(|t| *t == target) {
            Some(idx) => idx,
            None => {
                self.targets.push(target);
                self.targets.len() - 1
            }
        } as u64;

        self.batches.add_compute(
            ctx,
            &key,
            &mut || Batch { target, first_fill: 0 },
            &mut |mut batch| batch.push(Fill { rect, color }),
        );
    }
}

impl Renderer for ComputeFillRenderer {
    fn name(&self) -> &'static str {
        "compute_fill"
    }

    fn prepare(&mut self, ctx: &mut PrepareContext, passes: &mut [BuiltRenderPass]) {
        self.fill_data = FrameVec::new_in(ctx.allocator.clone());
        let stride = self.uniform_stride as usize;
        let mut fill_idx = 0;
        for pass in passes {
            for (fills, _, batch) in self.batches.iter_mut(pass.batch_store_mut()) {
            batch.first_fill = fill_idx;
            for fill in fills.iter() {
                let c = fill.color.to_f32();
                let gpu_fill: [u32; 8] = [
                    fill.rect.min.x.max(0) as u32,
                    fill.rect.min.y.max(0) as u32,
                    fill.rect.max.x.max(0) as u32,
                    fill.rect.max.y.max(0) as u32,
                    c[0].to_bits(),
                    c[1].to_bits(),
                    c[2].to_bits(),
                    c[3].to_bits(),
                ];
                let start = self.fill_data.len();
                self.fill_data.resize(start + stride, 0);
                self.fill_data[start..start + GPU_FILL_SIZE]
                    .copy_from_slice(bytemuck::cast_slice(&gpu_fill));
                fill_idx += 1;
            }
            }
        }
    }

    fn end_frame(&mut self) {
        let allocator = FrameAllocator::fallback();
        self.targets = FrameVec::new_in(allocator.clone());
        self.fill_data = FrameVec::new_in(allocator);
    }

    fn upload(&mut self, ctx: &mut UploadContext) -> UploadStats {
        if self.fill_data.is_empty() {
            return UploadStats::default();
        }

        let device = ctx.wgpu.device;
        let required = self.fill_data.len() as u64;
        let realloc = self.uniforms.as_ref().map_or(true, |buf| buf.size() < required);
        if realloc {
            let size = required.next_power_of_two().max(4096);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("compute_fill::uniforms"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.fill_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compute_fill::fill"),
                layout: &self.fill_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(GPU_FILL_SIZE as u64),
                    }),
                }],
            }));
            self.uniforms = Some(buffer);
        }

        ctx.wgpu.queue.write_buffer(self.uniforms.as_ref().unwrap(), 0, &self.fill_data);

        UploadStats { bytes: required, copy_ops: 1 }
    }

    fn compute<'pass, 'resources: 'pass, 'tmp>(
        &self,
        commands: &[RenderCommandId],
        ctx: RenderContext<'resources, 'tmp>,
        pass: &mut wgpu::ComputePass<'pass>,
    ) {
        let fill_bind_group = self.fill_bind_group.as_ref().unwrap();
        pass.set_pipeline(&self.pipeline);

        let store = ctx.batch_store.expect("compute_fill: missing batch store");
        for cmd in commands {
            let (fills, _, batch) = self.batches.get(store, cmd.index);

            // The target is only known as a BindingsId until encoding time, so
            // the storage view and its bind group are created here.
            let texture = ctx.bindings.resolve_texture(batch.target).unwrap_or_else(|| {
                panic!("compute_fill: failed to resolve target {:?}", batch.target)
            });
            let view = texture.create_view(&Default::default());
            let target_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compute_fill::target"),
                layout: &self.target_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            pass.set_bind_group(0, &target_bind_group, &[]);

            for (i, fill) in fills.iter().enumerate() {
                let offset = (batch.first_fill + i as u32) * self.uniform_stride;
                pass.set_bind_group(1, fill_bind_group, &[offset]);
                let size = fill.rect.size();
                pass.dispatch_workgroups(
                    (size.width as u32).div_ceil(WORKGROUP_SIZE),
                    (size.height as u32).div_ceil(WORKGROUP_SIZE),
                    1,
                );
                ctx.stats.draw_calls += 1;
            }
        }
    }
}

fn wgsl_storage_format(format: wgpu::TextureFormat) -> &'static str {
    match format {
        wgpu::TextureFormat::Rgba8Unorm => "rgba8unorm",
        wgpu::TextureFormat::Bgra8Unorm => "bgra8unorm",
        wgpu::TextureFormat::Rgba16Float => "rgba16float",
        wgpu::TextureFormat::R8Unorm => "r8unorm",
        other => panic!("compute_fill: unsupported storage format {other:?}"),
    }
}

const SHADER_SRC: &str = "
struct Fill {
    rect: vec4<u32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var target_texture: texture_storage_2d<$FORMAT, write>;
@group(1) @binding(0) var<uniform> fill: Fill;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pos = fill.rect.xy + id.xy;
    if (pos.x >= fill.rect.z || pos.y >= fill.rect.w) {
        return;
    }
    textureStore(target_texture, pos, fill.color);
}
";
