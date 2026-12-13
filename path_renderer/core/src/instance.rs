use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::allocator::ChunkPool;
use crate::allocator::frame::{FrameAllocator, FrameAllocatorStorage, FrameVec, WorkerAllocators};
use crate::gpu::{GpuBuffer, GpuStreams, StagingBufferPool, UploadStats};
use crate::compute_request::ComputeRequests;
use crate::render_pass::{encode_compute_commands, BuiltRenderPass, PassEncoderContext};
use crate::resources::{Allocation, GpuResource, GpuResources, ResourceIndex, ResourceKey};
use crate::shading::{RenderPipelineBuilder, RenderPipelines, Shaders};
use crate::transfer::{Transfer, Transfers};
use crate::transform::Transforms;
use crate::worker::Workers;
use crate::{
    BindingResolver, BindingsId, BindingsNamespace, PrepareContext, PrepareWorkerData, Renderer,
    RendererStats, UploadContext, WgpuContext,
};

pub fn ms(duration: Duration) -> f32 {
    (duration.as_micros() as f64 / 1000.0) as f32
}

pub struct Instance {
    pub shaders: Shaders,
    render_pipelines: RenderPipelines,
    pub resources: GpuResources,
    pub workers: Workers,
    pub staging_buffers: Arc<Mutex<StagingBufferPool>>,
    pub transfers: Transfers,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub gpu_profiler: wgpu_profiler::GpuProfiler,
    pub gpu_profiling_enabled: bool,
    pub previous_gpu_time: f32,
    chunks: ChunkPool,
    next_frame_index: u32,
    next_bindings_namespace: BindingsNamespace,
}

impl Instance {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        num_workers: usize,
        gpu_profiling_enabled: bool,
    ) -> Self {
        let staging_buffers = unsafe {
            Arc::new(Mutex::new(StagingBufferPool::new(
                1024 * 64,
                device.clone(),
            )))
        };

        let shaders = Shaders::new(&device);
        let render_pipelines = RenderPipelines::new();
        let resources = GpuResources::new(&device, staging_buffers.clone());

        let workers = Workers::new(num_workers);

        let gpu_profiler = wgpu_profiler::GpuProfiler::new(
            device,
            wgpu_profiler::GpuProfilerSettings {
                enable_timer_queries: gpu_profiling_enabled,
                enable_debug_groups: gpu_profiling_enabled,
                max_num_pending_frames: 4,
            },
        )
        .unwrap();

        let chunks = ChunkPool::new();

        Instance {
            shaders,
            render_pipelines,
            resources,
            workers,
            staging_buffers,
            transfers: Transfers::new(),
            device: device.clone(),
            queue: queue.clone(),
            next_frame_index: 0,
            next_bindings_namespace: BindingsNamespace(0),
            gpu_profiler,
            gpu_profiling_enabled,
            previous_gpu_time: 0.0,
            chunks,
        }
    }

    pub fn begin_frame(&mut self) -> Frame {
        let num_namespaces = self.next_bindings_namespace.0 as usize;

        let index = self.next_frame_index;
        self.next_frame_index += 1;

        let num_workers = self.workers.num_workers();
        let mut allocators = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            allocators.push(WorkerAllocators::new(self.chunks.clone()));
        }

        let bump_allocator = FrameAllocatorStorage::new(self.chunks.clone());
        let allocator = bump_allocator.allocator();

        Frame {
            f32_buffer: self
                .resources
                .common
                .f32_buffer
                .begin_frame(self.staging_buffers.clone()),
            u32_buffer: self
                .resources
                .common
                .u32_buffer
                .begin_frame(self.staging_buffers.clone()),
            vertices: self
                .resources
                .common
                .vertices
                .begin_frame(self.staging_buffers.clone()),
            indices: self
                .resources
                .common
                .indices
                .begin_frame(self.staging_buffers.clone()),
            instances: self
                .resources
                .common
                .instances
                .begin_frame(self.staging_buffers.clone()),
            transforms: Transforms::new_in(allocator.clone()),
            passes: Passes::new_in(allocator.clone()),
            resources: FrameResources::new_in(num_namespaces, allocator),
            bump_allocator,
            allocators,
            index,
        }
    }

    pub fn render_frame(
        &mut self,
        mut frame: Frame,
        external_inputs: &[Option<&wgpu::BindGroup>],
        external_attachments: &[Option<&wgpu::TextureView>],
        encoder: &mut wgpu::CommandEncoder,
        renderers: &mut [&mut dyn Renderer],
    ) -> RenderStats {
        let mut stats = RenderStats::new(renderers.len());
        let bump_allocator = frame.bump_allocator();

        let prepare_start_time = Instant::now();

        let num_workers = self.workers.num_workers();
        let mut worker_data = Vec::with_capacity(num_workers);
        for i in 0..(num_workers - 1) {
            worker_data.push(PrepareWorkerData {
                pipelines: self.render_pipelines.prepare(),
                f32_buffer: frame.f32_buffer.clone(),
                u32_buffer: frame.u32_buffer.clone(),
                vertices: frame.vertices.clone(),
                indices: frame.indices.clone(),
                instances: frame.instances.clone(),
                allocators: &frame.allocators[i],
            });
        }
        worker_data.push(PrepareWorkerData {
            pipelines: self.render_pipelines.prepare(),
            f32_buffer: frame.f32_buffer,
            u32_buffer: frame.u32_buffer,
            vertices: frame.vertices,
            indices: frame.indices,
            instances: frame.instances,
            allocators: &frame.allocators[num_workers - 1],
        });

        let mut compute_requests = ComputeRequests::new_in(bump_allocator.clone());
        let mut ctx = PrepareContext {
            transforms: &frame.transforms,
            allocator: bump_allocator.clone(),
            compute: &mut compute_requests,
            workers: self.workers.ctx_with(&mut worker_data[..]),
            staging_buffers: self.staging_buffers.clone(),
        };

        let mut start = Instant::now();
        let passes = &mut frame.passes.render_passes;
        for (idx, renderer) in renderers.iter_mut().enumerate() {
            renderer.prepare(&mut ctx, passes);
            let end = Instant::now();
            stats.renderers[idx].prepare_time += ms(end - start);
            start = end;
        }

        let mut compute_schedule = compute_requests.schedule(frame.passes.render_passes.len());

        let mut f32_buffer_ops = Vec::with_capacity(worker_data.len());
        let mut u32_buffer_ops = Vec::with_capacity(worker_data.len());
        let mut vtx_ops = Vec::with_capacity(worker_data.len());
        let mut idx_ops = Vec::with_capacity(worker_data.len());
        let mut inst_ops = Vec::with_capacity(worker_data.len());
        let mut pipeline_changes = Vec::with_capacity(worker_data.len());
        for mut wd in worker_data {
            f32_buffer_ops.push(wd.f32_buffer.finish());
            u32_buffer_ops.push(wd.u32_buffer.finish());
            vtx_ops.push(wd.vertices.finish());
            idx_ops.push(wd.indices.finish());
            inst_ops.push(wd.instances.finish());
            pipeline_changes.push(wd.pipelines.finish());
        }

        let device = &self.device;
        let queue = &self.queue;

        self.render_pipelines.build(
            &pipeline_changes[..],
            &mut RenderPipelineBuilder(device, &mut self.shaders),
        );

        let upload_start = Instant::now();
        stats.prepare_time_ms = ms(upload_start - prepare_start_time);

        unsafe {
            let mut staging_buffers = self.staging_buffers.lock().unwrap();
            staging_buffers.unmap_active_buffers();
        }

        self.resources
            .upload(device, queue, &self.shaders, frame.resources.descriptors());

        let mut upload_stats = UploadStats::default();
        {
            let staging_buffers = self.staging_buffers.lock().unwrap();
            upload_stats += self.resources.common.f32_buffer.upload(
                &f32_buffer_ops,
                &staging_buffers,
                &self.device,
                encoder,
            );
            upload_stats += self.resources.common.u32_buffer.upload(
                &u32_buffer_ops,
                &staging_buffers,
                &self.device,
                encoder,
            );
            upload_stats += self.resources.common.vertices.upload(
                &vtx_ops,
                &staging_buffers,
                &self.device,
                encoder,
            );
            upload_stats += self.resources.common.indices.upload(
                &idx_ops,
                &staging_buffers,
                &self.device,
                encoder,
            );
            upload_stats += self.resources.common.instances.upload(
                &inst_ops,
                &staging_buffers,
                &self.device,
                encoder,
            );
            stats.staging_buffers = staging_buffers.active_staging_buffer_count();
        }

        let mut ctx = UploadContext {
            resources: &mut self.resources,
            shaders: &self.shaders,
            wgpu: WgpuContext {
                device: &self.device,
                queue: &self.queue,
                encoder,
            },
        };

        for (idx, renderer) in renderers.iter_mut().enumerate() {
            let renderer_upload_start = Instant::now();
            stats.uploads += renderer.upload(&mut ctx);
            let stats = &mut stats.renderers[idx];
            stats.upload_time = ms(Instant::now() - renderer_upload_start);
        }

        let render_start_time = Instant::now();
        stats.upload_time_ms = ms(render_start_time - upload_start);

        self.resources.begin_rendering(encoder);

        let bindings = Bindings {
            external_inputs,
            external_attachments,
            resource_maps: &frame.resources.bindings,
            resources: self.resources.temp.resources(),
        };

        //let profiler_query = self.gpu_profiler.begin_query("gpu time", encoder);

        let mut ctx = PassEncoderContext {
            device: &self.device,
            encoder,
            resources: &self.resources,
            bindings: &bindings,
            render_pipelines: &self.render_pipelines,
            gpu_profiler: &mut self.gpu_profiler,
            stats: &mut stats.renderers,
        };

        let render_passes = &frame.passes.render_passes;
        for pass_id in &frame.passes.ordered_passes {
            match *pass_id {
                PassId::Render(index) => {
                    let index = index as usize;
                    let compute = compute_schedule.take_group(index);
                    if !compute.is_empty() {
                        encode_compute_commands(&mut ctx, renderers, compute_schedule.commands(compute));
                    }
                    render_passes[index].render(&mut ctx, renderers);
                }
                PassId::Transfer(index) => {
                    let pass = &mut frame.passes.transfer_passes[index as usize];
                    pass.run(&mut self.transfers, &mut ctx, &self.device);
                }
            }
        }
        let end = compute_schedule.take_group(render_passes.len());
        if !end.is_empty() {
            encode_compute_commands(&mut ctx, renderers, compute_schedule.commands(end));
        }
        debug_assert_eq!(compute_schedule.next_group_pass(), None);

        //self.gpu_profiler.end_query(encoder, profiler_query);

        stats.render_passes = frame.passes.render_passes.len() as u32;
        stats.draw_calls = stats.renderers.iter().map(|s| s.draw_calls).sum();

        stats.render_time_ms = ms(Instant::now() - render_start_time);

        for renderer in renderers.iter_mut() {
            renderer.end_frame();
        }

        stats
    }

    /// Resolves the frame's GPU profiler queries into `encoder`. Call it once
    /// per frame after `render_frame` and after any other profiled work.
    pub fn resolve_gpu_queries(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.gpu_profiling_enabled {
            self.gpu_profiler.resolve_queries(encoder);
        }
    }

    /// Should be called after submitting the frame.
    pub fn end_frame(&mut self) {
        self.transfers.end_frame();
        self.resources.end_frame();
        {
            let mut staging_buffers = self.staging_buffers.lock().unwrap();
            staging_buffers.triage_available_buffers();
            staging_buffers.recycle_active_buffers();
        }
        if self.gpu_profiling_enabled {
            match self.gpu_profiler.end_frame() {
                Ok(_) => {
                    let timestamp_period = self.queue.get_timestamp_period();
                    let results = self.gpu_profiler.process_finished_frame(timestamp_period);

                    if let Some(queries) = &results {
                        println!("-------- GPU timestamp queries --------");
                        let mut sum = 0.0;
                        for query in queries {
                            if let Some(time) = &query.time {
                                let t = (time.end - time.start) * 1000.0;
                                println!("{}: {:.4}ms", query.label, t);
                                if matches!(query.label.as_str(), "render pass" | "compute pass") {
                                    sum += t;
                                }
                            } else {
                                println!("{}: --", query.label);
                            }
                        }
                        if sum > 0.0 {
                            println!("total: {sum:.4}ms")
                        }
                        self.previous_gpu_time = sum as f32;
                    }
                }
                Err(e) => {
                    println!("Gpu profiler error: {e:?}");
                }
            }
        }
    }

    pub fn create_encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    pub fn create_bindings_namespace(&mut self) -> BindingsNamespace {
        let namespace = self.next_bindings_namespace;
        self.next_bindings_namespace = self.next_bindings_namespace.next();
        namespace
    }
}

pub struct Frame {
    pub f32_buffer: GpuBuffer,
    pub u32_buffer: GpuBuffer,
    pub vertices: GpuBuffer,
    pub indices: GpuStreams,
    pub instances: GpuStreams,
    pub transforms: Transforms,
    pub passes: Passes,
    pub resources: FrameResources,
    /// Must be dropped after all frame-allocated data.
    bump_allocator: FrameAllocatorStorage,
    allocators: Vec<WorkerAllocators>,
    index: u32,
}

impl Frame {
    pub fn index(&self) -> u32 {
        self.index
    }

    pub fn bump_allocator(&self) -> FrameAllocator {
        self.bump_allocator.allocator()
    }
}

#[derive(Clone, Debug)]
pub struct RenderStats {
    pub renderers: Vec<RendererStats>,
    pub render_passes: u32,
    pub draw_calls: u32,
    pub prepare_time_ms: f32,
    pub upload_time_ms: f32,
    pub render_time_ms: f32,
    pub uploads: UploadStats,
    pub staging_buffers: u32,
    pub stagin_buffer_chunks: u32,
}

impl RenderStats {
    pub fn new(num_renderers: usize) -> Self {
        RenderStats {
            renderers: vec![RendererStats::default(); num_renderers],
            render_passes: 0,
            draw_calls: 0,
            prepare_time_ms: 0.0,
            upload_time_ms: 0.0,
            render_time_ms: 0.0,
            uploads: UploadStats {
                bytes: 0,
                copy_ops: 0,
            },
            staging_buffers: 0,
            stagin_buffer_chunks: 0,
        }
    }
}

struct Bindings<'l> {
    external_inputs: &'l [Option<&'l wgpu::BindGroup>],
    external_attachments: &'l [Option<&'l wgpu::TextureView>],
    resource_maps: &'l [FrameVec<ResourceIndex>],
    resources: &'l [GpuResource],
}

impl<'l> BindingResolver for Bindings<'l> {
    // TODO: return a Result with a helpful error message.
    fn resolve_input(&self, binding: BindingsId) -> Option<&wgpu::BindGroup> {
        match binding.namespace() {
            BindingsNamespace::EXTERNAL => self.external_inputs[binding.index()],
            BindingsNamespace::RENDERER => None,
            BindingsNamespace::NONE => None,
            BindingsNamespace::TEMP => self.resources[binding.index()].as_input.as_ref(),
            BindingsNamespace(idx) => {
                let idx = idx as usize;
                if idx > self.resource_maps.len() {
                    return None;
                }
                let table = &self.resource_maps[idx];
                if table.is_empty() {
                    self.resources[binding.index()].as_input.as_ref()
                } else {
                    let id = table[binding.index()];
                    let index = id.index as usize;
                    match id.allocation {
                        Allocation::Temporary => self.resources[index].as_input.as_ref(),
                        Allocation::External => self.external_inputs[index],
                    }
                }
            }
        }
    }

    fn resolve_attachment(&self, binding: BindingsId) -> Option<&wgpu::TextureView> {
        match binding.namespace() {
            BindingsNamespace::EXTERNAL => self.external_attachments[binding.index()],
            BindingsNamespace::RENDERER => None,
            BindingsNamespace::NONE => None,
            BindingsNamespace::TEMP => self.resources[binding.index()].as_attachment.as_ref(),
            BindingsNamespace(idx) => {
                let idx = idx as usize;
                if idx > self.resource_maps.len() {
                    return None;
                }
                let table = &self.resource_maps[idx];
                if table.is_empty() {
                    self.resources[binding.index()].as_attachment.as_ref()
                } else {
                    let id = table[binding.index()];
                    let index = id.index as usize;
                    match id.allocation {
                        Allocation::Temporary => self.resources[index].as_attachment.as_ref(),
                        Allocation::External => self.external_attachments[index],
                    }
                }
            }
        }
    }

    fn resolve_texture(&self, binding: BindingsId) -> Option<&wgpu::Texture> {
        match binding.namespace() {
            BindingsNamespace::EXTERNAL => None,
            BindingsNamespace::RENDERER => None,
            BindingsNamespace::NONE => None,
            BindingsNamespace::TEMP => self.resources[binding.index()].texture.as_ref(),
            BindingsNamespace(idx) => {
                let idx = idx as usize;
                if idx > self.resource_maps.len() {
                    return None;
                }
                let table = &self.resource_maps[idx];
                if table.is_empty() {
                    self.resources[binding.index()].texture.as_ref()
                } else {
                    let id = table[binding.index()];
                    let index = id.index as usize;
                    match id.allocation {
                        Allocation::Temporary => self.resources[index].texture.as_ref(),
                        Allocation::External => None,
                    }
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum PassId {
    Render(u16),
    Transfer(u16),
}

pub struct Passes {
    render_passes: FrameVec<BuiltRenderPass>,
    transfer_passes: FrameVec<Transfer>,
    ordered_passes: FrameVec<PassId>,
}

impl Passes {
    pub fn new() -> Self {
        Self::new_in(FrameAllocator::fallback())
    }

    pub fn new_in(allocator: FrameAllocator) -> Self {
        Passes {
            render_passes: FrameVec::with_capacity_in(32, allocator.clone()),
            transfer_passes: FrameVec::new_in(allocator.clone()),
            ordered_passes: FrameVec::with_capacity_in(32, allocator),
        }
    }

    pub fn push_render_pass(&mut self, pass: BuiltRenderPass) {
        let index = self.render_passes.len() as u16;
        self.render_passes.push(pass);
        self.ordered_passes.push(PassId::Render(index));
    }

    pub fn push_transfer(&mut self, pass: Transfer) {
        let index = self.transfer_passes.len() as u16;
        self.transfer_passes.push(pass);
        self.ordered_passes.push(PassId::Transfer(index));
    }
}

pub struct FrameResources {
    available: FrameVec<(ResourceKey, FrameVec<u16>)>,
    resources: FrameVec<ResourceKey>,

    bindings: FrameVec<FrameVec<ResourceIndex>>,
}

impl FrameResources {
    pub fn new(num_binding_namespaces: usize) -> Self {
        Self::new_in(num_binding_namespaces, FrameAllocator::fallback())
    }

    pub fn new_in(num_binding_namespaces: usize, allocator: FrameAllocator) -> Self {
        let mut bindings = FrameVec::with_capacity_in(num_binding_namespaces, allocator.clone());
        for _ in 0..num_binding_namespaces {
            bindings.push(FrameVec::new_in(allocator.clone()));
        }
        FrameResources {
            available: FrameVec::with_capacity_in(32, allocator.clone()),
            resources: FrameVec::with_capacity_in(32, allocator),
            bindings,
        }
    }

    pub fn allocate(&mut self, descriptor: ResourceKey) -> ResourceIndex {
        let mut resource = None;
        for (desc, resources) in &mut self.available {
            if *desc == descriptor {
                resource = resources.pop();
                break;
            }
        }

        let idx = resource.unwrap_or_else(|| {
            let res = self.resources.len() as u16;
            self.resources.push(descriptor);
            res
        });

        ResourceIndex::temporary(idx)
    }

    pub fn free(&mut self, descriptor: ResourceKey, index: ResourceIndex) {
        assert!(index.allocation == Allocation::Temporary);
        let mut pool_idx = self.available.len();
        for (idx, (desc, _)) in self.available.iter().enumerate() {
            if *desc == descriptor {
                pool_idx = idx;
                break;
            }
        }
        if pool_idx == self.available.len() {
            let allocator = self.available.allocator().clone();
            self.available.push((descriptor, FrameVec::with_capacity_in(8, allocator)));
        }

        self.available[pool_idx].1.push(index.index);
    }

    pub(crate) fn descriptors(&self) -> &[ResourceKey] {
        &self.resources
    }

    pub fn set_resource_table(
        &mut self,
        namespace: BindingsNamespace,
        table: FrameVec<ResourceIndex>,
    ) {
        self.bindings[namespace.0 as usize] = table;
    }
}
