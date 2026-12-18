#![allow(mismatched_lifetime_syntaxes)]

use core::allocator::frame::{FrameAllocator, FrameVec};
use core::compute_pass::{ComputePassBuilder, ComputePassContext};
use core::instance::{FrameResources, Passes};
use core::render_pass::{BuiltRenderPass, RenderPassBuilder, RenderPassContext, ColorAttachment};
use core::{BindingsId, BindingsNamespace, RenderPassConfig, SurfaceKind, units::*};
use core::render_task::{RenderTask, RenderTaskAdress};
use core::resources::{ResourceKey, TextureKind};
use core::gpu::GpuBufferWriter;

use guillotiere::{AllocatorOptions, SimpleAtlasAllocator};

type ResourceIndex = u16;

pub struct RenderStack {
    levels: FrameVec<StackLevel>,
    current: usize,
    resources: FrameVec<ResourceKey>,
    /// Per-kind configuration for the atlases of pooled levels.
    allocations: FrameVec<AllocationParameters>,
    /// Render passes that were flushed before calling finish.
    built_render_passes: FrameVec<BuiltRenderPass>,
    bindings_namespace: BindingsNamespace,
    frame_allocator: FrameAllocator,
}

impl RenderStack {
    /// Create a render stack.
    ///
    /// `allocations` configures the size and atlas options of pooled levels
    /// per texture kind. Kinds that are not listed use a 2048x2048 atlas with
    /// default allocator options.
    pub fn new(namespace: BindingsNamespace, allocations: &[AllocationParameters]) -> Self {
        Self::with_fallback_allocator(namespace, allocations)
    }

    pub fn with_fallback_allocator(namespace: BindingsNamespace, allocations: &[AllocationParameters]) -> Self {
        Self::with_allocator(namespace, allocations, FrameAllocator::fallback())
    }

    pub fn with_allocator(
        namespace: BindingsNamespace,
        allocations: &[AllocationParameters],
        frame_allocator: FrameAllocator,
    ) -> Self {
        let mut levels = FrameVec::with_capacity_in(8, frame_allocator.clone());
        // Push a dummy root level so that the current level
        // always points to a valid index.
        levels.push(StackLevel::Root);

        let mut allocation_table =
            FrameVec::with_capacity_in(allocations.len(), frame_allocator.clone());
        allocation_table.extend_from_slice(allocations);

        RenderStack {
            levels,
            resources: FrameVec::new_in(frame_allocator.clone()),
            allocations: allocation_table,
            current: 0,
            built_render_passes: FrameVec::with_capacity_in(16, frame_allocator.clone()),
            bindings_namespace: namespace,
            frame_allocator,
        }
    }

    /// Push a level that renders into a temporary resource managed by the stack.
    pub fn push(
        &mut self,
        f32_buffer: &mut GpuBufferWriter,
        params: &StackLevelParams,
    ) -> RenderPassContext {
        // Intermediate targets are commonly sampled by a lower level, so
        // request texture binding support for all pooled resources.
        let kind = params.kind.with_binding();

        debug_assert!(
            !kind.is_depth_stencil() && !kind.is_msaa(),
            "Pooled levels describe the resolved color or alpha target"
        );

        let config = RenderPassConfig {
            msaa: params.msaa,
            depth: params.depth,
            stencil: params.stencil,
            attachments: [surface_kind(kind), SurfaceKind::None, SurfaceKind::None],
        };

        // Try to allocate the task in the nearest compatible level. If its
        // atlas is full, flush the levels above the current one and retry.
        //
        // The level we are pushing into is above `current`, so flushing
        // everything above `current` also removes it. All flushed levels are
        // complete and their passes have to run before the current level, so
        // ending them early does not change the order of the passes.
        let mut flushed = false;
        loop {
            let lvl = self.find_or_create_atlased_render_level(kind, config, params.bounds.size());
            let level = match &mut self.levels[lvl] {
                StackLevel::Render(level) => level,
                _ => unreachable!(),
            };
            let allocator = level.allocator.as_mut().unwrap();
            if let Some(alloc) = allocator.allocate(params.bounds.size().cast_unit()) {
                let offset = alloc.min.cast_unit().to_f32().to_vector();
                let task = RenderTask::new_sub_task(f32_buffer, &params.bounds, offset, level.size);
                // Pooled resources have no content worth preserving, so a load
                // is treated as a clear.
                if params.load_op != LoadOp::DontCare {
                    level.load_op = LoadOp::Clear;
                }
                self.push_impl(lvl, task);

                return self.render_ctx().unwrap();
            }

            // After a flush the next iteration creates a level with a fresh
            // atlas that is guaranteed to fit the task, so a second failure
            // means the task cannot be allocated at all.
            assert!(
                !flushed,
                "Render task of size {:?} does not fit a fresh atlas",
                params.bounds.size(),
            );
            flushed = true;
            self.flush();
        }
    }

    /// Find the nearest compatible pooled level above the current one,
    /// creating it if there is none.
    fn find_or_create_atlased_render_level(
        &mut self,
        kind: TextureKind,
        config: RenderPassConfig,
        bounds_size: SurfaceIntSize,
    ) -> usize {
        let mut lvl = self.current + 1;
        while lvl < self.levels.len() {
            if let StackLevel::Render(level) = &self.levels[lvl] {
                if level.kind == Some(kind) && level.config == config {
                    return lvl;
                }
            }

            lvl += 1;
        }

        let allocation = self.allocation_parameters(kind);
        // The allocator rounds allocations up to the alignment, so the atlas
        // has to fit the rounded size to guarantee that a fresh one succeeds.
        let requested_size = aligned_size(bounds_size, allocation.alignment);
        let desired_size = SurfaceIntSize::new(
            allocation.size.width.max(requested_size.width),
            allocation.size.height.max(requested_size.height),
        );

        // A push lands on the nearest compatible level above the current
        // one, so the new level can only be read by levels between it and
        // the nearest compatible level below it (inclusive). If there is
        // none, any level can read it. Passes run from the top level down,
        // so the new level's texture only has to differ from the textures
        // of these potential readers: other levels using the same texture
        // are either done reading before it is written, or written after
        // all of its readers have run.
        //
        // The loop above returned if a compatible level exists above the
        // current one, so the nearest compatible level below the new one is
        // at or below the current level.
        let readers_start = self.levels[..=self.current].iter()
            .rposition(|level| match level {
                StackLevel::Render(level) => level.kind == Some(kind) && level.config == config,
                _ => false,
            })
            .unwrap_or(0);

        // Pick from an available resource, or create one. The atlas and the
        // level use the actual size of the resource, which can be larger than
        // the configured size if a previous push needed more space.
        let mut resource = None;
        for (idx, key) in self.resources.iter().enumerate() {
            let binding = BindingsId::new(
                self.bindings_namespace,
                idx as ResourceIndex,
            );
            if let Some((resource_kind, size)) = key.as_texture() {
                let forbidden = self.levels[readers_start..].iter()
                    .any(|level| level.render().map_or(false, |level| level.binding == binding));
                if !forbidden
                    && resource_kind == kind
                    && size.contains(requested_size) {

                    resource = Some((idx, size));
                    break;
                }
            }
        }

        let (resource_index, resource_size) = resource.unwrap_or_else(|| {
            let idx = self.resources.len();
            self.resources.push(ResourceKey::texture(kind, desired_size));

            (idx, desired_size)
        });

        let binding = BindingsId::new(
            self.bindings_namespace,
            resource_index as ResourceIndex,
        );

        let allocator = SimpleAtlasAllocator::with_options(
            resource_size.cast_unit(),
            &allocation.allocator_options(),
        );

        let level = self.new_render_level(resource_size, config, binding, Some((kind, allocator)));
        self.levels.push(level);

        self.levels.len() - 1
    }

    /// Push a level that renders into an external target.
    ///
    /// The caller is responsible for the placement of the render task in the
    /// target, which lets it manage atlases that outlive the frame.
    ///
    /// `load_op` specifies what happens to the existing content of the target
    /// at the start of the pass. Several pushes into the same level are
    /// batched into one pass, so their load operations are merged (see
    /// `LoadOp::merge`).
    pub fn push_into(&mut self, target: &ExternalTarget, task: RenderTask, load_op: LoadOp) {
        let mut lvl = self.current + 1;
        while lvl < self.levels.len() {
            let binding = self.levels[lvl].render().map(|level| level.binding);
            if binding == Some(target.binding) {
                break;
            }

            lvl += 1;
        }

        if lvl >= self.levels.len() {
            let level = self.new_render_level(target.size, target.config, target.binding, None);
            self.levels.push(level);
        }

        let level = self.levels[lvl].render_mut().unwrap();
        debug_assert_eq!(level.size, target.size);
        debug_assert_eq!(level.config, target.config);
        level.load_op = level.load_op.merge(load_op);
        // The multisampled attachment is a transient resource shared with
        // other levels, so there is nothing to load from it.
        debug_assert!(
            !(level.config.msaa && level.load_op == LoadOp::Load),
            "LoadOp::Load is not supported with msaa"
        );
        self.push_impl(lvl, task);
    }

    /// Create a level with its transient msaa and depth-stencil attachments.
    ///
    /// `pooled` holds the texture kind and atlas allocator of pooled levels.
    fn new_render_level(
        &mut self,
        size: SurfaceIntSize,
        config: RenderPassConfig,
        binding: BindingsId,
        pooled: Option<(TextureKind, SimpleAtlasAllocator)>,
    ) -> StackLevel {
        debug_assert!(config.attachments[1] == SurfaceKind::None);
        debug_assert!(config.attachments[2] == SurfaceKind::None);

        let color_kind = TextureKind::from_surface_kind(config.attachments[0]).with_attachment();
        let msaa_binding = config.msaa.then(|| {
            self.transient_attachment(color_kind.with_msaa(true), size)
        });
        let depth_stencil_binding = (config.depth || config.stencil).then(|| {
            self.transient_attachment(
                TextureKind::depth_stencil().with_attachment().with_msaa(config.msaa),
                size,
            )
        });

        let (kind, allocator) = pooled.unzip();

        let rect = SurfaceIntRect::from_size(size);
        let target = RenderTask {
            bounds: rect.to_f32(),
            offset: SurfaceVector::zero(),
            target_rect: rect,
            gpu_address: RenderTaskAdress::NONE,
        };
        let mut pass = RenderPassBuilder::new_with_allocator(self.frame_allocator.clone());
        pass.begin(&target, config);

        StackLevel::Render(RenderLevel {
            kind,
            allocator,
            pass,
            current_render_task: target,
            config,
            size,
            binding,
            msaa_binding,
            depth_stencil_binding,
            load_op: LoadOp::DontCare,
            parent: 0,
        })
    }

    /// Get or create a transient attachment.
    ///
    /// The content of msaa and depth-stencil attachments is discarded at the
    /// end of each pass and never read by other levels, so all levels share
    /// a single resource per kind and size.
    fn transient_attachment(&mut self, kind: TextureKind, size: SurfaceIntSize) -> BindingsId {
        let idx = self.resources.iter()
            .position(|resource| resource.as_texture() == Some((kind, size)))
            .unwrap_or_else(|| {
                self.resources.push(ResourceKey::texture(kind, size));
                self.resources.len() - 1
            });

        BindingsId::new(self.bindings_namespace, idx as ResourceIndex)
    }

    /// The allocation configuration for a texture kind, falling back to
    /// default atlas settings if the kind is not configured.
    fn allocation_parameters(&self, kind: TextureKind) -> AllocationParameters {
        let kind = kind.with_binding();
        self.allocations.iter()
            .find(|params| params.kind.with_binding() == kind)
            .copied()
            .unwrap_or_else(|| AllocationParameters::new(kind, SurfaceIntSize::new(2048, 2048)))
    }

    fn push_impl(&mut self, lvl: usize, task: RenderTask) {
        debug_assert!(lvl > self.current);
        let current = self.current;
        let level = self.levels[lvl].render_mut().unwrap();
        level.parent = current;
        level.pass.set_render_task(&task);
        level.current_render_task = task;
        self.current = lvl;
    }

    pub fn pop(&mut self) -> Result<TaskLocation, RenderStackError> {
        if self.current < 1 {
            return Err(RenderStackError::UnbalancedStack);
        }

        let level = match &self.levels[self.current] {
            StackLevel::Render(level) => level,
            StackLevel::Compute(_) => {
                return Err(RenderStackError::PopComputeInsteadOfRender);
            }
            StackLevel::Root => {
                return Err(RenderStackError::UnbalancedStack);
            }
        };

        self.current = level.parent;

        Ok(TaskLocation {
            gpu_address: level.current_render_task.gpu_address,
            binding: level.binding,
        })
    }

    pub fn push_compute(&mut self) -> ComputePassContext {
        let mut lvl = self.current + 1;
        while lvl < self.levels.len() {
            if let StackLevel::Compute(_) = &self.levels[lvl] {
                break;
            }

            lvl += 1;
        }

        if lvl >= self.levels.len() {
            let mut pass = ComputePassBuilder::new_with_allocator(self.frame_allocator.clone());
            pass.begin();
            self.levels.push(StackLevel::Compute(ComputeLevel {
                pass,
                parent: self.current,
            }));
        }

        let current = self.current;
        self.current = lvl;
        match &mut self.levels[lvl] {
            StackLevel::Compute(level) => {
                level.parent = current;
                level.pass.ctx()
            }
            _ => unreachable!(),
        }
    }

    pub fn pop_compute(&mut self) -> Result<(), RenderStackError> {
        self.current = match &self.levels[self.current] {
            StackLevel::Compute(level) => level.parent,
            StackLevel::Render(_) => {
                return Err(RenderStackError::PopRenderInsteadOfCompute);
            }
            StackLevel::Root => {
                return Err(RenderStackError::UnbalancedStack);
            }
        };

        Ok(())
    }

    pub fn ctx(&mut self) -> PassContext<'_> {
        match &mut self.levels[self.current] {
            StackLevel::Render(level) => PassContext::Render(level.pass.ctx()),
            StackLevel::Compute(level) => PassContext::Compute(level.pass.ctx()),
            StackLevel::Root => PassContext::None,
        }
    }

    pub fn render_ctx(&mut self) -> Option<RenderPassContext<'_>> {
        match &mut self.levels[self.current] {
            StackLevel::Render(level) => Some(level.pass.ctx()),
            _ => None,
        }
    }

    pub fn compute_ctx(&mut self) -> Option<ComputePassContext<'_>> {
        match &mut self.levels[self.current] {
            StackLevel::Compute(level) => Some(level.pass.ctx()),
            _ => None,
        }
    }

    pub fn current_render_task(&self) -> Option<&RenderTask> {
        Some(&self.levels[self.current].render()?.current_render_task)
    }

    pub fn flush(&mut self) {
        let mut passes = std::mem::replace(
            &mut self.built_render_passes,
            FrameVec::new_in(self.frame_allocator.clone()),
        );
        passes.reserve(self.levels.len() - self.current);
        self.flush_into(&mut |built_pass| passes.push(built_pass));
        self.built_render_passes = passes;
    }

    fn flush_into(&mut self, out_passes: &mut dyn FnMut(BuiltRenderPass)) {
        while self.levels.len() > self.current + 1 {
            let mut level = match self.levels.pop().unwrap() {
                StackLevel::Render(level) => level,
                StackLevel::Compute(mut level) => {
                    out_passes(level.pass.end());
                    continue;
                }
                StackLevel::Root => unreachable!("The root level is never flushed"),
            };
            let mut built_pass = level.pass.end();

            // A pass without draws only matters for its clear. Skipping it also
            // preserves content written into the target by other means, for
            // example by a compute level.
            if built_pass.is_empty() && level.load_op != LoadOp::Clear {
                continue;
            }

            built_pass.set_color_attachments(&[
                ColorAttachment {
                    non_msaa: Some(level.binding),
                    msaa: level.msaa_binding,
                    load: level.load_op == LoadOp::Load,
                    // With msaa, the operations apply to the multisampled
                    // attachment which is resolved into the non-msaa one and
                    // then discarded.
                    store: !level.config.msaa,
                    clear: level.load_op == LoadOp::Clear,
                },
            ]);
            built_pass.set_depth_stencil_attachment(level.depth_stencil_binding);
            out_passes(built_pass);
        }
    }

    pub fn finish(mut self, passes: &mut Passes, resources: &mut FrameResources) {
        // Push render passes we have previously flushed (if any)
        let flushed = std::mem::replace(
            &mut self.built_render_passes,
            FrameVec::new_in(self.frame_allocator.clone()),
        );
        for built_pass in flushed {
            passes.push_render_pass(built_pass);
        }

        // Flush the rest of the render passes.
        self.flush_into(&mut |built_pass| passes.push_render_pass(built_pass));

        // Build the resource table.
        let mut resource_table = FrameVec::with_capacity_in(
            self.resources.len(),
            self.frame_allocator.clone(),
        );
        for resource in &self.resources {
            resource_table.push(resources.allocate(*resource));
        }
        for (resource_index, key) in resource_table.iter().zip(self.resources.iter()) {
            resources.free(*key, *resource_index);
        }
        resources.set_resource_table(self.bindings_namespace, resource_table);
    }
}

pub struct TaskLocation {
    pub binding: BindingsId,
    pub gpu_address: RenderTaskAdress,
}

pub struct StackLevelParams {
    pub bounds: SurfaceIntRect,
    pub kind: TextureKind,
    /// What the pushed render task expects of the content of its allocation
    /// at the start of the pass.
    ///
    /// Pooled resources are reused, so `Load` is treated as `Clear`. The level
    /// is cleared unless all of the pushes into it use `DontCare`.
    pub load_op: LoadOp,
    pub msaa: bool,
    pub depth: bool,
    pub stencil: bool,
}

/// Per-kind configuration for the texture atlases managed by the stack.
#[derive(Copy, Clone, Debug)]
pub struct AllocationParameters {
    /// The texture kind this configuration applies to.
    ///
    /// Pooled textures always have to be sampled by lower levels, so the
    /// binding capability is ignored when matching.
    pub kind: TextureKind,
    /// The size of the atlas.
    ///
    /// Tasks that don't fit are still allocated by enlarging the atlas, so
    /// this is a lower bound for the atlas size.
    pub size: SurfaceIntSize,
    /// Round the allocation sizes up to a multiple of this value.
    pub alignment: SurfaceIntSize,
    /// Sizes below this threshold are considered small by the allocator.
    pub small_size_threshold: i32,
    /// Sizes above this threshold are considered large by the allocator.
    pub large_size_threshold: i32,
}

impl AllocationParameters {
    /// Create a configuration with the default atlas options.
    pub fn new(kind: TextureKind, size: SurfaceIntSize) -> Self {
        let options = AllocatorOptions::default();
        AllocationParameters {
            kind,
            size,
            alignment: options.alignment.cast_unit(),
            small_size_threshold: options.small_size_threshold,
            large_size_threshold: options.large_size_threshold,
        }
    }

    fn allocator_options(&self) -> AllocatorOptions {
        AllocatorOptions {
            alignment: self.alignment.cast_unit(),
            small_size_threshold: self.small_size_threshold,
            large_size_threshold: self.large_size_threshold,
        }
    }
}

/// What happens to the existing content of a render target at the start of a
/// pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LoadOp {
    /// The content is undefined.
    DontCare,
    /// The content is preserved.
    Load,
    /// The content is cleared.
    Clear,
}

impl LoadOp {
    /// Combine the load operations of two pushes into the same pass.
    ///
    /// `DontCare` defers to the other operation. Mixing `Load` and `Clear`
    /// is a logic error because the clear would discard the content that the
    /// other push expects to be preserved. In release builds `Load` wins:
    /// stale content in a cleared region is less damaging than losing content
    /// that may have been produced in earlier frames.
    pub fn merge(self, other: LoadOp) -> LoadOp {
        match (self, other) {
            (LoadOp::DontCare, op) | (op, LoadOp::DontCare) => op,
            (a, b) if a == b => a,
            _ => {
                debug_assert!(false, "Mixing LoadOp::Load and LoadOp::Clear in the same pass");
                LoadOp::Load
            }
        }
    }
}

/// Describes a render target that is not managed by the stack.
#[derive(Copy, Clone, Debug)]
pub struct ExternalTarget {
    pub binding: BindingsId,
    pub size: SurfaceIntSize,
    pub config: RenderPassConfig,
}

fn surface_kind(kind: TextureKind) -> SurfaceKind {
    match (kind.is_alpha(), kind.is_hdr()) {
        (false, false) => SurfaceKind::Color,
        (true, false) => SurfaceKind::Alpha,
        (false, true) => SurfaceKind::HdrColor,
        (true, true) => SurfaceKind::HdrAlpha,
    }
}

/// Round a size up to a multiple of `alignment`.
fn aligned_size(size: SurfaceIntSize, alignment: SurfaceIntSize) -> SurfaceIntSize {
    SurfaceIntSize::new(
        aligned_dimension(size.width, alignment.width),
        aligned_dimension(size.height, alignment.height),
    )
}

fn aligned_dimension(value: i32, alignment: i32) -> i32 {
    if alignment <= 1 {
        return value;
    }

    (value + alignment - 1) / alignment * alignment
}

#[derive(Debug)]
pub enum RenderStackError {
    UnbalancedStack,
    PopComputeInsteadOfRender,
    PopRenderInsteadOfCompute,
}

struct RenderLevel {
    pass: RenderPassBuilder,
    current_render_task: RenderTask,
    allocator: Option<SimpleAtlasAllocator>,
    /// The texture kind of pooled levels. `None` for external levels, which
    /// are excluded from the search for compatible
    /// levels.
    kind: Option<TextureKind>,
    config: RenderPassConfig,
    /// The size of the render target.
    size: SurfaceIntSize,
    binding: BindingsId,
    /// Transient multisampled color attachment, if the config uses msaa.
    msaa_binding: Option<BindingsId>,
    /// Transient depth-stencil attachment, if the config uses depth or stencil.
    depth_stencil_binding: Option<BindingsId>,
    /// What happens to the existing content of the target at the start of
    /// the pass.
    load_op: LoadOp,
    /// Index of the level that was current when this level was last pushed.
    /// A level is always above its parent, so it can't be pushed again while
    /// it is still on the active chain, and a single index is sufficient.
    parent: usize,
}

struct ComputeLevel {
    pass: ComputePassBuilder,
    /// Index of the level that was current when this level was last pushed.
    parent: usize,
}

/// A level of the render stack.
enum StackLevel {
    Render(RenderLevel),
    Compute(ComputeLevel),
    /// Dummy root level so that the current level always points to a valid
    /// index.
    Root,
}

impl StackLevel {
    fn render(&self) -> Option<&RenderLevel> {
        match self {
            StackLevel::Render(level) => Some(level),
            _ => None,
        }
    }

    fn render_mut(&mut self) -> Option<&mut RenderLevel> {
        match self {
            StackLevel::Render(level) => Some(level),
            _ => None,
        }
    }
}

pub enum PassContext<'l> {
    Render(RenderPassContext<'l>),
    Compute(ComputePassContext<'l>),
    None,
}

impl<'l> PassContext<'l> {
    pub fn render(self) -> Option<RenderPassContext<'l>> {
        match self {
            PassContext::Render(pass) => Some(pass),
            _ => None,
        }
    }

    pub fn compute(self) -> Option<ComputePassContext<'l>> {
        match self {
            PassContext::Compute(pass) => Some(pass),
            _ => None,
        }
    }

    pub fn is_render(&self) -> bool {
        match self {
            PassContext::Render(..) => true,
            _ => false,
        }
    }

    pub fn is_compute(&self) -> bool {
        match self {
            PassContext::Compute(..) => true,
            _ => false,
        }
    }

    pub fn is_none(&self) -> bool {
        match self {
            PassContext::None => true,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use core::gpu::*;

    fn gpu_buffer() -> GpuBuffer {
        let staging_buffers = Arc::new(Mutex::new(StagingBufferPool::new_cpu_only(16 * 1024)));
        let mut buffer_resource = GpuBufferResources::new(&GpuBufferDescriptor::rgba32_float_texture("test"));
        buffer_resource.begin_frame(staging_buffers)
    }

    fn params(kind: TextureKind, w: i32, h: i32) -> StackLevelParams {
        StackLevelParams {
            load_op: LoadOp::DontCare,
            msaa: false,
            depth: false,
            stencil: false,
            bounds: SurfaceIntRect {
                min: SurfaceIntPoint::new(0, 0),
                max: SurfaceIntPoint::new(w, h),
            },
            kind,
        }
    }

    fn pooled_texture_size(stack: &RenderStack, kind: TextureKind) -> SurfaceIntSize {
        stack.resources.iter()
            .filter_map(|resource| resource.as_texture())
            .find(|(resource_kind, _)| *resource_kind == kind.with_binding())
            .map(|(_, size)| size)
            .unwrap()
    }

    const COLOR: TextureKind = TextureKind::color_attachment();
    const ALPHA: TextureKind = TextureKind::alpha_attachment();

    fn root_binding() -> BindingsId {
        BindingsId::new(BindingsNamespace::testing(1), 0)
    }

    fn root_target() -> ExternalTarget {
        ExternalTarget {
            binding: root_binding(),
            size: SurfaceIntSize::new(800, 600),
            config: RenderPassConfig {
                msaa: true,
                attachments: [SurfaceKind::Color, SurfaceKind::None, SurfaceKind::None],
                ..RenderPassConfig::default()
            },
        }
    }

    /// Push an 800x600 external root target.
    fn push_root(stack: &mut RenderStack, f32_buffer: &mut GpuBufferWriter) -> RenderTask {
        let task = RenderTask::new(f32_buffer, SurfaceIntSize::new(800, 600), SurfaceIntVector::zero());
        stack.push_into(&root_target(), task, LoadOp::Clear);
        task
    }

    fn finish(stack: RenderStack) {
        let mut resources = FrameResources::new(2);
        let mut passes = Passes::new();
        stack.finish(&mut passes, &mut resources);
    }

    #[test]
    fn basic_stack() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        assert_eq!(stack.current_render_task(), None);

        let root_task = push_root(&mut stack, &mut f32_buffer);
        assert_eq!(stack.current_render_task(), Some(&root_task));

        assert_eq!(stack.render_ctx().unwrap().render_task, root_task.gpu_address);
        assert_eq!(stack.render_ctx().unwrap().config, root_target().config);

        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let t1_1 = *stack.current_render_task().unwrap();
        assert_eq!(t1_1.bounds.size(), SurfaceSize::new(10.0, 10.0));
        assert_eq!(stack.render_ctx().unwrap().render_task, t1_1.gpu_address);
        let config = stack.render_ctx().unwrap().config;
        assert_eq!(config.attachments[0], SurfaceKind::Color);
        assert!(!config.msaa && !config.depth && !config.stencil);
        assert_eq!(stack.current_render_task(), Some(&t1_1));

        stack.pop().ok().unwrap();

        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let t1_2 = *stack.current_render_task().unwrap();
        assert_eq!(t1_2.bounds.size(), SurfaceSize::new(10.0, 10.0));

        stack.push(&mut f32_buffer, &params(COLOR, 20, 10));
        let t2_1 = *stack.current_render_task().unwrap();
        assert_eq!(t2_1.bounds.size(), SurfaceSize::new(20.0, 10.0));
        assert_eq!(stack.current_render_task(), Some(&t2_1));

        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), Some(&t1_2));
        assert_eq!(stack.render_ctx().unwrap().render_task, t1_2.gpu_address);

        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), Some(&root_task));

        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), None);

        finish(stack);
    }

    #[test]
    fn pop_after_skipping_levels() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        // Level 1.
        let root_task = push_root(&mut stack, &mut f32_buffer);
        // Levels 2 and 3.
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let c1 = *stack.current_render_task().unwrap();
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let c2 = *stack.current_render_task().unwrap();
        assert_eq!(stack.current_render_task(), Some(&c2));
        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), Some(&c1));
        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), Some(&root_task));

        // Levels 2 and 3 are color, so this skips them and creates level 4.
        stack.push(&mut f32_buffer, &params(ALPHA, 10, 10));
        let a1 = *stack.current_render_task().unwrap();
        assert_eq!(stack.current_render_task(), Some(&a1));

        // Popping must return to the root level, not to level 3.
        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), Some(&root_task));

        stack.pop().ok().unwrap();
        assert_eq!(stack.current_render_task(), None);

        finish(stack);
    }

    #[test]
    fn shared_textures() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        // Level 1 renders into the root binding.
        push_root(&mut stack, &mut f32_buffer);

        // Three nested color levels: 2 and 4 can share a texture, 3 can't share
        // with either of them.
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let b4 = stack.pop().unwrap().binding;
        let b3 = stack.pop().unwrap().binding;
        let b2 = stack.pop().unwrap().binding;
        assert_ne!(b2, b3);
        assert_ne!(b3, b4);
        assert_eq!(b2, b4);
        assert_ne!(b2, root_binding());

        // Root -> alpha -> color skips the color levels 2 to 4 and creates alpha
        // level 5 then color level 6. Level 6's parent is the alpha level, but its
        // color neighbor is level 4: a color push from level 4 would land on
        // level 6, so they can't share a texture.
        stack.pop().ok().unwrap();
        assert!(stack.pop().is_err());
        push_root(&mut stack, &mut f32_buffer);
        stack.push(&mut f32_buffer, &params(ALPHA, 10, 10));
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let b_after_alpha = stack.pop().unwrap().binding;
        assert_ne!(b_after_alpha, b4);

        finish(stack);
    }

    #[test]
    fn flush_full_atlas() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        push_root(&mut stack, &mut f32_buffer);

        // The first 2000x2000 task almost fills the default 2048x2048 atlas.
        // The clear keeps the otherwise empty pass from being skipped.
        let big = StackLevelParams { load_op: LoadOp::Clear, ..params(COLOR, 2000, 2000) };
        stack.push(&mut f32_buffer, &big);
        let t1 = *stack.current_render_task().unwrap();
        assert!(stack.built_render_passes.is_empty());
        let num_resources = stack.resources.len();
        let b1 = stack.pop().unwrap().binding;

        // The second one does not fit. The level is flushed, its full atlas is
        // discarded and a fresh one is created for the retry.
        stack.push(&mut f32_buffer, &big);
        let t2 = *stack.current_render_task().unwrap();
        assert_eq!(stack.built_render_passes.len(), 1);
        assert_eq!(stack.levels.len(), 3);
        assert_eq!(stack.current, 2);
        assert_eq!(t2.target_rect.min, SurfaceIntPoint::new(0, 0));
        assert_ne!(t1.gpu_address, t2.gpu_address);
        let b2 = stack.pop().unwrap().binding;

        // The flushed resource is reused.
        assert_eq!(b1, b2);
        assert_eq!(stack.resources.len(), num_resources);

        finish(stack);
    }

    #[test]
    fn flush_keeps_current_level() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        push_root(&mut stack, &mut f32_buffer);

        // Levels 2 and 3, both with a 2048x2048 atlas.
        stack.push(&mut f32_buffer, &params(COLOR, 1000, 1000));
        let mid = *stack.current_render_task().unwrap();
        let big = StackLevelParams { load_op: LoadOp::Clear, ..params(COLOR, 2000, 2000) };
        stack.push(&mut f32_buffer, &big);
        let num_resources = stack.resources.len();
        let b3 = stack.pop().unwrap().binding;

        // The second big task does not fit in level 3's atlas. Flushing must
        // only remove levels above the current one, leaving level 2 intact.
        stack.push(&mut f32_buffer, &big);
        let big2 = *stack.current_render_task().unwrap();
        assert_eq!(stack.current, 3);
        assert_eq!(stack.levels.len(), 4);
        assert_eq!(stack.built_render_passes.len(), 1);
        assert_eq!(stack.current_render_task(), Some(&big2));
        assert_eq!(stack.levels[2].render().unwrap().current_render_task, mid);
        let b3_retry = stack.pop().unwrap().binding;
        assert_eq!(b3, b3_retry);
        assert_eq!(stack.resources.len(), num_resources);

        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn configured_allocations() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();

        let config = [AllocationParameters {
            alignment: SurfaceIntSize::new(16, 16),
            small_size_threshold: 32,
            large_size_threshold: 128,
            ..AllocationParameters::new(COLOR, SurfaceIntSize::new(256, 256))
        }];
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &config);

        push_root(&mut stack, &mut f32_buffer);

        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let t1 = *stack.current_render_task().unwrap();
        assert_eq!(t1.target_rect.min, SurfaceIntPoint::new(0, 0));
        stack.pop().ok().unwrap();

        // The 16x16 alignment is applied to the allocated rectangles.
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        let t2 = *stack.current_render_task().unwrap();
        assert_eq!(t2.target_rect.min.x % 16, 0);
        assert_eq!(t2.target_rect.min.y % 16, 0);
        assert_ne!(t2.target_rect.min, SurfaceIntPoint::new(0, 0));

        // The configured atlas size is used instead of the default one.
        assert_eq!(pooled_texture_size(&stack, COLOR), SurfaceIntSize::new(256, 256));

        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn alignment_enlarges_atlas() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();

        let config = [AllocationParameters {
            alignment: SurfaceIntSize::new(16, 16),
            ..AllocationParameters::new(COLOR, SurfaceIntSize::new(250, 250))
        }];
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &config);

        // 250 rounds up to 256, so the atlas has to grow to fit.
        stack.push(&mut f32_buffer, &params(COLOR, 250, 250));
        assert_eq!(pooled_texture_size(&stack, COLOR), SurfaceIntSize::new(256, 256));

        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn reused_resource_keeps_its_size() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();

        let config = [AllocationParameters::new(COLOR, SurfaceIntSize::new(256, 256))];
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &config);

        // The task is larger than the configured atlas size, so the atlas grows.
        stack.push(&mut f32_buffer, &params(COLOR, 300, 300));
        stack.pop().ok().unwrap();

        // The next task doesn't fit in the full atlas, so the atlas is flushed
        // and the larger resource is reused. The level must use the size of the
        // resource, not the configured size.
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        assert_eq!(pooled_texture_size(&stack, COLOR), SurfaceIntSize::new(300, 300));
        assert_eq!(stack.levels[stack.current].render().unwrap().size, SurfaceIntSize::new(300, 300));

        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn default_allocations() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));

        assert_eq!(pooled_texture_size(&stack, COLOR), SurfaceIntSize::new(2048, 2048));

        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn push_into_external_atlas() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        let cache_binding = BindingsId::new(BindingsNamespace::testing(1), 1);
        let cache_target = ExternalTarget {
            binding: cache_binding,
            size: SurfaceIntSize::new(512, 256),
            config: RenderPassConfig {
                attachments: [SurfaceKind::Color, SurfaceKind::None, SurfaceKind::None],
                ..RenderPassConfig::default()
            },
        };
        // Owned by the caller so that the allocations can outlive the frame.
        let cache_size = SurfaceIntSize::new(512, 256);
        let mut cache_atlas = SimpleAtlasAllocator::new(cache_size.cast_unit());

        push_root(&mut stack, &mut f32_buffer);

        let bounds = SurfaceIntRect {
            min: SurfaceIntPoint::new(100, 100),
            max: SurfaceIntPoint::new(150, 120),
        };

        let mut push_cached = |stack: &mut RenderStack, load_op: LoadOp| {
            let alloc = cache_atlas.allocate(bounds.size().cast_unit()).unwrap();
            let offset = alloc.min.cast_unit().to_f32().to_vector();
            let task = RenderTask::new_sub_task(&mut f32_buffer, &bounds, offset, cache_size);
            stack.push_into(&cache_target, task, load_op);
            assert_eq!(stack.current_render_task(), Some(&task));
            assert_eq!(stack.pop().unwrap().binding, cache_binding);
            task
        };

        // Both pushes reuse the same level and keep the caller's placement.
        let c1 = push_cached(&mut stack, LoadOp::DontCare);
        assert_eq!(stack.levels[2].render().unwrap().load_op, LoadOp::DontCare);
        let c2 = push_cached(&mut stack, LoadOp::Load);
        assert_eq!(stack.levels[2].render().unwrap().load_op, LoadOp::Load);
        let _c3 = push_cached(&mut stack, LoadOp::DontCare);
        assert_eq!(stack.levels[2].render().unwrap().load_op, LoadOp::Load);
        assert!(!c1.target_rect.intersects(&c2.target_rect));
        assert_eq!(stack.levels.len(), 3);

        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn merge_load_ops() {
        use LoadOp::*;
        assert_eq!(DontCare.merge(DontCare), DontCare);
        assert_eq!(DontCare.merge(Load), Load);
        assert_eq!(Load.merge(DontCare), Load);
        assert_eq!(DontCare.merge(Clear), Clear);
        assert_eq!(Clear.merge(DontCare), Clear);
        assert_eq!(Clear.merge(Clear), Clear);
        assert_eq!(Load.merge(Load), Load);
    }

    #[test]
    #[should_panic]
    #[cfg(debug_assertions)]
    fn mixing_load_and_clear() {
        LoadOp::Load.merge(LoadOp::Clear);
    }

    #[test]
    fn pooled_load_ops() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        push_root(&mut stack, &mut f32_buffer);

        let with_load_op = |load_op| StackLevelParams { load_op, ..params(COLOR, 10, 10) };

        // All pushes into level 2 are DontCare.
        stack.push(&mut f32_buffer, &with_load_op(LoadOp::DontCare));
        // Level 3 gets a Load followed by a DontCare.
        stack.push(&mut f32_buffer, &with_load_op(LoadOp::Load));
        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        stack.push(&mut f32_buffer, &with_load_op(LoadOp::DontCare));
        stack.push(&mut f32_buffer, &with_load_op(LoadOp::DontCare));
        // Level 4 gets a Clear.
        stack.push(&mut f32_buffer, &with_load_op(LoadOp::Clear));

        assert_eq!(stack.levels[2].render().unwrap().load_op, LoadOp::DontCare);
        assert_eq!(stack.levels[3].render().unwrap().load_op, LoadOp::Clear);
        assert_eq!(stack.levels[4].render().unwrap().load_op, LoadOp::Clear);

        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn transient_attachments() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        push_root(&mut stack, &mut f32_buffer);

        let msaa_depth = StackLevelParams { msaa: true, depth: true, ..params(COLOR, 10, 10) };

        // Levels 2 and 3 use msaa and depth, level 4 doesn't.
        stack.push(&mut f32_buffer, &msaa_depth);
        stack.push(&mut f32_buffer, &msaa_depth);
        stack.push(&mut f32_buffer, &params(COLOR, 10, 10));
        assert_eq!(stack.levels.len(), 5);

        let level = |i: usize| stack.levels[i].render().unwrap();
        let (l2, l3, l4) = (level(2), level(3), level(4));
        assert_ne!(l2.binding, l3.binding);
        assert!(l2.msaa_binding.is_some() && l2.depth_stencil_binding.is_some());
        assert_eq!(l2.msaa_binding, l3.msaa_binding);
        assert_eq!(l2.depth_stencil_binding, l3.depth_stencil_binding);
        assert_ne!(l2.msaa_binding, Some(l2.binding));
        assert_eq!(l4.msaa_binding, None);
        assert_eq!(l4.depth_stencil_binding, None);
        assert!(stack.levels[1].render().unwrap().msaa_binding.is_some());
        assert_ne!(stack.levels[1].render().unwrap().msaa_binding, l2.msaa_binding, "Different sizes");

        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        stack.pop().ok().unwrap();
        finish(stack);
    }

    #[test]
    fn shared_textures_across_configs() {
        let buffer = gpu_buffer();
        let mut f32_buffer = buffer.write();
        let mut stack = RenderStack::with_fallback_allocator(BindingsNamespace::testing(0), &[]);

        push_root(&mut stack, &mut f32_buffer);

        let plain = params(COLOR, 10, 10);
        let msaa = StackLevelParams { msaa: true, ..params(COLOR, 10, 10) };

        // Level 2: plain, level 3: msaa, level 4: plain, level 5: msaa.
        stack.push(&mut f32_buffer, &plain);
        stack.push(&mut f32_buffer, &msaa);
        stack.push(&mut f32_buffer, &plain);
        stack.push(&mut f32_buffer, &msaa);
        let b5 = stack.pop().unwrap().binding;
        let b4 = stack.pop().unwrap().binding;
        let b3 = stack.pop().unwrap().binding;
        let b2 = stack.pop().unwrap().binding;

        // Level 3 can read level 4: a plain push from level 3 lands on it.
        assert_ne!(b4, b3);
        assert_ne!(b4, b2);
        assert_ne!(b3, b2);
        // Level 5 can only be read by levels 3 and 4.
        assert_eq!(b5, b2);

        stack.pop().ok().unwrap();
        finish(stack);
    }
}
