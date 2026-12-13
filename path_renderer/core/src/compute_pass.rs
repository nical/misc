use crate::units::*;
use crate::render_pass::{BuiltRenderPass, RenderPassConfig, RenderPassIo, PassKind};
use crate::allocator::frame::{FrameAllocator, FrameVec};
use crate::batching::{BatchStore, ComputeBatcher};



pub struct ComputePassContext<'l> {
    pub batcher: &'l mut ComputeBatcher,
    pub batch_store: &'l mut BatchStore,
}

pub struct ComputePassBuilder {
    batcher: ComputeBatcher,
    batch_store: BatchStore,
}

impl ComputePassBuilder {
    pub fn new() -> Self {
        Self::new_with_allocator(FrameAllocator::fallback())
    }

    pub fn new_with_allocator(allocator: FrameAllocator) -> Self {
        ComputePassBuilder {
            batcher: ComputeBatcher::new_in(allocator.clone()),
            batch_store: BatchStore::new(allocator),
        }
    }

    pub fn ctx(&mut self) -> ComputePassContext {
        ComputePassContext {
            batcher: &mut self.batcher,
            batch_store: &mut self.batch_store,
        }
    }

    pub fn begin(&mut self) {
        self.batch_store.clear();
    }

    pub fn end(&mut self) -> BuiltRenderPass {
        let mut batches = FrameVec::new_in(self.batch_store.allocator());
        self.batcher.finish(&mut batches);

        BuiltRenderPass {
            batches,
            batch_store: std::mem::take(&mut self.batch_store),
            config: RenderPassConfig::compute(),
            size: SurfaceIntSize::zero(),
            io: RenderPassIo::default(),
            kind: PassKind::Compute,
        }
    }
}
