use crate::units::*;
use crate::render_pass::{BuiltRenderPass, RenderPassConfig, RenderPassIo, PassKind};
use crate::batching::ComputeBatcher;



pub struct ComputePassContext<'l> {
    pub batcher: &'l mut ComputeBatcher,
}

pub struct ComputePassBuilder {
    batcher: ComputeBatcher
}

impl ComputePassBuilder {
    pub fn new() -> Self {
        ComputePassBuilder {
            batcher: ComputeBatcher::new(),
        }
    }

    pub fn ctx(&mut self) -> ComputePassContext {
        ComputePassContext {
            batcher: &mut self.batcher,
        }
    }

    pub fn begin(&mut self) {}

    pub fn end(&mut self) -> BuiltRenderPass {
        let mut batches = Vec::new();
        self.batcher.finish(&mut batches);

        BuiltRenderPass {
            batches,
            config: RenderPassConfig::compute(),
            size: SurfaceIntSize::zero(),
            io: RenderPassIo::default(),
            kind: PassKind::Compute,
        }
    }
}
