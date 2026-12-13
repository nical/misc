#![allow(exported_private_dependencies)]

pub extern crate core;

mod renderer;

pub use renderer::*;
use core::batching::BrushId;
use core::wgpu;
use core::shading::Shaders;

pub struct Template {
}

impl Template {
    pub fn new(_device: &wgpu::Device, _shaders: &Shaders) -> Self {
        Template {}
    }

    pub fn new_brush(&self, brush_id: BrushId) -> TemplateBrush {
        TemplateBrush::new(brush_id)
    }
}
