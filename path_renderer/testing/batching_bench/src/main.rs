//! CPU-side batching benchmark.
//!
//! Batches `--items` primitives through a handful of renderers and patterns.
//! The GPU device is wgpu's noop backend: renderers can be constructed, but no
//! GPU work or rendering is performed. Only the batching path is measured.
//!
//! Example:
//! ```text
//! cargo run --release --bin batching_bench -- --items 10000 --frames 100
//! ```

use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use core::allocator::frame::FrameAllocatorStorage;
use core::allocator::ChunkPool;
use core::gpu::{GpuBufferDescriptor, GpuBufferResources, StagingBufferPool};
use core::path::Path;
use core::pattern::BuiltPattern;
use core::render_pass::{BuiltRenderPass, RenderPassBuilder, RenderPassConfig, RenderPassContext};
use core::render_task::{RenderTask, RenderTaskAdress};
use core::shading::{BlendMode, Shaders};
use core::transform::{TransformId, Transforms};
use core::units::{
    point, LocalToSurfaceTransform, LocalTransform, SurfaceIntPoint, SurfaceIntRect, SurfaceRect,
    SurfaceSpace, SurfaceVector,
};
use core::{wgpu, Color, ColorF, Sides};

use pattern_checkerboard::{Checkerboard, CheckerboardRenderer};
use pattern_color::SolidColorRenderer;
use pattern_gradients::{ExtendMode, GradientRenderer, GradientStop, LinearGradientDescriptor};
use rectangles::{RectangleRenderer, Rectangles};
use template::{Template, TemplateRenderer};
use tess::{MeshRenderer, Tessellation};
use tiling::{RendererOptions as TilingRendererOptions, TileRenderer, Tiling, TilingOptions};
use wpf::{Wpf, WpfMeshRenderer};

const RENDERERS: usize = 5;

struct Options {
    items: usize,
    frames: usize,
    warmup: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            items: 10_000,
            frames: 100,
            warmup: 10,
        }
    }
}

fn main() {
    let options = parse_options();
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let mut shaders = Shaders::new(&device);

    let rectangles = Rectangles::new(&device, &mut shaders).new_renderer(0);
    let meshes = Tessellation::new(&device, &mut shaders).new_renderer(1);
    let wpf = Wpf::new(&device, &mut shaders).new_renderer(2);
    let template = Template::new(&device, &shaders).new_renderer(3);
    let tiling = Tiling::new(&device, &mut shaders, &TilingOptions::default()).new_renderer(
        &device,
        &shaders,
        4,
        &TilingRendererOptions::default(),
    );

    let colors = SolidColorRenderer::register(&mut shaders);
    let mut gradients = GradientRenderer::register(&mut shaders);
    let checkers = CheckerboardRenderer::register(&mut shaders);

    let staging = Arc::new(Mutex::new(StagingBufferPool::new_cpu_only(64 * 1024)));
    let f32_resources = GpuBufferResources::new(&GpuBufferDescriptor::rgba32_float_texture(
        "batching_bench::f32",
    ));
    let f32_store = f32_resources.begin_frame(staging);
    let mut f32_buffer = f32_store.write();

    let stops = [
        GradientStop {
            color: ColorF {
                r: 0.9,
                g: 0.1,
                b: 0.1,
                a: 1.0,
            },
            offset: 0.0,
        },
        GradientStop {
            color: ColorF {
                r: 0.1,
                g: 0.2,
                b: 0.9,
                a: 1.0,
            },
            offset: 1.0,
        },
    ];

    let patterns = vec![
        colors.add(Color {
            r: 220,
            g: 30,
            b: 40,
            a: 255,
        }),
        colors.add(Color {
            r: 20,
            g: 160,
            b: 220,
            a: 180,
        }),
        gradients.add_linear(
            &mut f32_buffer,
            &LinearGradientDescriptor {
                stops: &stops,
                extend_mode: ExtendMode::Clamp,
                from: point(0.0, 0.0),
                to: point(180.0, 180.0),
            },
        ),
        checkers.add(
            &mut f32_buffer,
            &Checkerboard {
                color0: Color {
                    r: 240,
                    g: 240,
                    b: 240,
                    a: 255,
                },
                color1: Color {
                    r: 40,
                    g: 40,
                    b: 40,
                    a: 255,
                },
                offset: point(0.0, 0.0),
                scale: 12.0,
            },
        ),
        colors
            .add(Color {
                r: 30,
                g: 30,
                b: 30,
                a: 255,
            })
            .with_blend_mode(BlendMode::Overwrite),
    ];

    let mut transforms = Transforms::new();
    let mut transform_ids = Vec::new();
    for i in 0..16 {
        let x = (i % 4) as f32 * 280.0 - 420.0;
        let y = (i / 4) as f32 * 280.0 - 420.0;
        let scale = 0.6 + (i % 3) as f32 * 0.2;
        let transform: LocalToSurfaceTransform = LocalTransform::translation(x, y)
            .then_scale(scale, scale)
            .with_destination::<SurfaceSpace>();
        transform_ids.push(transforms.add(&transform));
    }

    let mut path_builder = Path::builder();
    path_builder.begin(point(0.0, 0.0));
    path_builder.line_to(point(140.0, 20.0));
    path_builder.line_to(point(100.0, 120.0));
    path_builder.line_to(point(25.0, 80.0));
    path_builder.end(true);
    let path = Arc::new(path_builder.build());

    let mut scene = Scene {
        rectangles,
        meshes,
        wpf,
        template,
        tiling,
        patterns,
        transforms,
        transform_ids,
        path,
    };

    let target = SurfaceIntRect {
        min: SurfaceIntPoint::new(0, 0),
        max: SurfaceIntPoint::new(2000, 2000),
    };
    let task = RenderTask {
        bounds: target.to_f32(),
        target_rect: target,
        offset: SurfaceVector::zero(),
        gpu_address: RenderTaskAdress::NONE,
    };
    let config = RenderPassConfig::default().with_depth(true);

    let chunk_pool = ChunkPool::new();
    // Keep the previous frame's built pass and allocator storage alive until
    // the start of the next frame, then drop them outside the timed section.
    let mut previous_frame: Option<(BuiltRenderPass, FrameAllocatorStorage)> = None;

    for frame in 0..options.warmup {
        drop(previous_frame.take());
        scene.begin_frame();

        let allocator = FrameAllocatorStorage::new(chunk_pool.clone());
        let mut builder = RenderPassBuilder::new_with_allocator(allocator.allocator());
        let (_, pass) = run_frame(
            &mut builder,
            &scene,
            &task,
            config,
            options.items,
            frame as u32,
        );
        previous_frame = Some((pass, allocator));
    }

    let mut frame_times = Vec::with_capacity(options.frames);
    let mut batches = 0;
    let total_start = Instant::now();
    for frame in 0..options.frames {
        drop(previous_frame.take());
        scene.begin_frame();

        let allocator = FrameAllocatorStorage::new(chunk_pool.clone());
        let mut builder = RenderPassBuilder::new_with_allocator(allocator.allocator());

        let start = Instant::now();
        let (batch_count, pass) = run_frame(
            &mut builder,
            &scene,
            &task,
            config,
            options.items,
            (options.warmup + frame) as u32,
        );
        frame_times.push(start.elapsed());
        previous_frame = Some((pass, allocator));
        batches += batch_count;
    }
    let total = total_start.elapsed();
    drop(previous_frame.take());

    frame_times.sort_unstable();
    let mean = total / options.frames as u32;
    let median = frame_times[frame_times.len() / 2];
    let min = frame_times[0];
    let max = *frame_times.last().unwrap();
    let per_item_ns = total.as_secs_f64() * 1e9 / (options.frames * options.items) as f64;
    let batches = batches as f64 / options.frames as f64;

    println!(
        "batching: {} items/frame, {} renderers, {} patterns, {} measured frames (+{} warmup)",
        options.items,
        RENDERERS,
        scene.patterns.len(),
        options.frames,
        options.warmup,
    );
    println!(
        "  mean:   {:>8.3} ms/frame  {:>7.1} ns/item  {:>7.1} batches/frame",
        mean.as_secs_f64() * 1000.0,
        per_item_ns,
        batches,
    );
    println!("  median: {:>8.3} ms/frame", median.as_secs_f64() * 1000.0);
    println!(
        "  min:    {:>8.3} ms/frame  max: {:>8.3} ms/frame",
        min.as_secs_f64() * 1000.0,
        max.as_secs_f64() * 1000.0,
    );
}

fn run_frame(
    builder: &mut RenderPassBuilder,
    scene: &Scene,
    task: &RenderTask,
    config: RenderPassConfig,
    items: usize,
    seed: u32,
) -> (usize, BuiltRenderPass) {
    builder.begin(task, config);
    builder.set_render_task(task);

    {
        let mut ctx = builder.ctx();
        scene.batch(&mut ctx, items, seed);
    }

    let pass = builder.end();
    let batch_count = pass.batches().len();

    (batch_count, pass)
}

struct Scene {
    rectangles: RectangleRenderer,
    meshes: MeshRenderer,
    wpf: WpfMeshRenderer,
    template: TemplateRenderer,
    tiling: TileRenderer,
    patterns: Vec<BuiltPattern>,
    transforms: Transforms,
    transform_ids: Vec<TransformId>,
    path: Arc<Path>,
}

impl Scene {
    fn begin_frame(&mut self) {
        self.rectangles.begin_frame();
        self.meshes.begin_frame();
        self.wpf.begin_frame();
        self.template.begin_frame();
        self.tiling.begin_frame();
    }

    fn batch(&self, ctx: &mut RenderPassContext, items: usize, seed: u32) {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9) | 1);

        for i in 0..items {
            let pattern = self.patterns[(rng.next() as usize >> 4) % self.patterns.len()];
            let transform = self
                .transforms
                .get(self.transform_ids[(rng.next() as usize >> 3) % self.transform_ids.len()]);

            let x = (rng.next() % 1900) as f32;
            let y = (rng.next() % 1900) as f32;
            let size = 8.0 + (rng.next() % 180) as f32;

            match i % RENDERERS {
                0 => {
                    let rect = SurfaceRect {
                        min: point(x, y),
                        max: point(x + size, y + size),
                    };
                    let aa = if rng.next() & 1 == 0 {
                        Sides::NONE
                    } else {
                        Sides::ALL
                    };
                    self.rectangles.fill_rect(ctx, &rect, aa, pattern);
                }
                1 => {
                    self.meshes
                        .fill_path(ctx, transform, self.path.clone(), pattern);
                }
                2 => {
                    self.wpf
                        .fill_path(ctx, transform, self.path.clone(), pattern);
                }
                3 => {
                    self.template
                        .fill_path(ctx, transform, self.path.clone(), pattern);
                }
                4 => {
                    self.tiling
                        .fill_path(ctx, transform, self.path.clone(), pattern);
                }
                _ => unreachable!(),
            }
        }
    }
}

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

fn parse_options() -> Options {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        let value = |args: &mut std::iter::Skip<std::env::Args>| {
            args.next().unwrap_or_else(|| {
                eprintln!("Expected a value after {arg:?}");
                std::process::exit(1);
            })
        };

        match arg.as_str() {
            "--items" => options.items = parse_num(&value(&mut args)),
            "--frames" => options.frames = parse_num(&value(&mut args)),
            "--warmup" => options.warmup = parse_num(&value(&mut args)),
            "-h" | "--help" => {
                println!("Usage: batching_bench [--items N] [--frames N] [--warmup N]");
                std::process::exit(0);
            }
            _ => {
                eprintln!("Unknown argument {arg:?}");
                eprintln!("Usage: batching_bench [--items N] [--frames N] [--warmup N]");
                std::process::exit(1);
            }
        }
    }

    options.items = options.items.max(1);
    options.frames = options.frames.max(1);

    options
}

fn parse_num<T: FromStr>(value: &str) -> T {
    value.parse().unwrap_or_else(|_| {
        eprintln!("Invalid number {value:?}");
        std::process::exit(1);
    })
}
