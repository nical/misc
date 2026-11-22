#![allow(unused)]

use core::gpu::{gpu_buffer, GpuBufferAddress};
use core::instance::{Frame, Instance, RenderStats};
use core::lyon::algorithms::{offset, stroke};
use core::lyon::geom::{Angle, Box2D};
use core::lyon::path::traits::PathBuilder;
use core::lyon::path::PathEvent;
use core::nine_patch::{LocalNinePatch, SurfaceNinePatch};
use core::path::Path;
use core::pattern::BuiltPattern;
use core::render_pass::RenderPassContext;
use core::render_task::RenderTask;
use core::resources::{Allocation, GpuResource};
use core::shading::BlendMode;
use core::shape::*;
use core::transform::{Transform, TransformId};
use core::units::{
    point, vector, LocalRect, LocalToSurfaceTransform, LocalTransform, SurfaceIntPoint,
    SurfaceIntRect, SurfaceIntSize, SurfaceIntVector, SurfaceRect, SurfaceSpace,
};
use core::wgpu::util::DeviceExt;
use core::{BindingResolver, Color};
use core::{BindingsId, BindingsNamespace, RenderPassConfig, SurfaceKind};
use core::{Renderer, Sides, Vector};
use debug_overlay::wgpu::{Renderer as OverlayRenderer, RendererOptions as OverlayOptions};
use debug_overlay::{Column, Counters, Graphs, Orientation, Overlay, Table};
use pattern_corner::RoundedCornerRenderer;
use render_stack::{ExternalTarget, LoadOp, RenderStack, StackLevelParams};
use std::collections::VecDeque;
use std::mem::MaybeUninit;
//use core::lyon::path::traits::PathBuilder;
use rectangles::{RectangleRenderer, Rectangles};
use compute_fill::{ComputeFill, ComputeFillRenderer};
//use stats::{StatsRenderer, StatsRendererOptions, Overlay};
//use stats::views::{Column, Counter, Layout, Style};
use bands::{Bands, BandsOptions, BandsRenderer};
use msaa_stroke::{MsaaStroke, MsaaStrokeRenderer};
use slug::{Slug, SlugRenderer};
use std::sync::Arc;
use std::time::{Duration, Instant};
use stencil::{StencilAndCover, StencilAndCoverRenderer};
use tess::{MeshRenderer, Tessellation};
use tiling::{AaMode, Occlusion, TileRenderer, Tiling, TilingOptions};
use vger::{Vger, VgerRenderer};
use winit::dpi::PhysicalSize;
use wpf::{Wpf, WpfMeshRenderer};
//use tiling::*;

use pattern_checkerboard::{Checkerboard, CheckerboardRenderer};
use pattern_color::SolidColorRenderer;
use pattern_gradients::{
    ConicGradientDescriptor, ExtendMode, GradientRenderer, GradientStop, LinearGradientDescriptor,
    RadialGradientDescriptor,
};
use pattern_texture::TextureRenderer;

use core::transfer::Transfer;

use futures::executor::block_on;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use core::wgpu;

mod load_svg;
use load_svg::*;

const TILING: usize = 0;
const STENCIL: usize = 1;
const TESS: usize = 2;
const WPF: usize = 3;
const SLUG: usize = 4;
const VGER: usize = 5;
const BANDS: usize = 6;
const FILL_RENDERER_STRINGS: &[&str] = &[
    "tiling",
    "stencil-and-cover",
    "tessellation",
    "wpf",
    "slug",
    "vger",
    "bands",
];

const STROKE_TO_FILL: usize = 0;
const INSTANCED: usize = 1;
const STROKE_RENDERER_STRINGS: &[&str] = &["stroke-to-fill", "instanced"];

const NUM_SCENES: u32 = 2;

struct Renderers {
    tiling: TileRenderer,
    stencil: StencilAndCoverRenderer,
    meshes: MeshRenderer,
    wpf: WpfMeshRenderer,
    rectangles: RectangleRenderer,
    msaa_strokes: MsaaStrokeRenderer,
    slug: SlugRenderer,
    vger: VgerRenderer,
    bands: BandsRenderer,
    /// None if the device can't write to the color format from compute shaders.
    compute_fill: Option<ComputeFillRenderer>,
}

impl Renderers {
    fn begin_frame(&mut self) {
        self.tiling.begin_frame();
        self.stencil.begin_frame();
        self.meshes.begin_frame();
        self.wpf.begin_frame();
        self.rectangles.begin_frame();
        self.msaa_strokes.begin_frame();
        self.slug.begin_frame();
        self.vger.begin_frame();
        self.bands.begin_frame();
        if let Some(compute_fill) = &mut self.compute_fill {
            compute_fill.begin_frame();
        }
    }

    fn fill(&mut self, idx: usize) -> &mut dyn FillPath {
        [
            &mut self.tiling as &mut dyn FillPath,
            &mut self.stencil as &mut dyn FillPath,
            &mut self.meshes as &mut dyn FillPath,
            &mut self.wpf as &mut dyn FillPath,
            &mut self.slug as &mut dyn FillPath,
            &mut self.vger as &mut dyn FillPath,
            &mut self.bands as &mut dyn FillPath,
        ][idx]
    }
}

enum AppState {
    Initializing,
    Running(App),
    Closing,
}

struct App {
    window: Arc<Window>,
    view: Demo,

    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_desc: wgpu::SurfaceConfiguration,

    instance: Instance,
    render_namespace: BindingsNamespace,

    renderers: Renderers,
    patterns: Patterns,

    overlay: Overlay,
    stats_renderer: OverlayRenderer,
    counters: Counters,
    wgpu_counters: counters::wgpu::Ids,
    renderer_counters: counters::render::Ids,
    paths: Vec<(Arc<Path>, Option<SvgPattern>, Option<Stroke>)>,
    png_out: Option<String>,

    asap: bool,
    /// Benchmarking aid, see `GpuLoad`.
    gpu_load: Option<GpuLoad>,
    z_buffer: Option<bool>,
}

impl ApplicationHandler for AppState {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let win_attrs = Window::default_attributes().with_maximized(true);
        let window = Arc::new(event_loop.create_window(win_attrs).unwrap());

        match self {
            AppState::Initializing => {
                if let Some(app) = App::init(window) {
                    *self = AppState::Running(app);
                    return;
                }
            }
            _ => {
                // TODO
            }
        }

        event_loop.exit();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let this = match self {
            AppState::Running(this) => this,
            _ => {
                event_loop.exit();
                return;
            }
        };

        this.update_inputs(event_loop, id, event);

        if this.view.render {
            if this.render() {
                // PNG was saved, exit.
                event_loop.exit();
            }
        }

        if event_loop.exiting() {
            *self = AppState::Closing;
        }
    }
}

impl App {
    fn init(window: Arc<Window>) -> Option<Self> {
        env_logger::init();

        let args: Vec<String> = std::env::args().collect();

        let mut tolerance = 0.25;

        let trace = wgpu::Trace::Off;
        let mut force_gl = false;
        let mut force_vk = false;
        let mut force_d3d12 = false;
        let mut asap = false;
        let mut read_tolerance = false;
        let mut read_fill = false;
        let mut read_shader_name = false;
        let mut read_png_out = false;
        let mut tiling_aa = tiling::AaMode::AreaCoverage;
        let mut bands_aa = bands::AaMode::AreaCoverage;
        let mut read_occlusion = false;
        let mut parallel = false;
        let mut z_buffer = None;
        let mut cpu_occlusion = None;
        let mut fill_renderer = 0;
        let mut print_shader = None;
        let mut png_out = None;
        let mut png_size = None;
        let mut read_size = false;
        let mut gpu_profiling_enabled = false;
        let mut overlay_enabled = false;
        let mut read_compute_tiling = false;
        let mut compute_tiling = None;
        for arg in &args {
            if read_compute_tiling {
                // reserved[+indopaque|+noindopaque|+indopaque<P>][+cpulargesort|+gsort|+gsort<N>]
                //
                // Starts from the default options. `+indopaque<P>` sets
                // `indirect_opaque_min_paths` (`+indopaque`: every frame,
                // `+noindopaque`: never). `+gsort<N>` sends the paths with
                // more than N events to the global GPU sort (`+gsort`: the
                // paths too large for the per-workgroup sort, 1024 events),
                // `+cpulargesort` (default) sorts these on the CPU.
                let parts: Vec<&str> = arg.split('+').collect();
                if parts[0] != "reserved" && parts[0] != "default" {
                    panic!("--compute-tiling: unknown mode {:?}, expected \"reserved\"", parts[0]);
                }
                let mut options = tiling::ComputeTilingOptions::default();
                let number = |part: &str, prefix: &str| part
                    .strip_prefix(prefix)
                    .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
                    .map(|v| v.parse::<u32>().expect("--compute-tiling: invalid number"));
                for &part in &parts[1..] {
                    match part {
                        "indopaque" => options.indirect_opaque_min_paths = 0,
                        "noindopaque" => options.indirect_opaque_min_paths = u32::MAX,
                        "cpulargesort" => options.global_sort_above = u32::MAX,
                        "gsort" => options.global_sort_above = 1024,
                        _ => {
                            if let Some(paths) = number(part, "indopaque") {
                                options.indirect_opaque_min_paths = paths;
                            } else if let Some(events) = number(part, "gsort") {
                                options.global_sort_above = events;
                            } else {
                                panic!("--compute-tiling: unknown flag {:?}", part);
                            }
                        }
                    }
                }
                compute_tiling = Some(options);
            }
            if read_tolerance {
                tolerance = arg.parse::<f32>().unwrap();
                println!("tolerance: {}", tolerance);
            }
            if read_fill {
                let mut index = None;
                for (idx, name) in FILL_RENDERER_STRINGS.iter().enumerate() {
                    if name.starts_with(arg.as_str()) {
                        index = Some(idx);
                        break;
                    }
                }

                fill_renderer = index
                    .unwrap_or_else(|| arg.parse::<usize>().unwrap() % FILL_RENDERER_STRINGS.len())
            }
            if read_occlusion {
                cpu_occlusion = Some(arg.contains("cpu") || arg.contains("all"));
                z_buffer =
                    Some(arg.contains("gpu") || arg.contains("all") || arg.contains("z-buffer"));
            }
            if read_shader_name {
                print_shader = Some(arg.to_string());
            }
            if read_png_out {
                png_out = Some(arg.to_string());
            }
            if read_size {
                let parts: Vec<&str> = arg.split('x').collect();
                if parts.len() == 2 {
                    let w = parts[0]
                        .parse::<u32>()
                        .expect("Invalid width in --size WxH");
                    let h = parts[1]
                        .parse::<u32>()
                        .expect("Invalid height in --size WxH");
                    png_size = Some((w, h));
                } else {
                    panic!("--size expects WxH format, e.g. --size 800x600");
                }
            }
            if arg == "--x11" {
                // This used to get this demo to work in renderdoc (with the gl backend) but now
                // it runs into new issues.
                std::env::set_var("WINIT_UNIX_BACKEND", "x11");
            }
            //if arg == "--trace" {
            //    trace = wgpu::Trace::On(std::path::Path::new("./trace"));
            //}
            if (arg == "--ssaa") || (arg == "--ssaa4") {
                tiling_aa = tiling::AaMode::Ssaa4;
                bands_aa = bands::AaMode::Ssaa4;
            }

            if arg == "--ssaa8" {
                tiling_aa = tiling::AaMode::Ssaa8;
                bands_aa = bands::AaMode::Ssaa4;
            }
            force_gl |= arg == "--gl";
            force_vk |= arg == "--vulkan";
            force_d3d12 |= arg == "--d3d12";
            asap |= arg == "--asap";
            read_tolerance = arg == "--tolerance";
            read_fill = arg == "--fill";
            read_shader_name = arg == "--print-shader";
            read_occlusion = arg == "--occlusion";
            read_png_out = arg == "--png";
            read_size = arg == "--size";
            read_compute_tiling = arg == "--compute-tiling";
            parallel |= arg == "--parallel";
            gpu_profiling_enabled |= arg == "--gpu-profiling";
            overlay_enabled |= arg == "--overlay";
        }

        let scale_factor = 2.0;

        let window_size = if let Some((w, h)) = png_size {
            PhysicalSize::new(w, h)
        } else {
            window.inner_size()
        };

        let backends = if force_gl {
            wgpu::Backends::GL
        } else if force_vk {
            wgpu::Backends::VULKAN
        } else if force_d3d12 {
            wgpu::Backends::DX12
        } else {
            wgpu::Backends::all()
        };
        // create an instance
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::default()
        });

        // create an surface
        let surface = instance.create_surface(window.clone()).unwrap();

        // create an adapter
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .unwrap();
        if print_shader.is_none() {
            println!("{:#?}", adapter.get_info());
        }
        let mut required_features = wgpu::Features::default();
        if gpu_profiling_enabled {
            required_features.features_wgpu |= wgpu::FeaturesWGPU::TIMESTAMP_QUERY_INSIDE_PASSES;
            required_features.features_webgpu |= wgpu::FeaturesWebGPU::TIMESTAMP_QUERY;
        }
        // The default color format is bgra8unorm, which needs a feature to be
        // used as a storage texture by the compute_fill renderer.
        let bgra8_storage = wgpu::FeaturesWebGPU::BGRA8UNORM_STORAGE;
        let compute_fill_supported = adapter.features().features_webgpu.contains(bgra8_storage);
        if compute_fill_supported {
            required_features.features_webgpu |= bgra8_storage;
        }
        // The compute tiling sorts the events with subgroup operations.
        if adapter.features().features_wgpu.contains(wgpu::FeaturesWGPU::SUBGROUP) {
            required_features.features_wgpu |= wgpu::FeaturesWGPU::SUBGROUP;
        } else if compute_tiling.is_some() {
            eprintln!("--compute-tiling requires subgroup support, which the adapter lacks. Using CPU tiling.");
            compute_tiling = None;
        }
        // The compute tiling's indirect opaque draws start at a slot computed
        // on the GPU.
        let first_instance = wgpu::FeaturesWebGPU::INDIRECT_FIRST_INSTANCE;
        if adapter.features().features_webgpu.contains(first_instance) {
            required_features.features_webgpu |= first_instance;
        }
        // create a device and a queue
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace,
        }))
        .unwrap();

        let (_, paths) = if args.len() > 1 && !args[1].starts_with('-') {
            load_svg(&args[1], scale_factor)
        } else {
            let mut builder = core::path::Path::builder();
            builder.begin(point(0.0, 0.0));
            builder.line_to(point(50.0, 400.0));
            builder.line_to(point(450.0, 450.0));
            builder.line_to(point(400.0, 50.0));
            builder.end(true);

            (
                Box2D { min: point(0.0, 0.0), max: point(500.0, 500.0), },
                vec![(
                    Arc::new(builder.build()),
                    Some(SvgPattern::Color(Color { r: 50, g: 200, b: 100, a: 255, })),
                    None,
                )],
            )
        };

        //tiler_config.view_box = view_box;

        let mut instance = Instance::new(&device, &queue, 0, gpu_profiling_enabled);

        let patterns = Patterns {
            colors: SolidColorRenderer::register(&mut instance.shaders),
            gradients: GradientRenderer::register(&mut instance.shaders),
            checkerboards: CheckerboardRenderer::register(&mut instance.shaders),
            textures: TextureRenderer::register(&device, &mut instance.shaders),
            rounded_corner: RoundedCornerRenderer::register(&device, &mut instance.shaders),
        };

        let stats_renderer = OverlayRenderer::new(
            &device,
            &queue,
            &OverlayOptions {
                target_format: wgpu::TextureFormat::Bgra8Unorm,
                ..OverlayOptions::default()
            },
        );

        let overlay = Overlay::new();

        let mut counters = Counters::new(60);

        let wgpu_counters = counters::wgpu::register("wgpu", &mut counters);
        let renderer_counters = counters::render::register("renderer", &mut counters);

        counters.enable_history(renderer_counters.batching());
        counters.enable_history(renderer_counters.prepare());
        counters.enable_history(renderer_counters.render());
        if instance.gpu_profiling_enabled {
            counters.enable_history(renderer_counters.cpu_total());
            counters.enable_history(renderer_counters.gpu_total());
        }
        counters.enable_history(wgpu_counters.texture_memory());
        counters.enable_history(wgpu_counters.buffer_memory());
        counters.enable_history(wgpu_counters.memory_allocations());

        // TODO: support CPU-side occlusion in the parallel path
        let occlusion_mode = Occlusion {
            cpu: cpu_occlusion.unwrap_or(!parallel),
            gpu: z_buffer.unwrap_or(false),
        };

        let rectangles = Rectangles::new(&device, &mut instance.shaders);
        let tessellation = Tessellation::new(&device, &mut instance.shaders);
        let tiling = Tiling::new(
            &device,
            &mut instance.shaders,
            &TilingOptions {
                antialiasing: tiling_aa,
            },
        );
        let stencil_and_cover = StencilAndCover::new(
            &mut instance.resources.common,
            &tessellation,
            &device,
            &mut instance.shaders,
        );
        let wpf = Wpf::new(&device, &mut instance.shaders);
        let msaa_stroke = MsaaStroke::new(&device, &mut instance.shaders);
        let slug_factory = Slug::new(&device, &mut instance.shaders);
        let vger = Vger::new(&device, &mut instance.shaders);
        let bands = Bands::new(
            &device,
            &mut instance.shaders,
            &BandsOptions {
                antialiasing: bands_aa,
            },
        );

        let gpu_load = GpuLoad::from_env(&device);

        let mut renderers = Renderers {
            tiling: tiling.new_renderer(
                &device,
                &mut instance.shaders,
                0,
                &tiling::RendererOptions {
                    tolerance,
                    occlusion: occlusion_mode,
                    no_opaque_batches: !occlusion_mode.cpu && !occlusion_mode.gpu,
                    compute_tiling,
                },
            ),
            stencil: stencil_and_cover.new_renderer(1),
            meshes: tessellation.new_renderer(2),
            rectangles: rectangles.new_renderer(3),
            wpf: wpf.new_renderer(4),
            msaa_strokes: msaa_stroke.new_renderer(&device, 5),
            slug: slug_factory.new_renderer(6),
            vger: vger.new_renderer(&device, &instance.shaders, 7),
            bands: bands.new_renderer(&device, &instance.shaders, 8),
            compute_fill: compute_fill_supported.then(|| {
                ComputeFill::new(&device, instance.shaders.defaults.color_format()).new_renderer(9)
            }),
        };

        renderers.tiling.tolerance = tolerance;
        renderers.tiling.parallel = parallel;
        renderers.stencil.tolerance = tolerance;
        renderers.stencil.parallel = parallel;
        renderers.stencil.use_depth_buffer = occlusion_mode.gpu;
        renderers.meshes.tolerance = tolerance;
        renderers.msaa_strokes.tolerance = tolerance;

        //renderers.tiling.tiler.draw.max_edges_per_gpu_tile = max_edges_per_gpu_tile;

        if let Some(name) = print_shader {
            let pipeline = instance.shaders.find_geometry(&name).unwrap();
            let pattern = instance.shaders.find_pattern("pattern::solid_color");
            instance.shaders.print_pipeline_variant(pipeline, pattern);
            return None;
        }

        let scene_idx = 0;

        let surface_desc = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: wgpu::TextureFormat::Bgra8Unorm,
            width: window_size.width,
            height: window_size.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&device, &surface_desc);

        window.request_redraw();

        let view = Demo {
            zoom: 1.0,
            target_zoom: 1.0,
            pan: [0.0, 0.0],
            target_pan: [0.0, 0.0],
            window_size: SurfaceIntSize::new(window_size.width as i32, window_size.height as i32),
            wireframe: false,
            size_changed: true,
            render: true,
            fill_renderer,
            stroke_renderer: 0,
            msaa: MsaaMode::Auto,
            scene_idx,
            debug_overlay: overlay_enabled,
            debug_mode: 5,
        };

        let render_namespace = instance.create_bindings_namespace();

        update_title(&window, view.fill_renderer, view.stroke_renderer, view.msaa);

        Some(App {
            window,
            view,
            device,
            queue,
            surface,
            surface_desc,
            instance,
            render_namespace,
            renderers,
            patterns,
            overlay,
            stats_renderer,
            counters,
            wgpu_counters,
            renderer_counters,
            paths,
            png_out,
            asap,
            gpu_load,
            z_buffer,
        })
    }

    fn update_inputs(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let view = &mut self.view;
        let initial_scroll = view.pan;
        let initial_zoom = view.zoom;
        let mut redraw = false;
        match event {
            WindowEvent::RedrawRequested => {
                view.render = true;
            }
            WindowEvent::Destroyed | WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                view.window_size.width = size.width as i32;
                view.window_size.height = size.height as i32;
                view.size_changed = true;
                view.render = true;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                use winit::event::MouseScrollDelta::*;
                let (dx, dy) = match delta {
                    LineDelta(x, y) => (x * 20.0, -y * 20.0),
                    PixelDelta(v) => (-v.x as f32, -v.y as f32),
                };
                let dx = dx / view.target_zoom;
                let dy = dy / view.target_zoom;
                if dx != 0.0 || dy != 0.0 {
                    view.target_pan[0] -= dx;
                    view.target_pan[1] -= dy;
                    view.pan[0] -= dx;
                    view.pan[1] -= dy;
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key_code),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match key_code {
                KeyCode::Escape => event_loop.exit(),
                KeyCode::PageDown => view.target_zoom *= 0.8,
                KeyCode::PageUp => view.target_zoom *= 1.25,
                KeyCode::ArrowLeft => view.target_pan[0] += 50.0 / view.target_zoom,
                KeyCode::ArrowRight => view.target_pan[0] -= 50.0 / view.target_zoom,
                KeyCode::ArrowUp => view.target_pan[1] -= 50.0 / view.target_zoom,
                KeyCode::ArrowDown => view.target_pan[1] += 50.0 / view.target_zoom,
                KeyCode::KeyW => {
                    view.wireframe = !view.wireframe;
                }
                KeyCode::KeyK => {
                    view.scene_idx = (view.scene_idx + 1) % NUM_SCENES;
                    update_title(
                        &self.window,
                        view.fill_renderer,
                        view.stroke_renderer,
                        view.msaa,
                    );
                    redraw = true;
                }
                KeyCode::KeyJ => {
                    if view.scene_idx == 0 {
                        view.scene_idx = NUM_SCENES - 1;
                    } else {
                        view.scene_idx -= 1;
                    }
                    update_title(
                        &self.window,
                        view.fill_renderer,
                        view.stroke_renderer,
                        view.msaa,
                    );
                    redraw = true;
                }
                KeyCode::KeyF => {
                    view.fill_renderer = (view.fill_renderer + 1) % FILL_RENDERER_STRINGS.len();
                    update_title(
                        &self.window,
                        view.fill_renderer,
                        view.stroke_renderer,
                        view.msaa,
                    );
                    redraw = true;
                }
                KeyCode::KeyS => {
                    view.stroke_renderer =
                        (view.stroke_renderer + 1) % STROKE_RENDERER_STRINGS.len();
                    update_title(
                        &self.window,
                        view.fill_renderer,
                        view.stroke_renderer,
                        view.msaa,
                    );
                    redraw = true;
                }
                KeyCode::KeyM => {
                    view.msaa = match view.msaa {
                        MsaaMode::Auto => MsaaMode::Disabled,
                        MsaaMode::Disabled => MsaaMode::Enabled,
                        MsaaMode::Enabled => MsaaMode::Auto,
                    };
                    update_title(
                        &self.window,
                        view.fill_renderer,
                        view.stroke_renderer,
                        view.msaa,
                    );
                    redraw = true;
                }
                KeyCode::KeyO => {
                    view.debug_overlay = !view.debug_overlay;
                    redraw = true;
                }
                KeyCode::KeyD => {
                    view.debug_mode += 1;
                    redraw = true;
                }
                _key => {}
            },
            _evt => {}
        };

        if event_loop.exiting() {
            view.render = false;
            return;
        }

        view.zoom += (view.target_zoom - view.zoom) / 3.0;
        view.pan[0] = view.pan[0] + (view.target_pan[0] - view.pan[0]) / 3.0;
        view.pan[1] = view.pan[1] + (view.target_pan[1] - view.pan[1]) / 3.0;

        redraw |= view.pan != initial_scroll || view.zoom != initial_zoom;

        if redraw {
            self.window.request_redraw();
        }
    }

    fn render(&mut self) -> bool {
        let render_to_png = self.png_out.is_some();

        if self.view.size_changed && !render_to_png {
            self.view.size_changed = false;
            let physical = self.view.window_size;
            self.surface_desc.width = physical.width as u32;
            self.surface_desc.height = physical.height as u32;
            self.surface.configure(&self.device, &self.surface_desc);
        }

        if !self.view.render {
            return false;
        }
        self.view.render = false;

        let wgpu_frame;
        let frame_view;
        if !render_to_png {
            wgpu_frame = match self.surface.get_current_texture() {
                Ok(texture) => Some(texture),
                Err(e) => {
                    println!("Swap-chain error: {:?}", e);
                    return false;
                }
            };

            frame_view = Some(wgpu_frame.as_ref().unwrap().texture.create_view(
                &wgpu::TextureViewDescriptor {
                    format: Some(self.instance.shaders.defaults.color_format()),
                    ..Default::default()
                },
            ));
        } else {
            wgpu_frame = None;
            frame_view = None;
        }

        let size = SurfaceIntSize::new(self.view.window_size.width, self.view.window_size.height);

        let msaa_default = match self.view.msaa {
            MsaaMode::Disabled => false,
            _ => true,
        };
        let msaa_tiling = match self.view.msaa {
            MsaaMode::Enabled => true,
            _ => false,
        };

        let mut frame = self.instance.begin_frame();
        let mut stack = RenderStack::new(self.render_namespace, &[]);

        self.renderers.begin_frame();

        self.overlay.begin_frame();

        if self.view.debug_overlay && !render_to_png {
            self.overlay.style.min_group_width = 490;

            if self.instance.gpu_profiling_enabled {
                let mut selection = Vec::new();
                self.counters.select_counters(
                    [
                        self.renderer_counters.cpu_total(),
                        self.renderer_counters.gpu_total(),
                    ]
                    .iter()
                    .cloned(),
                    &mut selection,
                );

                self.overlay.draw_item(&Table {
                    columns: &[
                        Column::color(),
                        Column::name().with_unit().label("timings"),
                        Column::avg().label("Avg"),
                        Column::max().label("Max"),
                        Column::history_graph(),
                    ],
                    rows: &selection,
                    labels: true,
                });

                self.overlay.draw_item(&Graphs {
                    counters: &selection,
                    width: Some(120),
                    height: None,
                    reference_value: 8.0,
                    orientation: Orientation::Vertical,
                });

                self.overlay.end_group();
            }

            let mut selection = Vec::new();
            self.counters.select_counters(
                [
                    self.renderer_counters.batching(),
                    self.renderer_counters.prepare(),
                    self.renderer_counters.render(),
                ]
                .iter()
                .cloned(),
                &mut selection,
            );

            self.overlay.draw_item(&Table {
                columns: &[
                    Column::color(),
                    Column::name().with_unit().label("CPU timings"),
                    Column::avg().label("Avg"),
                    Column::max().label("Max"),
                    Column::history_graph(),
                ],
                rows: &selection,
                labels: true,
            });

            self.overlay.draw_item(&Graphs {
                counters: &selection,
                width: Some(120),
                height: None,
                reference_value: 8.0,
                orientation: Orientation::Vertical,
            });

            self.overlay.end_group();

            let fill_str = FILL_RENDERER_STRINGS[self.view.fill_renderer];
            let stroke_str = STROKE_RENDERER_STRINGS[self.view.stroke_renderer];
            self.overlay
                .draw_item(&format!("Renderers: {fill_str}/{stroke_str}").as_str());
            self.overlay.end_group();

            self.overlay.style.min_group_width = 300;

            selection.clear();
            self.counters.select_counters(
                [
                    self.renderer_counters.render_passes(),
                    self.renderer_counters.draw_calls(),
                    self.renderer_counters.uploads(),
                    self.renderer_counters.staging_buffers(),
                    self.renderer_counters.copy_ops(),
                ]
                .iter()
                .cloned(),
                &mut selection,
            );

            self.overlay.draw_item(&Table {
                columns: &[
                    Column::name().with_unit(),
                    Column::avg().label("Avg"),
                    Column::max().label("Max"),
                ],
                rows: &selection,
                labels: true,
            });

            self.overlay.push_column();

            selection.clear();
            self.counters
                .select_counters(self.wgpu_counters.all(), &mut selection);

            self.overlay.draw_item(&Table {
                columns: &[
                    Column::name().with_unit().label("wgpu internals"),
                    Column::value(),
                    Column::history_graph(),
                ],
                rows: &selection,
                labels: true,
            });

            self.overlay.finish();
        }

        let record_start = Instant::now();

        let test_stuff = self.view.scene_idx == 1;

        let depth = self.z_buffer.unwrap_or(self.view.fill_renderer != TILING);
        let stencil = self.view.fill_renderer == STENCIL;
        let msaa = if self.view.fill_renderer == TILING || self.view.fill_renderer == WPF {
            msaa_tiling
        } else {
            msaa_default
        };
        let clear = !test_stuff;

        let root_config = RenderPassConfig {
            msaa,
            depth,
            stencil,
            attachments: [SurfaceKind::Color, SurfaceKind::None, SurfaceKind::None],
        };
        let root_load_op = if clear {
            LoadOp::Clear
        } else {
            LoadOp::DontCare
        };

        let mut f32_buffer = frame.f32_buffer.write();
        let root_task = if render_to_png {
            // Render into a temporary texture managed by the stack so that it
            // can be copied back to the CPU after the frame.
            stack.push(
                &mut f32_buffer,
                &StackLevelParams {
                    bounds: SurfaceIntRect::from_size(size),
                    kind: core::resources::TextureKind::color_attachment().with_copy_src(),
                    load_op: root_load_op,
                    msaa,
                    depth,
                    stencil,
                },
            );
            *stack.current_render_task().unwrap()
        } else {
            let target = ExternalTarget {
                binding: BindingsId::external(0),
                size,
                config: root_config,
            };
            let task = RenderTask::new(&mut f32_buffer, size, SurfaceIntVector::zero());
            stack.push_into(&target, task, root_load_op);
            task
        };
        std::mem::drop(f32_buffer);

        let tx = self.view.pan[0].round();
        let ty = self.view.pan[1].round();
        let hw = (size.width as f32) * 0.5;
        let hh = (size.height as f32) * 0.5;
        let transform = LocalTransform::translation(tx, ty)
            .then_translate(-vector(hw, hh))
            .then_scale(self.view.zoom, self.view.zoom)
            .then_translate(vector(hw, hh))
            .with_destination::<SurfaceSpace>();

        let transform = frame.transforms.add(&transform);

        paint_scene(
            &self.paths,
            self.view.fill_renderer,
            self.view.stroke_renderer,
            test_stuff,
            &mut stack,
            &mut frame,
            &mut self.instance,
            &mut self.renderers,
            &mut self.patterns,
            transform,
        );

        if self.renderers.tiling.uses_compute_tiling() {
            // The compute tiling feeds the tiling batches of every render pass.
            // Pushing its compute level after everything else has been recorded
            // puts it at the top of the stack, so it runs first.
            let mut compute_ctx = stack.push_compute();
            self.renderers.tiling.add_compute_tiling(&mut compute_ctx);
            stack.pop_compute().unwrap();
        }

        let root_binding = stack.pop().unwrap().binding;
        let readback_binding = render_to_png.then_some((root_binding, root_task.target_rect));

        let frame_build_start = Instant::now();
        let record_time = frame_build_start - record_start;

        if !render_to_png {
            // TODO
            self.stats_renderer.update(
                &self.overlay.geometry,
                (size.width as u32, size.height as u32),
                1.0,
                &self.device,
                &self.queue,
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        if let Some(load) = &self.gpu_load {
            let profiler = self.instance.gpu_profiling_enabled.then_some(&self.instance.gpu_profiler);
            load.encode(&mut encoder, profiler);
        }

        let renderers = &mut [
            &mut self.renderers.tiling as &mut dyn Renderer,
            &mut self.renderers.stencil,
            &mut self.renderers.meshes,
            &mut self.renderers.rectangles,
            &mut self.renderers.wpf,
            &mut self.renderers.msaa_strokes,
            &mut self.renderers.slug,
            &mut self.renderers.vger,
            &mut self.renderers.bands,
            // Must stay last: it is absent when unsupported.
        ];
        let mut renderers: Vec<&mut dyn Renderer> = renderers.into_iter().map(|r| &mut **r).collect();
        if let Some(compute_fill) = &mut self.renderers.compute_fill {
            renderers.push(compute_fill);
        }
        let renderers = &mut renderers[..];

        stack.finish(&mut frame.passes, &mut frame.resources);

        // Set up the readback transfer for PNG output.
        let readback_receiver = if let Some((binding, rect)) = readback_binding {
            let (sender, receiver) = std::sync::mpsc::channel();
            frame.passes.push_transfer(Transfer::ReadbackTexture {
                src: binding,
                rect: Some(rect),
                callback: Some(Box::new(move |result| {
                    let readback = result.unwrap();
                    let mut data = Vec::with_capacity(
                        readback.unpadded_bytes_per_row as usize * readback.size.height as usize
                    );
                    for row in readback.rows() {
                        data.extend_from_slice(row);
                    }
                    sender.send((
                        data,
                        readback.size.width as u32,
                        readback.size.height as u32,
                    )).unwrap();
                })),
            });
            Some(receiver)
        } else {
            None
        };

        let external_attachments: &[Option<&wgpu::TextureView>] = if render_to_png {
            &[]
        } else {
            &[frame_view.as_ref()]
        };
        let stats =
            self.instance
                .render_frame(frame, &[], external_attachments, &mut encoder, renderers);

        if let Some(load) = &self.gpu_load {
            let profiler = self.instance.gpu_profiling_enabled.then_some(&self.instance.gpu_profiler);
            load.encode_end(&mut encoder, profiler);
        }
        self.instance.resolve_gpu_queries(&mut encoder);

        if self.view.debug_overlay && !render_to_png {
            let fv = frame_view.as_ref().unwrap();
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Debug overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: fv,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.stats_renderer.render(&mut render_pass);
        }

        self.queue.submit(Some(encoder.finish()));

        if let Some(receiver) = readback_receiver {
            // end_frame issues the buffer.map_async for pending readbacks.
            self.instance.end_frame();

            // Wait for the readback to complete and save to PNG.
            let (data, width, height) = loop {
                match receiver.try_recv() {
                    Ok(result) => break result,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        self.device
                            .poll(wgpu::PollType::Wait {
                                timeout: Some(Duration::from_millis(100)),
                                submission_index: None,
                            })
                            .unwrap();
                    }
                    Err(e) => panic!("Readback failed: {:?}", e),
                }
            };

            let png_path = self.png_out.as_ref().unwrap();
            save_png(png_path, &data, width, height);
            println!("Saved {width}x{height} PNG to {png_path}");

            return true;
        }

        self.window.pre_present_notify();
        wgpu_frame.unwrap().present();

        self.instance.end_frame();

        fn ms(duration: Duration) -> f32 {
            (duration.as_micros() as f64 / 1000.0) as f32
        }

        let rec_t = ms(record_time);
        let fbt = stats.prepare_time_ms;
        let rt = stats.upload_time_ms + stats.render_time_ms;
        let pt = 0.0;
        self.counters.set(self.renderer_counters.batching(), rec_t);
        self.counters.set(self.renderer_counters.prepare(), fbt);
        self.counters.set(self.renderer_counters.render(), rt);
        self.counters.set(self.renderer_counters.present(), pt);
        self.counters.set(self.renderer_counters.cpu_total(), rec_t + fbt + rt);
        self.counters.set(self.renderer_counters.gpu_total(), self.instance.previous_gpu_time);
        self.counters.set(self.renderer_counters.render_passes(), stats.render_passes as f32);
        self.counters.set(self.renderer_counters.draw_calls(), stats.draw_calls as f32);
        self.counters.set(self.renderer_counters.uploads(), stats.uploads.bytes as f32 / 1000.0, );
        self.counters.set(self.renderer_counters.copy_ops(), stats.uploads.copy_ops as f32, );
        self.counters.set(self.renderer_counters.staging_buffers(), stats.staging_buffers as f32, );

        let wgpu_counters = self.device.get_internal_counters();
        debug_overlay::update_wgpu_internal_counters(
            &mut self.counters,
            self.wgpu_counters,
            &wgpu_counters,
        );

        self.counters.update();

        if self.asap {
            self.window.request_redraw();
        }

        self.device.poll(wgpu::PollType::Poll).unwrap();

        false
    }
}

fn save_png(path: &str, data: &[u8], width: u32, height: u32) {
    use std::io::BufWriter;

    let file = std::fs::File::create(path).expect("Failed to create PNG file");
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    // The render target format is Bgra8Unorm, so we need to swizzle B and R.
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder.write_header().unwrap();

    // Swizzle BGRA -> RGBA
    let mut rgba = Vec::with_capacity(data.len());
    for pixel in data.chunks(4) {
        rgba.push(pixel[2]); // R (was B)
        rgba.push(pixel[1]); // G
        rgba.push(pixel[0]); // B (was R)
        rgba.push(pixel[3]); // A
    }
    png_writer.write_image_data(&rgba).unwrap();
}

fn main() {
    color_backtrace::install();
    profiling::register_thread!("Main");

    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = AppState::Initializing;
    event_loop.run_app(&mut app).unwrap();
}

fn paint_scene(
    paths: &[(Arc<Path>, Option<SvgPattern>, Option<load_svg::Stroke>)],
    fill_renderer: usize,
    stroke_renderer: usize,
    testing: bool,
    stack: &mut RenderStack,
    frame: &mut Frame,
    _instance: &mut Instance,
    renderers: &mut Renderers,
    patterns: &mut Patterns,
    view_transform: TransformId,
) {
    let mut f32_buffer = frame.f32_buffer.write();
    if testing {
        let gradient = patterns.gradients.add_linear(
            &mut f32_buffer,
            &LinearGradientDescriptor {
                from: point(100.0, 100.0),
                to: point(100.0, 1500.0),
                extend_mode: ExtendMode::Clamp,
                stops: &[
                    GradientStop {
                        color: Color { r: 10, g: 50, b: 250, a: 255, }.to_colorf(),
                        offset: 0.0,
                    },
                    GradientStop {
                        color: Color { r: 50, g: 0, b: 50, a: 255, }.to_colorf(),
                        offset: 1.0,
                    },
                ],
            }
            .transformed(&frame.transforms.identity().matrix().to_untyped()),
        );

        let mut ctx = stack.render_ctx().unwrap();
        renderers
            .tiling
            .fill_surface(&mut ctx, &frame.transforms.identity(), gradient);
    }

    // Doing a minimal amount of work to de-duplicate patterns avoids
    // uploading 50k patterns in paris-30k.svg.
    let mut color_cache: Cache<Color, BuiltPattern, 4> = Cache::new();
    let mut stroker = stroke::Stroker::new();

    let mut ctx = stack.render_ctx().unwrap();

    let transform = frame.transforms.get(view_transform);
    for (path, fill, stroke) in paths {
        if let Some(fill) = fill {
            let pattern = match fill {
                &SvgPattern::Color(color) => *color_cache.get(color, || patterns.colors.add(color)),
                SvgPattern::LinearGradient { stops, from, to } => patterns.gradients.add_linear(
                    &mut f32_buffer,
                    &LinearGradientDescriptor {
                        stops: &stops,
                        extend_mode: ExtendMode::Clamp,
                        from: *from,
                        to: *to,
                    }
                    .transformed(&transform.matrix().to_untyped()),
                ),
            };

            let path = FilledPath::new(path.clone());
            renderers
                .fill(fill_renderer)
                .fill_path(&mut ctx, transform, path, pattern);
        }

        if let Some(stroke) = stroke {
            let scale = transform.matrix().m11;
            // We adjust the stroke width so that is is at least one pixel
            // once projected. To compensate for that, gradually fade out
            // smaller strokes using opacity.
            let width = f32::max(stroke.line_width, 1.0 / scale);
            let alpha_adjust = f32::min(stroke.line_width * scale, 1.0);

            let pattern = match &stroke.pattern {
                SvgPattern::Color(color) => {
                    let mut color = *color;
                    if alpha_adjust < 0.9961 {
                        color.a = (color.a as f32 * alpha_adjust) as u8;
                    }
                    if color.a == 0 {
                        continue;
                    }
                    *color_cache.get(color, || patterns.colors.add(color))
                }
                SvgPattern::LinearGradient { stops, from, to } => {
                    let mut adjusted_stops = Vec::new();
                    if alpha_adjust < 0.9961 {
                        adjusted_stops.reserve(stops.len());
                        let mut max_a = 0.0f32;
                        for stop in stops {
                            let mut color = stop.color;
                            color.a = color.a * alpha_adjust;
                            max_a = max_a.max(color.a);
                            adjusted_stops.push(GradientStop {
                                color,
                                offset: stop.offset,
                            });
                        }
                        if max_a < 1.0 / 255.0 {
                            continue;
                        }
                    }

                    let stops = if adjusted_stops.len() > 0 {
                        adjusted_stops.as_slice()
                    } else {
                        stops.as_slice()
                    };

                    patterns.gradients.add_linear(
                        &mut f32_buffer,
                        &LinearGradientDescriptor {
                            stops,
                            extend_mode: ExtendMode::Clamp,
                            from: *from,
                            to: *to,
                        }
                        .transformed(&transform.matrix().to_untyped()),
                    )
                }
            };

            match stroke_renderer {
                crate::INSTANCED => {
                    renderers.msaa_strokes.stroke_path(
                        &mut ctx,
                        transform,
                        path.clone(),
                        pattern,
                        width,
                    );
                }
                crate::STROKE_TO_FILL => {
                    let w = width * 0.5;
                    let mut stroked_path = Path::builder();
                    stroker.stroke_to_fill(
                        path.iter(),
                        &stroke::StrokeToFillOptions::new(width)
                            .with_tolerance(0.25 / scale)
                            .with_miter_limit(stroke.miter_limit)
                            .with_line_join(stroke.line_join)
                            .with_line_cap(stroke.line_cap),
                        &mut stroked_path,
                    );

                    let stroked_path = stroked_path.build();
                    let path = FilledPath::new(Arc::new(stroked_path));
                    renderers
                        .fill(fill_renderer)
                        .fill_path(&mut ctx, transform, path, pattern);
                }
                _ => {
                    unimplemented!();
                }
            }
        }
    }

    if testing {
        let tx2 = frame.transforms.get_mut(frame.transforms.root_id());
        let transform_handle = tx2.request_gpu_handle(&mut f32_buffer);

        let mut many_stops = Vec::with_capacity(128);
        let step = 0.8 / 128.0;
        let mut offset = 0.1;
        many_stops.push(GradientStop {
            color: Color { r: 100, g: 10, b: 10, a: 255, }.to_colorf(),
            offset,
        });
        for i in 0..63 {
            many_stops.push(GradientStop {
                color: Color { r: 20, g: 0, b: 0, a: 255, }.to_colorf(),
                offset,
            });
            offset += step;
            many_stops.push(GradientStop {
                color: Color { r: 200, g: 200, b: 255, a: 255, }.to_colorf(),
                offset,
            });
            offset += step;
        }
        many_stops.push(GradientStop {
            color: Color { r: 10, g: 10, b: 100, a: 255, }.to_colorf(),
            offset,
        });

        let gradient = patterns.gradients.add_radial(
            &mut f32_buffer,
            &RadialGradientDescriptor {
                stops: &many_stops,
                start_radius: 10.0,
                end_radius: 750.0,
                extend_mode: ExtendMode::Repeat,
                center: point(0.0, 0.0),
                //focal: Some(point(250.0, 800.0)),
                focal: None,
                scale: Vector::new(1.0, 1.0),
            },
        );
        use std::f32::consts::PI;
        let conic = patterns.gradients.add_conic(
            &mut f32_buffer,
            &ConicGradientDescriptor {
                stops: &[
                    GradientStop {
                        color: Color { r: 255, g: 255, b: 255, a: 255, }.to_colorf(),
                        offset: 0.1,
                    },
                    GradientStop {
                        color: Color { r: 0, g: 0, b: 0, a: 255, }.to_colorf(),
                        offset: 0.1,
                    },
                    GradientStop {
                        color: Color { r: 0, g: 0, b: 250, a: 255, }.to_colorf(),
                        offset: 0.5,
                    },
                    GradientStop {
                        color: Color { r: 255, g: 30, b: 100, a: 255, }.to_colorf(),
                        offset: 0.5,
                    },
                    GradientStop {
                        color: Color { r: 0, g: 160, b: 20, a: 255, }.to_colorf(),
                        offset: 0.9,
                    },
                ],
                start_angle: PI,
                end_angle: 2.0 * PI,
                extend_mode: ExtendMode::Repeat,
                center: point(250.0, 750.0),
                scale: Vector::new(1.0, 1.0),
            },
        );
        let linear = patterns.gradients.add_linear(
            &mut f32_buffer,
            &LinearGradientDescriptor {
                from: point(0.0, 700.0),
                to: point(0.0, 900.0),
                extend_mode: ExtendMode::Repeat,
                stops: &[
                    GradientStop {
                        color: Color { r: 255, g: 0, b: 0, a: 255, }.to_colorf(),
                        offset: 0.2,
                    },
                    GradientStop {
                        color: Color { r: 0, g: 255, b: 0, a: 255, }.to_colorf(),
                        offset: 0.4,
                    },
                    GradientStop {
                        color: Color { r: 0, g: 0, b: 255, a: 255, }.to_colorf(),
                        offset: 0.6,
                    },
                ],
            },
        );

        let atlas_kind = core::resources::TextureKind::color_attachment();
        let task1_bounds = SurfaceIntRect::from_origin_and_size(
            SurfaceIntPoint::new(-10, 0),
            SurfaceIntSize::new(150, 200),
        );

        let mut task_ctx1 = stack.push(
            &mut f32_buffer,
            &StackLevelParams {
                bounds: task1_bounds,
                kind: atlas_kind,
                load_op: LoadOp::Clear,
                msaa: false,
                depth: false,
                stencil: false,
            },
        );

        let rotated = frame
            .transforms
            .add(&LocalToSurfaceTransform::rotation(Angle::radians(0.2)));
        let r = frame.transforms.get_mut(rotated);

        let ninepatch = LocalNinePatch::new(
            LocalRect {
                min: point(20.0, 20.0),
                max: point(120.0, 195.0),
            },
            20.0,
            30.0,
            40.0,
            50.0,
        );

        ninepatch.for_each_segment(&mut |rect, side| {
            renderers.rectangles.fill_transformed_rect(
                &mut task_ctx1,
                r,
                &rect.inflate(-1.0, -1.0),
                side,
                gradient,
                &mut f32_buffer,
            );
        });
        let atlas_loc1 = stack.pop().unwrap();

        let bounds = SurfaceIntRect::from_origin_and_size(
            SurfaceIntPoint::new(300, 0),
            SurfaceIntSize::new(100, 100),
        );

        let task1_dst_rect =
            SurfaceRect::from_origin_and_size(point(50.0, 900.0), task1_bounds.size().to_f32());
        let img_src = patterns.textures.sample_rect(
            &mut f32_buffer,
            atlas_loc1.binding,
            atlas_loc1.gpu_address,
            &task1_dst_rect.cast_unit(),
            0.7,
            false,
        );

        let mut ctx = stack.render_ctx().unwrap();

        renderers.rectangles.fill_rect(
            &mut ctx,
            &task1_dst_rect,
            Sides::ALL,
            img_src,
        );

        let mut task_ctx2 = stack.push(
            &mut f32_buffer,
            &StackLevelParams {
                bounds,
                kind: atlas_kind,
                load_op: LoadOp::DontCare,
                msaa: false,
                depth: false,
                stencil: false,
            },
        );

        renderers.rectangles.fill_rect(
            &mut task_ctx2,
            &SurfaceRect {
                min: point(-10.0, -10.0),
                max: point(500.0, 500.0),
            },
            Sides::LEFT | Sides::RIGHT | Sides::ALL,
            gradient,
        );

        let atlas_loc2 = stack.pop().unwrap();

        if let Some(compute_fill) = &mut renderers.compute_fill {
            // Allocate a target in a pooled storage texture without drawing
            // into it. Its render pass is empty and doesn't clear, so it is
            // skipped and the content written by the compute pass is kept.
            stack.push(
                &mut f32_buffer,
                &StackLevelParams {
                    bounds: SurfaceIntRect::from_size(SurfaceIntSize::new(120, 80)),
                    kind: core::resources::TextureKind::color_attachment().with_storage(),
                    load_op: LoadOp::DontCare,
                    msaa: false,
                    depth: false,
                    stencil: false,
                },
            );
            let target_rect = stack.current_render_task().unwrap().target_rect;
            let target = stack.pop().unwrap();

            // The compute level is above the pooled level so it runs before
            // the current level samples the result.
            let mut compute_ctx = stack.push_compute();
            compute_fill.fill_rect(
                &mut compute_ctx,
                target.binding,
                target_rect,
                Color { r: 255, g: 140, b: 0, a: 255 },
            );
            stack.pop_compute().unwrap();

            let dst_rect = SurfaceRect::from_origin_and_size(
                point(400.0, 1000.0),
                target_rect.size().to_f32(),
            );
            let src = patterns.textures.sample_rect(
                &mut f32_buffer,
                target.binding,
                target.gpu_address,
                &dst_rect.cast_unit(),
                1.0,
                true,
            );
            renderers.rectangles.fill_rect(
                &mut stack.render_ctx().unwrap(),
                &dst_rect,
                Sides::ALL,
                src,
            );
        }

        let mut ctx = stack.render_ctx().unwrap();

        let img_bounds = SurfaceRect {
            min: point(260.0, 1000.0),
            max: point(360.0, 1100.0),
        };
        let img_src = patterns.textures.sample_rect(
            &mut f32_buffer,
            atlas_loc2.binding,
            atlas_loc2.gpu_address,
            &img_bounds.cast_unit(),
            0.5,
            false,
        );
        renderers.rectangles.fill_rect(
            &mut ctx,
            &img_bounds,
            Sides::ALL,
            img_src,
        );

        let stretched = frame
            .transforms
            .add(&LocalToSurfaceTransform::scale(1.0, 1.0));
        let stretched = frame.transforms.get_mut(stretched);
        let rect = LocalRect {
            min: point(810.0, 1000.0),
            max: point(1020.0, 1100.0),
        };
        let rounded_rect =
            patterns
                .rounded_corner
                .non_uniform(&mut f32_buffer, &rect, 20.0, 30.0, 40.0, 1350.0);

        renderers.rectangles.fill_transformed_rect(
            &mut ctx,
            stretched,
            &rect,
            Sides::ALL,
            rounded_rect,
            &mut f32_buffer,
        );

        let mut builder = core::path::Path::builder();
        builder.begin(point(600.0, 0.0));
        builder.line_to(point(650.0, 400.0));
        builder.line_to(point(1050.0, 450.0));
        builder.line_to(point(1000.0, 50.0));
        builder.end(true);

        let fill: FilledPath = builder.build().into();
        renderers.fill(fill_renderer).fill_path(
            &mut ctx,
            frame.transforms.identity(),
            fill, //.inverted(),
            patterns
                .checkerboards
                .add(
                    &mut f32_buffer,
                    &Checkerboard {
                        color0: Color { r: 10, g: 100, b: 250, a: 50, },
                        color1: Color { r: 255, g: 255, b: 255, a: 100, },
                        scale: 25.0,
                        offset: point(0.0, 0.0),
                    }
                    .transformed(&frame.transforms.identity().matrix().to_untyped()),
                )
                .with_blend_mode(BlendMode::Screen),
        );

        let mut p = Path::builder();

        p.begin(point(700.0, 100.0));
        p.quadratic_bezier_to(point(700.0, 330.0), point(900.0, 300.0));
        p.quadratic_bezier_to(point(700.0, 300.0), point(700.0, 500.0));
        p.end(false);

        let path_to_offset = p.build();

        let mut builder2 = core::path::Path::builder();
        {
            let o = frame.transforms.get(view_transform).matrix().m31 * 0.1;
            stroker.stroke_to_fill(
                path_to_offset.iter(),
                &stroke::StrokeToFillOptions::new(1.0)
                    .with_offsets(10.0, -10.0 - o)
                    .with_line_join(stroke::LineJoin::Round)
                    .with_line_cap(stroke::LineCap::TriangleInverted),
                &mut builder2,
            );
        }

        if false {
            let o = frame.transforms.get(view_transform).matrix().m31 * 0.1;
            let mut offsetter = offset::OffsetBuilder::new(
                &mut builder2,
                &offset::OffsetOptions::new(o)
                    .with_line_join(offset::LineJoin::Round)
                    .with_miter_limit(0.5)
                    .with_tolerance(0.25),
            );

            offsetter.begin(point(500.0, 500.0));
            offsetter.line_to(point(600.0, 500.0));
            offsetter.line_to(point(650.0, 400.0));
            offsetter.line_to(point(700.0, 500.0));
            offsetter.line_to(point(800.0, 500.0));
            offsetter.line_to(point(650.0, 600.0));
            offsetter.end(true);

            offsetter.begin(point(800.0, 500.0));
            offsetter.line_to(point(900.0, 500.0));
            offsetter.line_to(point(900.0, 600.0));
            offsetter.line_to(point(800.0, 600.0));
            offsetter.end(true);

            offsetter.begin(point(800.0, 700.0));
            offsetter.line_to(point(800.0, 800.0));
            offsetter.line_to(point(900.0, 800.0));
            offsetter.line_to(point(900.0, 700.0));
            offsetter.end(false);
        }

        //{
        //    msaa_stroker.stroke_path(
        //        ctx,
        //        path_to_offset.clone(),
        //        patterns.colors.add(Color { r: 100, g: 0, b: 0, a: 255 }),
        //        10.0
        //    );
        //}

        if false {
            let transform = frame.transforms.get(view_transform);
            let offset_path = builder2.build();
            renderers.tiling.fill_path(
                &mut ctx,
                transform,
                offset_path.clone(),
                patterns.colors.add(Color::RED),
            );

            renderers.meshes.stroke_path(
                &mut ctx,
                transform,
                offset_path.clone(),
                1.0,
                patterns.colors.add(Color {
                    r: 100,
                    g: 0,
                    b: 0,
                    a: 255,
                }),
            );
            renderers.meshes.stroke_path(
                &mut ctx,
                transform,
                path_to_offset.clone(),
                1.0,
                patterns.colors.add(Color::BLACK),
            );

            let mut b = Path::builder();
            b.begin(point(500.0, 500.0));
            b.line_to(point(600.0, 500.0));
            b.line_to(point(650.0, 400.0));
            b.line_to(point(700.0, 500.0));
            b.line_to(point(800.0, 500.0));
            b.line_to(point(650.0, 600.0));
            b.end(true);

            b.begin(point(110.0, 110.0));
            b.quadratic_bezier_to(point(200.0, 110.0), point(200.0, 200.0));
            b.quadratic_bezier_to(point(200.0, 300.0), point(110.0, 200.0));
            b.end(false);
            renderers.meshes.stroke_path(
                &mut ctx,
                transform,
                b.build(),
                1.0,
                patterns.colors.add(Color::BLACK),
            );

            let green = patterns.colors.add(Color::GREEN);
            let blue = patterns.colors.add(Color::BLUE);
            let white = patterns.colors.add(Color::WHITE);
            for evt in offset_path.as_slice() {
                match evt {
                    PathEvent::Begin { at } => {
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: at.cast_unit(),
                                radius: 3.0,
                                inverted: false,
                            },
                            green,
                        );
                    }
                    PathEvent::Line { to, .. } => {
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: to.cast_unit(),
                                radius: 3.0,
                                inverted: false,
                            },
                            green,
                        );
                    }
                    PathEvent::Quadratic { ctrl, to, .. } => {
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: ctrl.cast_unit(),
                                radius: 4.0,
                                inverted: false,
                            },
                            blue,
                        );
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: to.cast_unit(),
                                radius: 3.0,
                                inverted: false,
                            },
                            white,
                        );
                    }
                    PathEvent::Cubic { ctrl1, ctrl2, to, .. } => {
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: ctrl1.cast_unit(),
                                radius: 4.0,
                                inverted: false,
                            },
                            blue,
                        );
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: ctrl2.cast_unit(),
                                radius: 4.0,
                                inverted: false,
                            },
                            blue,
                        );
                        renderers.meshes.fill_circle(
                            &mut ctx,
                            transform,
                            Circle {
                                center: to.cast_unit(),
                                radius: 2.0,
                                inverted: false,
                            },
                            white,
                        );
                    }
                    _ => {}
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MsaaMode {
    Auto,
    Enabled,
    Disabled,
}

// Default scene has all values set to zero
#[derive(Copy, Clone, Debug)]
pub struct Demo {
    pub zoom: f32,
    pub target_zoom: f32,
    pub pan: [f32; 2],
    pub target_pan: [f32; 2],
    pub window_size: SurfaceIntSize,
    pub wireframe: bool,
    pub size_changed: bool,
    pub render: bool,
    pub fill_renderer: usize,
    pub stroke_renderer: usize,
    pub msaa: MsaaMode,
    pub scene_idx: u32,
    pub debug_overlay: bool,
    #[allow(unused)]
    pub debug_mode: u32,
}

fn update_title(window: &Window, fill_renderer: usize, stroke_renderer: usize, msaa: MsaaMode) {
    let title = format!(
        "Demo - fill: {}, stroke: {}, msaa: {msaa:?}",
        FILL_RENDERER_STRINGS[fill_renderer], STROKE_RENDERER_STRINGS[stroke_renderer],
    );
    window.set_title(&title);
}

struct Patterns {
    colors: SolidColorRenderer,
    gradients: GradientRenderer,
    checkerboards: CheckerboardRenderer,
    textures: TextureRenderer,
    rounded_corner: RoundedCornerRenderer,
}

struct SourceTexture {
    //width: u32,
    //height: u32,
    //format: wgpu::TextureFormat,
    //handle: wgpu::Texture,
    //view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

impl SourceTexture {
    fn from_data(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        desc: &wgpu::TextureDescriptor,
        data: &[u8],
    ) -> Self {
        let handle = device.create_texture_with_data(
            queue,
            desc,
            wgpu::util::TextureDataOrder::default(),
            data,
        );
        let view = handle.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("source texture"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        SourceTexture {
            //width: desc.size.width,
            //height: desc.size.height,
            //format: desc.format,
            //handle,
            //view: view,
            bind_group,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AttachmentId(u32);

fn create_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    w: u32,
    h: u32,
) -> SourceTexture {
    let mut img = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 255 / w) as u8;
            let g = (y * 255 / h) as u8;
            let b = if x % 50 == 0 || y % 50 == 0 { 255 } else { 0 };

            img.push(r);
            img.push(g);
            img.push(b);
            img.push(255);
        }
    }

    SourceTexture::from_data(
        device,
        queue,
        layout,
        &wgpu::TextureDescriptor {
            label: Some("image"),
            mip_level_count: 1,
            sample_count: 1,
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        &img,
    )
}

pub mod counters {
    debug_overlay::declare_counters!(render = {
        batching: float = "batching" with { unit: "ms", safe_range: Some(0.0..4.0), color: (100, 150, 200, 255) },
        prepare: float = "prepare"   with { unit: "ms", safe_range: Some(0.0..6.0), color: (200, 150, 100, 255) },
        render: float = "render"     with { unit: "ms", safe_range: Some(0.0..4.0), color: (50, 50, 200, 255) },
        present: float = "present"   with { unit: "ms", safe_range: Some(0.0..12.0), color: (200, 200, 30, 255) },
        cpu_total: float = "cpu time" with { unit: "ms", safe_range: Some(0.0..16.0), color: (50, 50, 200, 255) },
        gpu_total: float = "gpu time" with { unit: "ms", safe_range: Some(0.0..16.0), color: (200, 50, 50, 255) },
        draw_calls: int = "draw calls",
        render_passes: int = "render passes",
        staging_buffers: int = "staging buffers",
        staging_buffers_chunks: int = "staging buffer chunks",
        copy_ops: int = "copy ops",
        uploads: float = "uploads"   with { unit: "kb" }
    });

    pub use debug_overlay::wgpu_counters as wgpu;
}

pub struct Cache<K, T, const N: usize> {
    keys: [MaybeUninit<K>; N],
    items: [MaybeUninit<T>; N],
    cursor: usize,
    len: usize,
}

impl<K: PartialEq, T, const N: usize> Cache<K, T, N> {
    pub fn new() -> Self {
        Cache {
            keys: [const { MaybeUninit::uninit() }; N],
            items: [const { MaybeUninit::uninit() }; N],
            cursor: 0,
            len: 0,
        }
    }

    pub fn get<'l>(&'l mut self, key: K, or_else: impl FnOnce() -> T) -> &'l T {
        let mut idx = 0;
        for k in &self.keys[0..self.len] {
            if unsafe { k.assume_init_ref().eq(&key) } {
                break;
            }
            idx += 1;
        }

        if idx == self.len {
            if self.len < N {
                self.len += 1;
            }
            idx = self.cursor;
            self.keys[idx] = MaybeUninit::new(key);
            self.items[idx] = MaybeUninit::new(or_else());
            self.cursor = (self.cursor + 1) % N;
        }

        unsafe { self.items[idx].assume_init_ref() }
    }
}

impl<K, T, const N: usize> Drop for Cache<K, T, N> {
    fn drop(&mut self) {
        unsafe {
            for key in &mut self.keys[0..self.len] {
                key.assume_init_drop();
            }
            for item in &mut self.items[0..self.len] {
                item.assume_init_drop();
            }
        }
    }
}

#[test]
fn simple_cache() {
    //let mut cache = Cache::with_capacity(4);
    let mut cache: Cache<u32, u32, 4> = Cache::new();
    assert_eq!(*cache.get(0u32, || 0u32), 0);
    assert_eq!(*cache.get(1u32, || 1u32), 1);
    assert_eq!(*cache.get(2u32, || 2u32), 2);
    assert_eq!(*cache.get(3u32, || 3u32), 3);
    assert_eq!(*cache.get(4u32, || 4u32), 4);
    assert_eq!(*cache.get(5u32, || 5u32), 5);

    assert_eq!(*cache.get(4u32, || panic!()), 4);
    assert_eq!(*cache.get(5u32, || panic!()), 5);
    assert_eq!(*cache.get(2u32, || panic!()), 2);
    assert_eq!(*cache.get(3u32, || panic!()), 3);
}

pub trait FillPath {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    );
}

impl FillPath for TileRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, path, pattern);
    }
}

impl FillPath for StencilAndCoverRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, path, pattern);
    }
}

impl FillPath for MeshRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, path, pattern);
    }
}

impl FillPath for WpfMeshRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, path, pattern);
    }
}

impl FillPath for SlugRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, path, pattern);
    }
}

impl FillPath for VgerRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, &path, pattern);
    }
}

impl FillPath for BandsRenderer {
    fn fill_path(
        &mut self,
        ctx: &mut RenderPassContext,
        transform: &Transform,
        path: FilledPath,
        pattern: BuiltPattern,
    ) {
        self.fill_path(ctx, transform, &path, pattern);
    }
}

/// Benchmarking aid: an ALU-only compute dispatch at the start of each frame.
///
/// Enabled by setting `DEMO_GPU_LOAD` to a number of loop iterations. Keeping
/// the GPU busy prevents it from lowering its clocks when the frame rate is
/// limited by the CPU, which otherwise skews GPU timestamp comparisons.
///
/// `DEMO_GPU_MEM_LOAD` adds a memory-bound dispatch that reads and writes
/// that many MB. On integrated GPUs the memory clock is managed separately
/// from the shader clock, so the duration of this dispatch ("gpu mem load")
/// tracks the memory clock, and the one of the ALU dispatch ("gpu load")
/// tracks the shader clock.
///
/// `DEMO_GPU_QUAD_LOAD` adds a render pass at the end of the frame ("gpu quad
/// load") that draws that many instanced, blended 16x16 quads into a
/// 1920x1116 offscreen target. Its duration tracks a GPU state that the two
/// other gauges don't see, in which draws of many small instances (such as
/// the tiling renderer's mask draw) take about 1.4-2x longer. On the 680M,
/// 400000 instances take about 3.4 ms in the fast state and 4.9 ms in the
/// slow one.
struct GpuLoad {
    pipeline: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
    mem: Option<(wgpu::ComputePipeline, wgpu::BindGroup, u32)>,
    quads: Option<(wgpu::RenderPipeline, wgpu::TextureView, u32)>,
}

impl GpuLoad {
    fn from_env(device: &wgpu::Device) -> Option<Self> {
        let pipeline = Self::alu_load(device);
        let mem = Self::mem_load(device);
        let quads = Self::quad_load(device);
        if pipeline.is_none() && mem.is_none() && quads.is_none() {
            return None;
        }
        Some(GpuLoad { pipeline, mem, quads })
    }

    fn quad_load(device: &wgpu::Device) -> Option<(wgpu::RenderPipeline, wgpu::TextureView, u32)> {
        let instances: u32 = std::env::var("DEMO_GPU_QUAD_LOAD").ok()?.parse().ok()?;
        let src = "
            @vertex
            fn vs_main(@builtin(vertex_index) i: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4f {
                // One 16x16 tile per instance, in rows of 120 tiles.
                let corner = vec2f(f32(i & 1u), f32((i >> 1u) & 1u));
                let tile = vec2f(f32(inst % 120u), f32((inst / 120u) % 70u));
                let px = (tile + corner) * 16.0 / vec2f(1920.0, 1116.0);
                return vec4f(px * 2.0 - 1.0, 0.0, 1.0);
            }
            @fragment
            fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
                return vec4f(fract(pos.x * 0.01), fract(pos.y * 0.01), 0.5, 0.5);
            }
        ";
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_quad_load"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpu_quad_load"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_quad_load"),
            size: wgpu::Extent3d { width: 1920, height: 1116, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Some((pipeline, view, instances))
    }

    fn mem_load(device: &wgpu::Device) -> Option<(wgpu::ComputePipeline, wgpu::BindGroup, u32)> {
        let mb: u64 = std::env::var("DEMO_GPU_MEM_LOAD").ok()?.parse().ok()?;
        // Each thread reads and writes one vec4 in each of the two halves.
        let size = (mb << 20).max(1 << 20);
        let workgroups = (size / 2 / 16 / 64) as u32;
        let src = "
            @group(0) @binding(0) var<storage, read_write> data: array<vec4f>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) n: vec3u) {
                let half = n.x * 64u;
                let i = id.x;
                data[i + half] = data[i] + vec4f(1.0);
            }
        ";
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_mem_load"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_mem_load"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mem_load"),
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_mem_load"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        });
        Some((pipeline, bind_group, workgroups))
    }

    fn alu_load(device: &wgpu::Device) -> Option<(wgpu::ComputePipeline, wgpu::BindGroup)> {
        let iterations: u32 = std::env::var("DEMO_GPU_LOAD").ok()?.parse().ok()?;
        let src = format!("
            @group(0) @binding(0) var<storage, read_write> out: array<f32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3u) {{
                var x = f32(id.x);
                for (var i = 0u; i < {iterations}u; i++) {{
                    x = fma(x, 1.0001, 0.0001);
                }}
                // Never true in practice, keeps the loop alive.
                if x == 12345.678 {{ out[0] = x; }}
            }}
        ");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_load"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_load"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_load"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_load"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        });
        Some((pipeline, bind_group))
    }

    /// The dispatch is profiled as "gpu load" if a profiler is provided. It
    /// is the same ALU-bound work every frame, so its duration tracks the
    /// GPU clock.
    fn encode(&self, encoder: &mut wgpu::CommandEncoder, profiler: Option<&core::wgpu_profiler::GpuProfiler>) {
        if let Some((pipeline, bind_group, workgroups)) = &self.mem {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_mem_load"),
                timestamp_writes: None,
            });
            let query = profiler.map(|p| p.begin_query("gpu mem load", &mut pass));
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(*workgroups, 1, 1);
            if let (Some(p), Some(q)) = (profiler, query) {
                p.end_query(&mut pass, q);
            }
        }
        let Some((pipeline, bind_group)) = &self.pipeline else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_load"),
            timestamp_writes: None,
        });
        let query = profiler.map(|p| p.begin_query("gpu load", &mut pass));
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(1024, 1, 1);
        if let (Some(p), Some(q)) = (profiler, query) {
            p.end_query(&mut pass, q);
        }
    }

    /// Encodes the end-of-frame gauges, profiled as "gpu quad load".
    fn encode_end(&self, encoder: &mut wgpu::CommandEncoder, profiler: Option<&core::wgpu_profiler::GpuProfiler>) {
        let Some((pipeline, view, instances)) = &self.quads else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gpu_quad_load"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let query = profiler.map(|p| p.begin_query("gpu quad load", &mut pass));
        pass.set_pipeline(pipeline);
        pass.draw(0..4, 0..*instances);
        if let (Some(p), Some(q)) = (profiler, query) {
            p.end_query(&mut pass, q);
        }
    }
}
