#![allow(unused)]

use core::gpu::{GpuBufferAddress, GpuBufferWriter, GpuStreamWriter};
use core::render_task::RenderTaskAdress;
use core::units::{LocalSpace, SurfaceSpace, SurfaceRect, SurfaceIntRect, Point, vector};
use core::{pattern::BuiltPattern, units::point};

use core::lyon;
use lyon::geom::{LineSegment, QuadraticBezierSegment, CubicBezierSegment, Box2D};
use lyon::{path::PathEvent, geom::euclid::Transform2D};

use crate::flatten::{Flattener, FlattenerLevien};
use crate::{FillOptions, FillRule, Transform, TilePosition};
use crate::occlusion::OcclusionBuffer;
use crate::cpu_profile::{StepTicks, StepTimer};
use crate::compute::{
    ComputePath, ComputeTilingInput, MAX_GPU_SORTED_EVENTS, COMPUTE_PATH_GLOBAL_SORT, COMPUTE_PATH_INVERTED,
    COMPUTE_PATH_NON_ZERO, COMPUTE_PATH_OPAQUE, COMPUTE_PATH_PRESORTED,
};

pub(crate) const TILE_SIZE: i32 = 16;
const TILE_SIZE_F32: f32 = TILE_SIZE as f32;

const UNITS_PER_TILE: i32 = 256;
const UNITS_PER_TILE_F32: f32 = UNITS_PER_TILE as f32;
const LOCAL_COORD_MASK: i32 = 255;
const LOCAL_COORD_BITS: i32 = 8;
const COORD_SCALE: f32 = UNITS_PER_TILE_F32 / TILE_SIZE_F32;

/// The number of steps per pixel in the encoded edge coordinates.
///
/// The edge texture stores tile-local coordinates in one byte each. 14 steps per
/// pixel is the largest even number for which a full tile (16 * 14 = 224) fits in
/// a byte, and being even means that both pixel boundaries and pixel centers are
/// represented exactly.
pub(crate) const EDGE_UNITS_PER_PIXEL: i32 = 14;
/// The encoded value of the far side of the tile.
const EDGE_UNITS_PER_TILE: i32 = EDGE_UNITS_PER_PIXEL * TILE_SIZE;
const _: () = assert!(EDGE_UNITS_PER_TILE <= 255);
const _: () = assert!(UNITS_PER_TILE / TILE_SIZE == 16);
/// The encoded y coordinate of the bottom of the tile.
const TILE_BOTTOM: u8 = EDGE_UNITS_PER_TILE as u8;

/// Rescale a tile-local coordinate from the tiler's fixed point units into the
/// units stored in the edge texture.
///
/// The tiler works in units of 1/256th of a tile (1/16th of a pixel) because a
/// power of two lets the tile and the local coordinates be sliced out of the same
/// fixed point number with a shift and a mask. The edge texture uses 1/14th of a
/// pixel, see `EDGE_UNITS_PER_PIXEL`. Multiples of 8 tiler units (half pixels)
/// map exactly to multiples of 7 encoded units.
#[inline]
fn encode_local_coord(units: i32) -> u8 {
    debug_assert!(units >= 0 && units <= UNITS_PER_TILE, "{units}");
    // units * 14 / 16, rounded to nearest. 256 maps to 224 and 0 maps to 0.
    ((units * 7 + 4) >> 3) as u8
}

/// `encode_local_coord` for coordinates that are still in floating point and may
/// land slightly outside of the tile.
#[inline]
fn encode_local_coord_f32(units: f32) -> u8 {
    // `max` and `min` return the operand that is not NaN, so this lands in
    // 0..=UNITS_PER_TILE for every input including NaN and the infinities. A
    // checked cast costs a few instructions more and this runs once per
    // coordinate of every edge that crosses a tile boundary.
    let units = units.max(0.0).min(UNITS_PER_TILE_F32);
    debug_assert!(units >= 0.0 && units <= UNITS_PER_TILE_F32);

    encode_local_coord(unsafe { units.to_int_unchecked::<i32>() })
}

struct TileUnit;
type TilePoint = core::geom::euclid::Point2D<u16, TileUnit>;

pub struct Tiler {
    events: Vec<Vec<Event>>,
    point_buffer: Vec<Point>,
    tolerance: f32,
    current_tile: (u16, u16),
    current_tile_is_occluded: bool,
    viewport: SurfaceRect,
    scissor: SurfaceRect,
    // The scissor rect, rounded up to include the top and left part of
    // partially covered tiles. Backdrop calculation for partially covered
    // tiles requires the top-left corver to be included in the clip rect.
    culling_rect: SurfaceRect,
    scissor_tiles: Box2D<i32>,
    edge_buffer: Vec<EncodedEdge>,
    // Scratch space for sort_events.
    sort_buffer: Vec<Event>,
    // Scratch space for push_compute_events.
    compute_scratch: Vec<u32>,
    sort_counts: Vec<u32>,
    // Whether segments of the current path can lie outside the culling
    // rect. False when the path's bounding rect is fully inside, which
    // lets the binning skip its per-segment culling tests.
    cull_segments: bool,
    /// The tiles that the events of the current path can be in, from its
    /// bounding box, for the compute tiling's instance bounds.
    path_tile_box: Option<PathTileBox>,
    /// Whether to accumulate the time of each step in `steps`.
    pub(crate) profile_steps: bool,
    pub(crate) steps: StepTicks,
}

// TODO: The inverted mode currently only works with 1 event bucket but
// the non-inverted one tends to be a bit faster with 8.
const EVENT_BUCKETS: usize = 1;

impl Tiler {
    pub fn new() -> Self {
        let mut events = Vec::with_capacity(EVENT_BUCKETS);
        for _ in 0..EVENT_BUCKETS { events.push(Vec::new())};

        Tiler {
            events,
            tolerance: 0.25,
            current_tile: (0, 0),
            current_tile_is_occluded: false,
            point_buffer: Vec::with_capacity(512),

            viewport: SurfaceRect {
                min: point(0.0, 0.0),
                max: point(0.0, 0.0),
            },
            scissor: SurfaceRect {
                min: point(0.0, 0.0),
                max: point(0.0, 0.0),
            },
            culling_rect: SurfaceRect {
                min: point(0.0, 0.0),
                max: point(0.0, 0.0),
            },
            scissor_tiles: Box2D {
                min: point(0, 0),
                max: point(0, 0),
            },
            edge_buffer: Vec::with_capacity(32),
            sort_buffer: Vec::new(),
            compute_scratch: Vec::new(),
            sort_counts: Vec::new(),
            cull_segments: true,
            path_tile_box: None,
            profile_steps: false,
            steps: StepTicks::default(),
        }
    }

    #[inline(always)]
    fn events(&mut self, row: usize) -> &mut Vec<Event> {
        &mut self.events[row % EVENT_BUCKETS]
    }

    pub fn begin_target(&mut self, mut viewport: SurfaceIntRect) {
        viewport.min.x = viewport.min.x.max(0);
        viewport.min.y = viewport.min.y.max(0);
        viewport.max.x = viewport.max.x.max(0);
        viewport.max.y = viewport.max.y.max(0);
        self.viewport = viewport.cast();
        self.set_scissor_rect(viewport);
    }

    pub fn set_scissor_rect(&mut self, i32_scissor: SurfaceIntRect) {
        let mut scissor: SurfaceRect = i32_scissor.cast();
        scissor = scissor.intersection_unchecked(&self.viewport);
        self.scissor = scissor;
        self.scissor_tiles = Box2D {
            min: point(
                i32_scissor.min.x / TILE_SIZE,
                i32_scissor.min.y / TILE_SIZE,
            ),
            max: point(
                (scissor.max.x as i32) / TILE_SIZE + (i32_scissor.max.x % TILE_SIZE != 0) as i32,
                (scissor.max.y as i32) / TILE_SIZE + (i32_scissor.max.y % TILE_SIZE != 0) as i32,
            ),
        };
        self.culling_rect.min.x = self.scissor_tiles.min.x as f32 * TILE_SIZE_F32;
        self.culling_rect.min.y = self.scissor_tiles.min.y as f32 * TILE_SIZE_F32;
        self.culling_rect.max = self.scissor.max;
    }

    pub fn get_scissor_rect(&self) -> SurfaceRect {
        self.scissor
    }

    pub fn fill_path(
        &mut self,
        path: impl Iterator<Item = PathEvent>,
        options: &FillOptions,
        pattern: &BuiltPattern,
        output: &mut TilerOutput,
    ) {
        profiling::scope!("Tiler::fill_path");
        //println!("fill path viewport {:?}, scissor {:?}, tiles {:?}", self.viewport, self.scissor, self.scissor_tiles);

        let identity = Transform2D::identity();
        let transform = options.transform.unwrap_or(&identity);

        self.cull_segments = options.aabb.map_or(true, |aabb| {
            !(aabb.min.y >= self.culling_rect.min.y - 1.0
                && aabb.max.y <= self.culling_rect.max.y + 1.0
                && aabb.max.x <= self.culling_rect.max.x + 1.0)
        });

        let timer = StepTimer::start(self.profile_steps);
        self.tile_path(path, transform, &mut output.occlusion);
        timer.stop(self.profile_steps, &mut self.steps.bin);

        let path_index = self.push_path_info(options, pattern, &mut output.paths);

        // The sort is timed separately inside generate_tiles.
        let sort_before = self.steps.sort;
        let timer = StepTimer::start(self.profile_steps);
        self.generate_tiles(
            options.fill_rule,
            options.inverted,
            path_index,
            pattern,
            output,
        );
        timer.stop(self.profile_steps, &mut self.steps.scan);
        self.steps.scan -= self.steps.sort - sort_before;
    }

    /// Bin the path's edges on the CPU and hand the sorting and scanning of
    /// the events over to the compute shaders.
    pub(crate) fn fill_path_compute(
        &mut self,
        path: impl Iterator<Item = PathEvent>,
        options: &FillOptions,
        pattern: &BuiltPattern,
        paths: &mut GpuBufferWriter,
        output: &mut ComputeTilingInput,
    ) {
        profiling::scope!("Tiler::fill_path_compute");

        let identity = Transform2D::identity();
        let transform = options.transform.unwrap_or(&identity);

        self.cull_segments = options.aabb.map_or(true, |aabb| {
            !(aabb.min.y >= self.culling_rect.min.y - 1.0
                && aabb.max.y <= self.culling_rect.max.y + 1.0
                && aabb.max.x <= self.culling_rect.max.x + 1.0)
        });

        // Binning does not read the occlusion buffer.
        let mut occlusion = OcclusionBuffer::disabled();
        let timer = StepTimer::start(self.profile_steps);
        self.tile_path(path, transform, &mut occlusion);
        timer.stop(self.profile_steps, &mut self.steps.bin);

        let path_index = self.push_path_info(options, pattern, paths);

        if options.inverted {
            // The scan only visits tiles that have events. A zero-winding
            // event at the start of each row makes it visit every row so
            // that the gaps between the path's tiles get filled.
            let min_x = self.scissor_tiles.min.x.max(0) as u16;
            for y in self.scissor_tiles.min.y.max(0)..self.scissor_tiles.max.y {
                self.events[y as usize % EVENT_BUCKETS].push(Event::row_start(min_x, y as u16));
            }
        }

        // Backdrop events land in the tile to the right of the crossing, and are
        // dropped past the scissor rect. If the path ends left of the last tile
        // column, no crossing is dropped, so the windings of each row sum to
        // zero and no span can follow the last tile of a row.
        let last_column = ((self.scissor_tiles.max.x - 1) * TILE_SIZE) as f32;
        let rows_are_closed = !options.inverted
            && options.aabb.map_or(false, |aabb| aabb.max.x + 1.0 < last_column);

        self.path_tile_box = None;
        if !options.inverted {
            if let Some(aabb) = options.aabb {
                self.path_tile_box = Some(self.path_tile_box(&aabb));
            }
        }

        self.push_compute_path(options.fill_rule, options.inverted, rows_are_closed, path_index, pattern, output);
    }

    /// `fill_surface` for the compute tiling path.
    pub(crate) fn fill_surface_compute(
        &mut self,
        pattern: &BuiltPattern,
        opacity: f32,
        z_index: u32,
        render_task: RenderTaskAdress,
        paths: &mut GpuBufferWriter,
        output: &mut ComputeTilingInput,
    ) {
        let path_index = paths.push(PathInfo {
            z_index,
            pattern_data: pattern.data,
            fill_rule: 0,
            opacity,
            render_task,
            scissor: [
                self.scissor.min.x as u32,
                self.scissor.min.y as u32,
                self.scissor.max.x as u32,
                self.scissor.max.y as u32,
            ],
        }.encode());

        for array in &mut self.events {
            array.clear();
        }

        for y in self.scissor_tiles.min.y..self.scissor_tiles.max.y {
            let x = self.scissor_tiles.max.x as u16;
            let y = y as  u16;
            let events = self.events(y as usize);
            events.push(Event::backdrop(0, y, true));
            events.push(Event::backdrop(x, y, false));
        }

        self.path_tile_box = None;
        self.push_compute_path(FillRule::EvenOdd, false, false, path_index, pattern, output);
    }

    /// Move the binned events of the current path into the compute input.
    fn push_compute_path(
        &mut self,
        fill_rule: FillRule,
        inverted: bool,
        rows_are_closed: bool,
        path_index: GpuBufferAddress,
        pattern: &BuiltPattern,
        output: &mut ComputeTilingInput,
    ) {

        for bucket in 0..EVENT_BUCKETS {
            let n = self.events[bucket].len();
            if n == 0 {
                continue;
            }

            let global_sort = n > output.global_sort_above as usize;
            let presorted = global_sort || n > MAX_GPU_SORTED_EVENTS;
            let mut tile_min = 0;
            let mut tile_size = 0;
            let mut tile_counts = None;
            if global_sort {
                let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
                for e in &self.events[bucket] {
                    let key = e.tile_key() as u32;
                    let (x, y) = (key & 0x3FF, key >> 10);
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                }
                tile_min = x0 | y0 << 16;
                tile_size = (x1 - x0 + 1) | (y1 - y0 + 1) << 16;
                let timer = StepTimer::start(self.profile_steps);
                tile_counts = count_tiles_unsorted(
                    &self.events[bucket],
                    (x0, y0),
                    (x1 - x0 + 1, y1 - y0 + 1),
                    &mut self.sort_counts,
                );
                timer.stop(self.profile_steps, &mut self.steps.bounds);
            } else if presorted {
                let timer = StepTimer::start(self.profile_steps);
                sort_events(&mut self.events[bucket], &mut self.sort_buffer, &mut self.sort_counts);
                timer.stop(self.profile_steps, &mut self.steps.sort);
            }
            let event_offset = output.word_count;
            let edge_base = output.event_count;
            let timer = StepTimer::start(self.profile_steps);
            let edge_count = push_compute_events(&self.events[bucket], presorted, &mut self.compute_scratch, output);
            timer.stop(self.profile_steps, &mut self.steps.copy);

            let timer = StepTimer::start(self.profile_steps);
            if presorted && !global_sort {
                tile_counts = Some(count_tiles_sorted(&self.events[bucket]));
            }
            let bounds = self.instance_bounds(bucket, tile_counts, rows_are_closed, edge_count);
            timer.stop(self.profile_steps, &mut self.steps.bounds);
            if check_bounds() {
                self.check_instance_bounds(bucket, rows_are_closed, &bounds);
            }
            let (mask_tiles, spans) = (bounds.mask_tiles, bounds.spans);

            let (mask_capacity, opaque_capacity) = if pattern.is_opaque {
                (mask_tiles, spans)
            } else {
                (mask_tiles + spans, 0)
            };

            let mut flags = 0;
            if fill_rule == FillRule::NonZero {
                flags |= COMPUTE_PATH_NON_ZERO;
            }
            if inverted {
                flags |= COMPUTE_PATH_INVERTED;
            }
            if pattern.is_opaque {
                flags |= COMPUTE_PATH_OPAQUE;
            }
            if presorted {
                flags |= COMPUTE_PATH_PRESORTED;
            }
            if global_sort {
                flags |= COMPUTE_PATH_GLOBAL_SORT;
            }

            output.paths.push(ComputePath {
                event_offset,
                edge_base,
                event_count: n as u32,
                mask_offset: 0,
                mask_capacity,
                opaque_offset: 0,
                opaque_capacity,
                path_index: path_index.to_u32(),
                flags,
                max_tiles: self.scissor_tiles.max.x.max(0) as u32
                    | (self.scissor_tiles.max.y.max(0) as u32) << 16,
                batch: 0,
                tile_min,
                tile_size,
            });
            self.events[bucket].clear();
        }
    }

    /// Bound the number of mask tiles and spans the compute scan produces for
    /// the events of the current path.
    ///
    /// The scan emits one mask tile per tile with edges, and at most one span
    /// after each tile with events. Spans after an edge tile that is directly
    /// followed by another tile of the path are empty, and so is the span
    /// after the last tile of a row when the row's windings sum to zero.
    ///
    /// With the distinct tile counts of the events, the bounds follow from
    /// them. Otherwise they are bounded by the event counts: `edge_count` mask
    /// tiles and one span per event. Both are then bounded by the tiles of the
    /// path's tile box.
    fn instance_bounds(&self, bucket: usize, counts: Option<TileCounts>, rows_are_closed: bool, edge_count: u32) -> InstanceBounds {
        let events = &self.events[bucket];
        let mut bounds = if let Some(c) = counts {
            let mut spans = c.edge_tiles_before_gap + (c.tiles - c.edge_tiles);
            if rows_are_closed {
                // Each row's last tile was counted in the span bound above.
                spans = spans.saturating_sub(c.rows);
            }
            InstanceBounds { mask_tiles: c.edge_tiles, spans }
        } else {
            InstanceBounds {
                mask_tiles: edge_count,
                spans: events.len() as u32,
            }
        };

        if let Some(b) = self.path_tile_box {
            // A row has at most one mask tile per column with edges, and at
            // most one span per tile with events. If the row's windings sum
            // to zero, the row's last tile has no span.
            let span_columns = if rows_are_closed {
                b.event_columns.saturating_sub(1)
            } else {
                b.event_columns
            };
            bounds.mask_tiles = bounds.mask_tiles.min(b.edge_columns * b.rows);
            bounds.spans = bounds.spans.min(span_columns * b.rows);
        }

        bounds
    }

    /// Debug check of the bounds against the counts of the sorted events
    /// (`TILING_CHECK_BOUNDS=1`). Panics if a bound is too small.
    fn check_instance_bounds(&self, bucket: usize, rows_are_closed: bool, bounds: &InstanceBounds) {
        let mut sorted = self.events[bucket].clone();
        sorted.sort_unstable_by_key(|e| e.0 >> 32);
        let c = count_tiles_sorted(&sorted);
        let mut spans = c.edge_tiles_before_gap + (c.tiles - c.edge_tiles);
        if rows_are_closed {
            spans -= c.rows;
        }
        assert!(c.edge_tiles <= bounds.mask_tiles, "mask bound {} < {} edge tiles", bounds.mask_tiles, c.edge_tiles);
        assert!(spans <= bounds.spans, "span bound {} < {} (gap bound)", bounds.spans, spans);
        if let Some(b) = self.path_tile_box {
            for e in &sorted {
                let TilePoint { x, y, .. } = e.tile();
                let (x, y) = (x as i32 - b.min_x, y as i32 - b.min_y);
                let columns = if e.is_edge() { b.edge_columns } else { b.event_columns };
                assert!(
                    x >= 0 && y >= 0 && (x as u32) < columns && (y as u32) < b.rows,
                    "event {e:?} outside of {b:?}",
                );
            }
        }
        CHECKED_PATHS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// The columns and rows of tiles that the events of a path with this
    /// bounding box can be in.
    ///
    /// Edges are in the tiles that the segments touch, clipped to the scissor
    /// rect. Backdrops are in the tile to the right of a crossing, moved to
    /// the scissor rect's first column if the crossing is left of it. The box
    /// is grown by a pixel on each side to stay conservative with the
    /// rounding of the transformed bounding box and of the flattening.
    fn path_tile_box(&self, aabb: &SurfaceRect) -> PathTileBox {
        let tiles = &self.scissor_tiles;
        let tile = |v: f32| (v / TILE_SIZE_F32).floor() as i32;
        let min_x = tile(aabb.min.x - 1.0).max(tiles.min.x);
        let max_x = tile(aabb.max.x + 1.0);
        let min_y = tile(aabb.min.y - 1.0).max(tiles.min.y);
        let max_y = tile(aabb.max.y + 1.0).min(tiles.max.y - 1);
        let count = |min: i32, max: i32| (max - min + 1).max(0) as u32;
        PathTileBox {
            min_x,
            min_y,
            edge_columns: count(min_x, max_x.min(tiles.max.x - 1)),
            event_columns: count(min_x, (max_x + 1).min(tiles.max.x - 1)),
            rows: count(min_y, max_y),
        }
    }

    fn push_path_info(
        &self,
        options: &FillOptions,
        pattern: &BuiltPattern,
        paths: &mut GpuBufferWriter,
    ) -> GpuBufferAddress {
        let mut encoded_fill_rule = match options.fill_rule {
            FillRule::EvenOdd => 0,
            FillRule::NonZero => 1,
        };
        if options.inverted {
            encoded_fill_rule |= 2;
        }

        paths.push(PathInfo {
            z_index: options.z_index,
            pattern_data: pattern.data,
            fill_rule: encoded_fill_rule,
            opacity: options.opacity,
            render_task: options.render_task,
            scissor: [
                self.scissor.min.x as u32,
                self.scissor.min.y as u32,
                self.scissor.max.x as u32,
                self.scissor.max.y as u32,
            ],
        }.encode())
    }

    // Similar to tile_path_nested, except that it flattens curves into a buffer before
    // processing the line segments in bulk, instead of nesting the binning into
    // the flattening loop.
    // In its current states it doesn not appear to improve performance although
    // it makes profiles a bit easier to read.
    fn tile_path(
        &mut self,
        path: impl Iterator<Item = PathEvent>,
        transform: &Transform,
        occlusion: &mut OcclusionBuffer,
    ) {
        //println!("\n\n--------");
        profiling::scope!("Tiler::tile_path");

        let transform: &lyon::geom::Transform<f32> = unsafe {
            std::mem::transmute(transform)
        };
        for array in &mut self.events {
            array.clear();
        }

        // Keep track of from manually instead of using the value provided by the
        // iterator because we want to skip tiny edges without intorducing gaps.
        let mut from = point(0.0, 0.0);
        // The transformed version of `from`, cached so that each point is
        // only transformed once even though it is the endpoint of two
        // consecutive segments.
        let mut from_t = point(0.0, 0.0);
        let square_tolerance = self.tolerance * self.tolerance;

        self.point_buffer.clear();
        let mut flattener = FlattenerLevien::new(self.tolerance);
        let mut force_flush = false;
        let mut skipped = None;

        for evt in path {
            match evt {
                PathEvent::Begin { at } => {
                    //println!("# begin {at:?}");
                    from_t = transform.transform_point(at);
                    self.point_buffer.push(from_t);
                    from = at;
                }
                PathEvent::End { first, .. } => {
                    //println!("# end first={first:?}");
                    // Like line segments, the closing edge doesn't need
                    // the flattener; push the point and flush the contour.
                    if let Some(pos) = skipped {
                        self.point_buffer.push(transform.transform_point(pos));
                        skipped = None;
                    }
                    self.point_buffer.push(transform.transform_point(first));
                    self.flush(occlusion, true);
                    continue;
                }
                PathEvent::Line { to, .. } => {
                    //println!("# line to={to:?}");
                    let segment = LineSegment { from: from_t, to: transform.transform_point(to) };
                    if self.cull_segments {
                        let min_y = segment.from.y.min(segment.to.y);
                        let max_y = segment.from.y.max(segment.to.y);
                        if min_y > self.culling_rect.max.y + 1.0 || max_y < self.culling_rect.min.y - 1.0 {
                            from = to;
                            from_t = segment.to;
                            skipped = Some(to);
                            //println!("skip line segment");
                            continue;
                        }
                    }

                    if segment.to_vector().square_length() < square_tolerance {
                        continue;
                    }

                    // Line segments don't need the flattener: push the
                    // endpoint directly and flush if the buffer is full.
                    if let Some(pos) = skipped {
                        self.point_buffer.push(transform.transform_point(pos));
                        skipped = None;
                    }
                    self.point_buffer.push(segment.to);
                    if self.point_buffer.capacity() == self.point_buffer.len() {
                        self.flush(occlusion, false);
                    }
                    from = to;
                    from_t = segment.to;
                    continue;
                }
                PathEvent::Quadratic { ctrl, to, .. } => {
                    //println!("# quad ctrl= {ctrl:?} to={to:?}");
                    let segment = QuadraticBezierSegment {
                        from: from_t,
                        ctrl: transform.transform_point(ctrl),
                        to: transform.transform_point(to),
                    };
                    if self.cull_segments {
                        let min_y = segment.from.y.min(segment.ctrl.y).min(segment.to.y);
                        let max_y = segment.from.y.max(segment.ctrl.y).max(segment.to.y);
                        if min_y > self.culling_rect.max.y + 1.0 || max_y < self.culling_rect.min.y - 1.0 {
                            from = to;
                            from_t = segment.to;
                            skipped = Some(to);
                            //println!("skip quad segment");
                            continue;
                        }
                    }
                    if segment.baseline().to_vector().square_length() < square_tolerance {
                        let center = (segment.from + segment.to.to_vector()) * 0.5;
                        if (segment.ctrl - center).square_length() < square_tolerance {
                            continue;
                        }
                    }

                    flattener.set_quadratic(&segment);
                    from = to;
                    from_t = segment.to;
                }
                PathEvent::Cubic { ctrl1, ctrl2, to, .. } => {
                    //println!("# cubic from={from:?} ctrl1={ctrl1:?} ctrl2={ctrl2:?} to={to:?}");
                    let segment = CubicBezierSegment {
                        from: from_t,
                        ctrl1: transform.transform_point(ctrl1),
                        ctrl2: transform.transform_point(ctrl2),
                        to: transform.transform_point(to),
                    };

                    if self.cull_segments {
                        let min_y = segment.from.y.min(segment.ctrl1.y).min(segment.ctrl2.y).min(segment.to.y);
                        let max_y = segment.from.y.max(segment.ctrl1.y).max(segment.ctrl2.y).max(segment.to.y);
                        if min_y > self.culling_rect.max.y + 1.0 || max_y < self.culling_rect.min.y - 1.0 {
                            from = to;
                            from_t = segment.to;
                            skipped = Some(to);
                            //println!("skip cubic segment");
                            continue;
                        }
                    }

                    if segment.baseline().to_vector().square_length() < square_tolerance {
                        let center = (segment.from + segment.to.to_vector()) * 0.5;
                        if (segment.ctrl1 - center).square_length() < square_tolerance
                            && (segment.ctrl2 - center).square_length() < square_tolerance
                        {
                            continue;
                        }
                    }

                    flattener.set_cubic(&segment);
                    from = to;
                    from_t = segment.to;
                }
            }


            if !flattener.is_done() {
                if let Some(pos) = skipped {
                    //println!("push {pos:?} after skipped segment(s)");
                    self.point_buffer.push(transform.transform_point(pos));
                    skipped = None;
                }
            }

            while flattener.flatten(&mut self.point_buffer) || force_flush || self.point_buffer.capacity() - self.point_buffer.len() == 0 {
                self.flush(occlusion, force_flush);
                force_flush = false;
            }
        }
    }

    fn flush(&mut self, occlusion: &mut OcclusionBuffer, is_last: bool) {
        profiling::scope!("Tiler::flush");

        if self.point_buffer.len() < 2 {
            return;
        }

        // borrowck dance.
        let mut point_buffer = std::mem::take(&mut self.point_buffer);

        //println!("flush {point_buffer:?}");
        let mut iter = point_buffer.iter();
        let mut from = *iter.next().unwrap();
        // Each point's fixed-point conversion is done once and carried
        // over to the next segment where it acts as the from-endpoint.
        let mut from_i32_x = (from.x * COORD_SCALE) as i32;
        let mut from_i32_y = (from.y * COORD_SCALE) as i32;

        for to in iter {
            let to_i32_x = (to.x * COORD_SCALE) as i32;
            let to_i32_y = (to.y * COORD_SCALE) as i32;
            self.tile_segment(
                &LineSegment { from, to: *to },
                from_i32_x, from_i32_y,
                to_i32_x, to_i32_y,
            );
            from = *to;
            from_i32_x = to_i32_x;
            from_i32_y = to_i32_y;
        }

        point_buffer.clear();
        if !is_last {
            point_buffer.push(from);
        }

        self.point_buffer = point_buffer;
    }

    fn tile_segment(
        &mut self,
        edge: &LineSegment<f32>,
        from_i32_x: i32, from_i32_y: i32,
        to_i32_x: i32, to_i32_y: i32,
    ) {
        let _panic = PanicLogger::new("Bug: tile_segment panic with ", edge);

        let mut src_tx = (from_i32_x >> LOCAL_COORD_BITS);
        let mut src_ty = (from_i32_y >> LOCAL_COORD_BITS);
        let mut dst_tx = (to_i32_x >> LOCAL_COORD_BITS);
        let mut dst_ty = (to_i32_y >> LOCAL_COORD_BITS);

        // Fast path for segments contained in a single tile (the vast
        // majority of flattened curve segments). No tile boundary is
        // crossed so there is no backdrop or auxiliary edge to add,
        // and the edge fits in a single event. The scissor tile test
        // below subsumes the culling rect check for the top, bottom and
        // left sides, but not the right side: the last tile column can
        // extend past the scissor rect, so segments there still need the
        // horizontal culling test.
        if src_tx == dst_tx && src_ty == dst_ty {
            if src_ty >= self.scissor_tiles.min.y && src_ty < self.scissor_tiles.max.y
                && src_tx >= self.scissor_tiles.min.x && src_tx < self.scissor_tiles.max.x
                && !(self.cull_segments
                    && edge.from.x.min(edge.to.x) > self.culling_rect.max.x + 1.0)
            {
                // Both endpoints are in this tile so the local coordinates
                // are the low bits of the fixed-point coordinates.
                self.events[src_ty as usize % EVENT_BUCKETS].push(Event::edge(
                    src_tx as u16, src_ty as u16,
                    [
                        encode_local_coord(from_i32_x & LOCAL_COORD_MASK),
                        encode_local_coord(from_i32_y & LOCAL_COORD_MASK),
                        encode_local_coord(to_i32_x & LOCAL_COORD_MASK),
                        encode_local_coord(to_i32_y & LOCAL_COORD_MASK),
                    ],
                ));
            }
            return;
        }

        // Segments that cross tile boundaries are binned in a canonical
        // orientation (top to bottom, then left to right) so that A->B and
        // B->A produce exactly the same tile boundary intersections. The
        // orientation of the emitted edges and the sign of the backdrops
        // are flipped back using `reversed`.
        let reversed = (from_i32_y, from_i32_x) > (to_i32_y, to_i32_x);
        let flipped_edge;
        let edge = if reversed {
            std::mem::swap(&mut src_tx, &mut dst_tx);
            std::mem::swap(&mut src_ty, &mut dst_ty);
            flipped_edge = edge.flip();
            &flipped_edge
        } else {
            edge
        };

        // Leave some margin around this early scissor test so that
        // we keep track of the previous tile near the boundary of the
        // scissor rect.
        let min_x = edge.to.x.min(edge.from.x);
        let max_x = edge.to.x.max(edge.from.x);
        if self.cull_segments {
            let min_y = edge.to.y.min(edge.from.y);
            let max_y = edge.to.y.max(edge.from.y);
            if min_y > self.culling_rect.max.y + 1.0
                || max_y < self.culling_rect.min.y - 1.0
                || min_x > self.culling_rect.max.x + 1.0
            {
                return;
            }
        }

        if self.tile_segment_one_crossing(edge, src_tx, src_ty, dst_tx, dst_ty, min_x, max_x, reversed) {
            return;
        }

        let scissor_min_tx = self.scissor_tiles.min.x;
        let scissor_min_ty = self.scissor_tiles.min.y;
        let scissor_max_tx = self.scissor_tiles.max.x - 1;
        let scissor_max_ty = self.scissor_tiles.max.y - 1;

        let dx = edge.to.x - edge.from.x;
        let dy = edge.to.y - edge.from.y;
        let dx_dy = dx/dy;
        let dy_dx = 1.0 / dx_dy;

        // In the canonical orientation the walk never goes up.
        debug_assert!(dst_ty >= src_ty);
        let x_step = (dst_tx - src_tx).signum();
        let h_tile_side = x_step.max(0);

        let mut v_x0 = edge.from.x;
        let mut v_y0 = edge.from.y;

        //println!("\ntile_segment {edge:?}, tiles {src_tx} {src_ty} -> {dst_tx} {dst_ty}, step {x_step}");

        // x and y index of the current tile.
        let mut tx = src_tx;
        let mut ty = src_ty;
        loop {
            let v_y1;
            let v_x1;
            let h_dst_tx;
            if ty == dst_ty {
                v_y1 = edge.to.y;
                v_x1 = edge.to.x;
                h_dst_tx = dst_tx;
            } else {
                v_y1 = (ty + 1) as f32 * TILE_SIZE_F32;
                // The min and max operations prevent limited arithmetic precision from
                // allowing the computed vertex to fall on a tile outside of the expected
                // range.
                v_x1 = (edge.from.x + dx_dy * (v_y1 - edge.from.y)).max(min_x).min(max_x);
                h_dst_tx = if x_step == 0 {
                    dst_tx
                } else {
                    (v_x1 * COORD_SCALE) as i32 >> LOCAL_COORD_BITS
                };
            }

            let row_occluded = ty < self.scissor_tiles.min.y || ty >= self.scissor_tiles.max.y;

            // When moving to a different row of tiles, add backdrop events.
            if ty != src_ty {
                let positive = !reversed;
                let row = ty;
                if row >= self.scissor_tiles.min.y && row < self.scissor_tiles.max.y && tx + 1 < self.scissor_tiles.max.x {
                    //println!("    - backdrop {} {row}, positive:{positive}", (tx + 1).max(0));
                    self.events(row as usize).push(Event::backdrop((tx + 1).max(scissor_min_tx) as u16, row as u16, positive));
                }
                src_ty = ty;
            }

            let mut h_x0 = v_x0;
            let mut h_y0 = v_y0;
            //println!(" - row {ty}, sub ({v_x0} {v_y0}) -> ({v_x1} {v_y1}), tiles x {tx} {h_dst_tx}");
            debug_assert!(x_step > 0 || h_dst_tx <= tx);
            debug_assert!(x_step < 0 || h_dst_tx >= tx);

            let mut events = &mut self.events[ty as usize % EVENT_BUCKETS];

            loop {
                let h_x1;
                let h_y1;
                if tx == h_dst_tx {
                    h_x1 = v_x1;
                    h_y1 = v_y1;
                } else {
                    debug_assert!(x_step != 0, "tx {tx}, h_dst_tx {h_dst_tx}, src_tx {src_tx} dst_tx {dst_tx}, segment {edge:?}");
                    h_x1 = (tx + h_tile_side) as f32 * TILE_SIZE_F32;
                    h_y1 = v_y0 + dy_dx * (h_x1 - v_x0);
                }

                let occluded = row_occluded || tx < self.scissor_tiles.min.x || tx >= self.scissor_tiles.max.x;

                if !row_occluded {
                    let offset_y = (ty * UNITS_PER_TILE) as f32;
                    let local_y0 = encode_local_coord_f32((h_y0 * COORD_SCALE) - offset_y);

                    if !occluded {
                        let offset_x = (tx * UNITS_PER_TILE) as f32; // TODO: multiply with overflow.
                        let local_x0 = encode_local_coord_f32((h_x0 * COORD_SCALE) - offset_x);
                        let local_x1 = encode_local_coord_f32((h_x1 * COORD_SCALE) - offset_x);
                        let local_y1 = encode_local_coord_f32((h_y1 * COORD_SCALE) - offset_y);

                        assert!(tx < self.scissor_tiles.max.x);
                        //println!("   - edge tile {tx} {ty}, step {x_step}, [{h_x0}, {h_y0}, {h_x1}, {h_y1}], offset {offset_x} {offset_y} local {:?}", [local_x0, local_y0, local_x1, local_y1]);
                        events.push(Event::oriented_edge(
                            tx as u16, ty as u16,
                            [local_x0, local_y0, local_x1, local_y1],
                            reversed,
                        ));
                    }

                    // Add an auxiliary edge when crossing a vertical boundary (tile x
                    // coordinate changes).
                    if tx != src_tx {
                        // Note, if the edge is going in the negative x orientation, then
                        // we are actually adding an auxiliary edge to the previous tile
                        // rather than the current one.
                        let aux_tx = tx.max(src_tx);
                        let aux_occluded = aux_tx < self.scissor_tiles.min.x || aux_tx >= self.scissor_tiles.max.x;

                        if !aux_occluded {
                            // The auxiliary edge runs along the left side of the tile
                            // between the crossing and the bottom of the tile.
                            let (y0, y1) = if (tx < src_tx) ^ reversed {
                                (local_y0, TILE_BOTTOM)
                            } else {
                                (TILE_BOTTOM, local_y0)
                            };
                            //println!("   - auxiliary edge tile {aux_tx} {ty}, y-range {y0} {y1}");
                            debug_assert!(aux_tx < self.scissor_tiles.max.x);
                            events.push(Event::edge(
                                aux_tx as u16, ty as u16,
                                [0, y0, 0, y1]
                            ));
                        }
                    }
                }

                src_tx = tx;
                //println!("    tx: {tx}, h_dst_tx: {h_dst_tx}, dst_tx {dst_tx}");
                debug_assert!(x_step > 0 || tx >= h_dst_tx);
                debug_assert!(x_step < 0 || tx <= h_dst_tx);

                if tx == h_dst_tx {
                    break;
                }
                h_x0 = h_x1;
                h_y0 = h_y1;
                tx += x_step;
            }

            v_x0 = v_x1;
            v_y0 = v_y1;
            if ty == dst_ty {
                break;
            }
            ty += 1;
        }
    }

    /// Bin a segment that crosses exactly one tile boundary, between two
    /// visible tiles. Returns false without doing anything for other
    /// segments.
    ///
    /// Most segments that don't fit in a single tile are in this case. It
    /// produces the same events as the general walk in `tile_segment`,
    /// using the same arithmetic, without the loops and most of the
    /// bookkeeping.
    #[inline]
    fn tile_segment_one_crossing(
        &mut self,
        edge: &LineSegment<f32>,
        src_tx: i32, src_ty: i32,
        dst_tx: i32, dst_ty: i32,
        min_x: f32, max_x: f32,
        reversed: bool,
    ) -> bool {
        let tiles = &self.scissor_tiles;
        let visible_x = |tx: i32| tx >= tiles.min.x && tx < tiles.max.x;
        let visible_y = |ty: i32| ty >= tiles.min.y && ty < tiles.max.y;

        let from = edge.from;
        let to = edge.to;

        if src_ty == dst_ty {
            // Crossing a vertical tile boundary.
            let x_step = dst_tx - src_tx;
            if (x_step != 1 && x_step != -1)
                || !visible_y(src_ty) || !visible_x(src_tx) || !visible_x(dst_tx)
            {
                return false;
            }

            let dx_dy = (to.x - from.x) / (to.y - from.y);
            let dy_dx = 1.0 / dx_dy;
            let ty = src_ty;
            let offset_y = (ty * UNITS_PER_TILE) as f32;

            // The crossing point.
            let cx = (src_tx + x_step.max(0)) as f32 * TILE_SIZE_F32;
            let cy = from.y + dy_dx * (cx - from.x);
            let local_cy = encode_local_coord_f32(cy * COORD_SCALE - offset_y);

            let offset_x = (src_tx * UNITS_PER_TILE) as f32;
            let events = &mut self.events[0];
            events.push(Event::oriented_edge(src_tx as u16, ty as u16, [
                encode_local_coord_f32(from.x * COORD_SCALE - offset_x),
                encode_local_coord_f32(from.y * COORD_SCALE - offset_y),
                encode_local_coord_f32(cx * COORD_SCALE - offset_x),
                local_cy,
            ], reversed));

            let offset_x = (dst_tx * UNITS_PER_TILE) as f32;
            events.push(Event::oriented_edge(dst_tx as u16, ty as u16, [
                encode_local_coord_f32(cx * COORD_SCALE - offset_x),
                local_cy,
                encode_local_coord_f32(to.x * COORD_SCALE - offset_x),
                encode_local_coord_f32(to.y * COORD_SCALE - offset_y),
            ], reversed));

            // The auxiliary edge along the left side of the tile on the
            // right of the boundary, see the general case.
            let (y0, y1) = if (dst_tx < src_tx) ^ reversed { (local_cy, TILE_BOTTOM) } else { (TILE_BOTTOM, local_cy) };
            events.push(Event::edge(dst_tx.max(src_tx) as u16, ty as u16, [0, y0, 0, y1]));

            return true;
        }

        if src_tx == dst_tx {
            // Crossing a horizontal tile boundary. In the canonical
            // orientation the segment goes down.
            if dst_ty != src_ty + 1
                || !visible_x(src_tx) || !visible_y(src_ty) || !visible_y(dst_ty)
            {
                return false;
            }

            let dx_dy = (to.x - from.x) / (to.y - from.y);
            let tx = src_tx;
            let offset_x = (tx * UNITS_PER_TILE) as f32;

            // The crossing point.
            let cy = dst_ty as f32 * TILE_SIZE_F32;
            let cx = (from.x + dx_dy * (cy - from.y)).max(min_x).min(max_x);
            let local_cx = encode_local_coord_f32(cx * COORD_SCALE - offset_x);

            let offset_y = (src_ty * UNITS_PER_TILE) as f32;
            let events = &mut self.events[0];
            events.push(Event::oriented_edge(tx as u16, src_ty as u16, [
                encode_local_coord_f32(from.x * COORD_SCALE - offset_x),
                encode_local_coord_f32(from.y * COORD_SCALE - offset_y),
                local_cx,
                encode_local_coord_f32(cy * COORD_SCALE - offset_y),
            ], reversed));

            // The backdrop goes on the lower of the two rows.
            if tx + 1 < tiles.max.x {
                events.push(Event::backdrop((tx + 1).max(tiles.min.x) as u16, dst_ty as u16, !reversed));
            }

            let offset_y = (dst_ty * UNITS_PER_TILE) as f32;
            events.push(Event::oriented_edge(tx as u16, dst_ty as u16, [
                local_cx,
                encode_local_coord_f32(cy * COORD_SCALE - offset_y),
                encode_local_coord_f32(to.x * COORD_SCALE - offset_x),
                encode_local_coord_f32(to.y * COORD_SCALE - offset_y),
            ], reversed));

            return true;
        }

        false
    }

    fn tile_for_position(&mut self, pos: Point) -> (i32, i32) {
        let x_i32 = (pos.x * COORD_SCALE) as i32;
        let y_i32 = (pos.y * COORD_SCALE) as i32;
        let tx = (x_i32 >> LOCAL_COORD_BITS);
        let ty = (y_i32 >> LOCAL_COORD_BITS);

        (tx, ty)
    }

    fn generate_tiles(&mut self, fill_rule: FillRule, inverted: bool, path_index: GpuBufferAddress, pattern: &BuiltPattern, output: &mut TilerOutput) {
        if inverted {
            self.generate_tiles_inverted(fill_rule, path_index, pattern, output);
            return;
        }

        profiling::scope!("Tiler::generate_tiles");

        for bucket in 0..EVENT_BUCKETS {
            let events = &mut self.events[bucket];
            if events.is_empty() {
                continue;
            }

            let timer = StepTimer::start(self.profile_steps);
            sort_events(events, &mut self.sort_buffer, &mut self.sort_counts);
            timer.stop(self.profile_steps, &mut self.steps.sort);
            // Push a dummy backdrop out of view that will cause the current tile to be flushed
            // at the last iteration without having to replicate the logic out of the loop.
            events.push(Event::backdrop(0, u16::MAX, false));

            //println!("tiles {:?}", self.scissor_tiles);
            //for e in events.iter() {
            //    let TilePoint { x, y, .. } = e.tile();
            //    let edge: [u8; 4] = unsafe { std::mem::transmute(e.payload) };
            //    if e.is_edge() {
            //        println!("- {x} {y} edge {edge:?}");
            //    } else {
            //        println!("- {x} {y} backdrop {}", if e.payload == 0 { -1 } else { 1 });
            //    }
            //}

            let mut current = TilePoint::new(0, 0);
            let mut backdrop: i16 = 0;

            for evt in events.iter() {
                let tile = evt.tile();

                if current != tile {
                    let edge_count = self.edge_buffer.len();
                    if edge_count != 0 {
                        // This limit isn't necessary but it is useful to catch bugs. In practice there should
                        // never be this many edges in a single tile.
                        const MAX_EDGES_PER_TILE: usize = 4096;
                        debug_assert!(edge_count < MAX_EDGES_PER_TILE, "bad tile at {current:?}, {edge_count} edges");

                        let first_edge = output.edges.push_slice(&self.edge_buffer).to_u32();
                        let edge_count = usize::min(edge_count, MAX_EDGES_PER_TILE) as u16;

                        self.edge_buffer.clear();

                        if !output.occlusion.occluded(current.x, current.y) {
                            output.mask_tiles.push(TileInstance {
                                position: TilePosition::new(current.x as u32, current.y as u32),
                                backdrop,
                                first_edge,
                                edge_count,
                                path_index: path_index.to_u32(),
                            }.encode());
                        }

                        current.x += 1;
                    }

                    let x_end = if current.y == tile.y {
                        tile.x.min(self.scissor_tiles.max.x as u16)
                    } else {
                        self.scissor_tiles.max.x as u16
                    };

                    let inside = match fill_rule {
                        FillRule::EvenOdd => backdrop % 2 != 0,
                        FillRule::NonZero => backdrop != 0,
                    };

                    if current.x < x_end && inside {
                        Self::fill_span(current.x, x_end, current.y, backdrop, pattern.is_opaque, path_index.to_u32(), output);
                    }

                    if current.y != tile.y{
                        // We moved to a new row of tiles.
                        if current.y >= self.scissor_tiles.max.y as u16 {
                            break;
                        }

                        backdrop = 0;
                        current = tile;
                        // println!("\n   * reset backdrop {current_tile:?}");
                    } else {
                        current = tile;
                    }
                }

                if evt.is_edge() {
                    self.edge_buffer.push(evt.payload());
                } else {
                    let winding = if evt.payload() == 0 { -1 } else { 1 };
                    backdrop += winding;
                    //println!("   * backdrop {winding:?} -> {backdrop:?}");
                }
            }

        }
    }

    fn generate_tiles_inverted(&mut self, fill_rule: FillRule, path_index: GpuBufferAddress, pattern: &BuiltPattern, output: &mut TilerOutput) {
        let max_x = self.scissor_tiles.max.x as u16;

        let mut events = std::mem::take(&mut self.events);

        for events in &mut events {
            events.sort_unstable();
            // Push a dummy backdrop out of view that will cause the current tile to be flushed
            // at the last iteration without having to replicate the logic out of the loop.
            events.push(Event::backdrop(0, u16::MAX, false));

            let mut current = TilePoint::new(0, 0);
            let mut backdrop: i16 = 0;

            for evt in events.iter() {
                let tile = evt.tile();
                //println!("    * {evt:?}");

                if current != tile {
                    let edge_count = self.edge_buffer.len();
                    if edge_count != 0 {
                        // This limit isn't necessary but it is useful to catch bugs. In practice there should
                        // never be this many edges in a single tile.
                        const MAX_EDGES_PER_TILE: usize = 4096;
                        debug_assert!(edge_count < MAX_EDGES_PER_TILE, "bad tile at {current:?}, {edge_count} edges");

                        let first_edge = output.edges.push_slice(&self.edge_buffer).to_u32();
                        let edge_count = usize::min(edge_count, MAX_EDGES_PER_TILE) as u16;

                        self.edge_buffer.clear();

                        if !output.occlusion.occluded(current.x, current.y) {
                            output.mask_tiles.push(TileInstance {
                                position: TilePosition::new(current.x as u32, current.y as u32),
                                backdrop,
                                first_edge,
                                edge_count,
                                path_index: path_index.to_u32(),
                            }.encode());
                        }

                        current.x += 1;
                    }
                }

                while current != tile {
                    let next_x = if current.y == tile.y {
                        tile.x.min(max_x)
                    } else {
                        max_x
                    };

                    let inside = !match fill_rule {
                        FillRule::EvenOdd => backdrop % 2 != 0,
                        FillRule::NonZero => backdrop != 0,
                    };

                    // Fill solid tiles if any, up to the new tile or the end of the current row.
                    if inside {
                        Self::fill_span(current.x, next_x, current.y, backdrop, pattern.is_opaque, path_index.to_u32(), output);
                    }

                    if next_x == max_x {
                        // Reached the end of a row, move to the next.
                        backdrop = 0;
                        current.x = 0;
                        current.y += 1;
                        // The dummy tile is the only one expected to be outside the visible
                        // area. No need to fill solid tiles
                        if current.y >= self.scissor_tiles.max.y as u16 {
                            break;
                        }
                    } else {
                        current.x = next_x;
                    }
                }

                if evt.is_edge() {
                    self.edge_buffer.push(evt.payload());
                } else {
                    let winding = if evt.payload() == 0 { -1 } else { 1 };
                    backdrop += winding;
                }
            }
        }

        self.events = events;
    }

    fn fill_span(
        mut x: u16,
        x_end: u16,
        y: u16,
        backdrop: i16,
        is_opaque: bool,
        path_index: u32,
        output: &mut TilerOutput,
    ) {
        // Fill solid tiles if any, up to the new tile or the end of the current row.
        while x < x_end {
            // Skip over occluded tiles.
            while x < x_end && !output.occlusion.test(x, y, is_opaque) {
                x += 1;
            }

            if x >= x_end {
                return;
            }

            // Begin a solid tile at `position`
            let mut position = TilePosition::new(x as u32, y as u32);
            x += 1;

            // Extend the solid tile until we reach x_end or an occluded
            // tile.
            while x < x_end && output.occlusion.test(x, y, is_opaque) {
                x += 1;
                position.extend();
            }

            // Add the (strectched) tile and start over if we haven't reached
            // x_end yet.
            let instance = TileInstance {
                position,
                backdrop,
                first_edge: 0,
                edge_count: 0,
                path_index,
            }.encode();
            let tiles = if is_opaque {
                output.opaque_tiles.push(instance);
            } else {
                output.mask_tiles.push(instance);
            };
        }
    }

    fn fill_span_no_occlusion(
        mut x: u16,
        x_end: u16,
        y: u16,
        backdrop: i16,
        is_opaque: bool,
        path_index: u32,
        output: &mut TilerOutput,
    ) {
        if x == x_end {
            return;
        }

        // Begin a solid tile at `position`
        let mut position = TilePosition::new(x as u32, y as u32);
        x += 1;

        // Extend the solid tile until we reach x_end or an occluded
        // tile.
        while x < x_end {
            x += 1;
            position.extend();
        }

        // Add the (strectched) tile and start over if we haven't reached
        // x_end yet.
        let instance = TileInstance {
            position,
            backdrop,
            first_edge: 0,
            edge_count: 0,
            path_index,
        }.encode();
        if is_opaque {
            output.opaque_tiles.push(instance);
        } else {
            output.mask_tiles.push(instance);
        }
    }

    pub fn fill_surface(
        &mut self,
        pattern: &BuiltPattern,
        opacity: f32,
        z_index: u32,
        render_task: RenderTaskAdress,
        output: &mut TilerOutput,
    ) {
        let path_index = output.paths.push(PathInfo {
            z_index,
            pattern_data: pattern.data,
            fill_rule: 0,
            opacity,
            render_task,
            scissor: [
                self.scissor.min.x as u32,
                self.scissor.min.y as u32,
                self.scissor.max.x as u32,
                self.scissor.max.y as u32,
            ],
        }.encode());

        for array in &mut self.events {
            array.clear();
        }

        for y in self.scissor_tiles.min.y..self.scissor_tiles.max.y {
            let x = self.scissor_tiles.max.x as u16;
            let y = y as  u16;
            let events = self.events(y as usize);
            events.push(Event::backdrop(0, y, true));
            events.push(Event::backdrop(x, y, false));
        }

        self.generate_tiles(FillRule::EvenOdd, false, path_index, pattern, output);
    }
}

#[derive(Copy, Clone, Debug)]
struct InstanceBounds {
    mask_tiles: u32,
    spans: u32,
}

fn check_bounds() -> bool {
    static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CHECK.get_or_init(|| std::env::var("TILING_CHECK_BOUNDS").is_ok())
}

pub(crate) static CHECKED_PATHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[derive(Copy, Clone, Debug)]
struct PathTileBox {
    min_x: i32,
    min_y: i32,
    edge_columns: u32,
    event_columns: u32,
    rows: u32,
}

#[derive(Copy, Clone, Debug, Default)]
struct TileCounts {
    /// Distinct tiles with events.
    tiles: u32,
    /// Distinct tiles with edges.
    edge_tiles: u32,
    /// Edge tiles whose right neighbor has no events.
    edge_tiles_before_gap: u32,
    /// Distinct rows with events.
    rows: u32,
}

/// Count the distinct tiles of sorted events in a single pass.
fn count_tiles_sorted(events: &[Event]) -> TileCounts {
    let mut counts = TileCounts::default();
    let mut i = 0;
    let mut prev_row = usize::MAX;
    while i < events.len() {
        let tile = events[i].tile_key();
        let mut has_edges = false;
        while i < events.len() && events[i].tile_key() == tile {
            has_edges |= events[i].is_edge();
            i += 1;
        }
        counts.tiles += 1;
        counts.edge_tiles += has_edges as u32;
        let row = tile >> 10;
        counts.rows += (row != prev_row) as u32;
        prev_row = row;
        if has_edges {
            // Sorted in row-major order, so the right neighbor, if present,
            // is the next tile.
            let x = tile & 0x3FF;
            let neighbor_has_events = x < 0x3FF && i < events.len() && events[i].tile_key() == tile + 1;
            counts.edge_tiles_before_gap += !neighbor_has_events as u32;
        }
    }
    counts
}

/// `count_tiles_sorted` for unsorted events, with a grid over the tile box
/// of the events (min corner and size). Returns None if the box has many more
/// tiles than there are events.
fn count_tiles_unsorted(events: &[Event], min: (u32, u32), size: (u32, u32), grid: &mut Vec<u32>) -> Option<TileCounts> {
    let (w, h) = size;
    let num_tiles = (w * h) as usize;
    if num_tiles > events.len() * 4 + 128 {
        return None;
    }
    // Bit 0: the tile has events, bit 1: the tile has edges.
    grid.clear();
    grid.resize(num_tiles, 0);
    for e in events {
        let key = e.tile_key() as u32;
        let (x, y) = ((key & 0x3FF) - min.0, (key >> 10) - min.1);
        grid[(y * w + x) as usize] |= 1 | (e.is_edge() as u32) << 1;
    }
    let mut counts = TileCounts::default();
    for row in grid.chunks_exact(w as usize) {
        let mut row_has_events = false;
        for (x, &t) in row.iter().enumerate() {
            row_has_events |= t != 0;
            counts.tiles += t & 1;
            let has_edges = t >> 1;
            counts.edge_tiles += has_edges;
            let neighbor_has_events = row.get(x + 1).map_or(false, |&n| n != 0);
            counts.edge_tiles_before_gap += has_edges & !neighbor_has_events as u32;
        }
        counts.rows += row_has_events as u32;
    }
    Some(counts)
}

/// Sort events by tile, with backdrops before edges within a tile.
///
/// Paths usually touch few tiles compared to their number of events, so
/// when the tile bounds of the events are small this does a counting sort
/// over the tiles of that rectangle instead of a comparison sort. Events
/// that share a tile and a type keep their relative order.
fn sort_events(events: &mut Vec<Event>, scratch: &mut Vec<Event>, counts: &mut Vec<u32>) {
    let mut min_x = u32::MAX;
    let mut max_x = 0;
    let mut min_y = u32::MAX;
    let mut max_y = 0;
    for evt in events.iter() {
        let key = (evt.0 >> 33) as u32;
        let x = key & 0x3FF;
        let y = key >> 10;
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }

    let w = max_x - min_x + 1;
    let h = max_y - min_y + 1;
    // Two buckets per tile: backdrops, then edges.
    let num_buckets = (w * h * 2) as usize;
    if num_buckets > events.len() * 4 + 128 {
        events.sort_unstable();
        return;
    }

    let bucket = |evt: &Event| -> usize {
        let key = (evt.0 >> 32) as u32;
        let x = (key >> 1) & 0x3FF;
        let y = key >> 11;
        (((y - min_y) * w + (x - min_x)) * 2 + (key & 1)) as usize
    };

    counts.clear();
    counts.resize(num_buckets, 0);
    for evt in events.iter() {
        counts[bucket(evt)] += 1;
    }

    let mut offset = 0;
    for count in counts.iter_mut() {
        let n = *count;
        *count = offset;
        offset += n;
    }

    scratch.clear();
    scratch.reserve(events.len());
    unsafe {
        let dst = scratch.as_mut_ptr();
        for evt in events.iter() {
            let idx = &mut counts[bucket(evt)];
            // The offsets are a prefix sum of the counts, so every index
            // is in 0..events.len().
            dst.add(*idx as usize).write(*evt);
            *idx += 1;
        }
        scratch.set_len(events.len());
    }

    std::mem::swap(events, scratch);
}

struct Scan {
    is_opaque: bool,
}

impl Scan {
    fn fill_span(&mut self, x0: u16, x1: u16, y: u16, backdrop: i16, output: &mut TilerOutput) {
        todo!();
    }
}

/// A sortable compressed event that encodes either a binned edge or a backdrop update.
///
/// The sort key (tile coordinates and the edge/backdrop flag) lives in the
/// high 32 bits and the payload in the low 32 bits, so sorting events as
/// plain integers groups them by tile with backdrops before edges. The
/// payload takes part in the comparison, which is fine: the relative order
/// of edges within a tile and of backdrops on the same tile does not matter.
/// Write the events of a path into the compute input as 32-bit keys
/// followed by the edges.
///
/// A key is `tile << 11 | is_edge << 10 | low`, with `tile` the 20-bit tile
/// key, so that keys sort like the events. `low` is the winding code of a
/// backdrop and, for an edge of a path sorted on the GPU, the index of the
/// edge among the path's edges in binning order. Since such a path has at
/// most `MAX_GPU_SORTED_EVENTS` events, the index fits in 10 bits.
///
/// Edges follow the keys: one per edge in binning order for paths sorted on
/// the GPU, one per event (zero for backdrops) in the order of the keys for
/// presorted paths. The keys of presorted paths are sorted, except for the
/// paths of the global GPU sort (`global_sort.wgsl`), which sorts them and
/// the edges in place. Returns the number of edge events.
fn push_compute_events(
    events: &[Event],
    presorted: bool,
    scratch: &mut Vec<u32>,
    output: &mut ComputeTilingInput,
) -> u32 {
    debug_assert!(presorted || events.len() <= MAX_GPU_SORTED_EVENTS);
    let n = events.len();
    scratch.clear();
    scratch.reserve(n * 2);
    // Safety: the loops below write `n * 2` words or, for paths sorted on
    // the GPU, the `n + edge_count` words that are read.
    let keys = scratch.as_mut_ptr();
    let edges = unsafe { keys.add(n) };
    let mut edge_count = 0;
    if presorted {
        for (i, e) in events.iter().enumerate() {
            let key = (e.0 >> 32) as u32;
            let is_edge = key & 1;
            let payload = e.0 as u32;
            let edge_mask = is_edge.wrapping_neg();
            unsafe {
                *keys.add(i) = ((key >> 1) << 11) | (is_edge << 10) | (payload & !edge_mask);
                *edges.add(i) = payload & edge_mask;
            }
            edge_count += is_edge as usize;
        }
    } else {
        for (i, e) in events.iter().enumerate() {
            let key = (e.0 >> 32) as u32;
            let is_edge = key & 1;
            let payload = e.0 as u32;
            let edge_mask = is_edge.wrapping_neg();
            let low = (payload & !edge_mask) | (edge_count as u32 & edge_mask);
            unsafe {
                *keys.add(i) = ((key >> 1) << 11) | (is_edge << 10) | low;
                // Backdrops write past the edges and get overwritten.
                *edges.add(edge_count) = payload;
            }
            edge_count += is_edge as usize;
        }
    }
    unsafe { scratch.set_len(if presorted { 2 * n } else { n + edge_count }) };
    output.push_words(scratch);
    output.event_count += n as u32;

    edge_count as u32
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Event(u64);

impl Event {
    fn edge(tx: u16, ty: u16, edge: [u8; 4]) -> Self {
        let key = 1 | ((tx as u64) << 1) | ((ty as u64) << 11);
        Event((key << 32) | u32::from_ne_bytes(edge) as u64)
    }

    /// An edge event from `[x0, y0, x1, y1]`, or from `[x1, y1, x0, y0]`
    /// if `reversed` is true. Swapping the endpoints is a 16 bit rotation of
    /// the payload, which avoids branching on `reversed`.
    #[inline(always)]
    fn oriented_edge(tx: u16, ty: u16, edge: [u8; 4], reversed: bool) -> Self {
        let key = 1 | ((tx as u64) << 1) | ((ty as u64) << 11);
        let payload = u32::from_ne_bytes(edge).rotate_left(16 * reversed as u32);
        Event((key << 32) | payload as u64)
    }

    fn backdrop(tx: u16, ty: u16, positive: bool) -> Self {
        let key = ((tx as u64) << 1) | ((ty as u64) << 11);
        Event((key << 32) | positive as u64)
    }

    /// A backdrop event that does not change the winding number. Only the
    /// compute scan understands it.
    fn row_start(tx: u16, ty: u16) -> Self {
        let key = ((tx as u64) << 1) | ((ty as u64) << 11);
        Event((key << 32) | 2)
    }

    /// The tile coordinates as a 20-bit key: x | y << 10.
    fn tile_key(&self) -> usize {
        ((self.0 >> 33) & 0xFFFFF) as usize
    }

    fn is_edge(&self) -> bool {
        self.0 & (1 << 32) != 0
    }

    fn payload(&self) -> u32 {
        self.0 as u32
    }

    fn tile(&self) -> TilePoint {
        TilePoint::new(
            ((self.0 >> 33) & 0x3FF) as u16,
            ((self.0 >> 43) & 0x3FF) as u16,
        )
    }
}

impl std::fmt::Debug for Event {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        let tile = self.tile();
        if self.is_edge() {
            write!(f, "Edge at {tile:?}")
        } else {
            write!(f, "Backdrop at {tile:?}")
        }
    }
}

#[test]
fn event() {
    let e1 = Event::edge(1, 3, [0, 0, 255, 50]);
    let e2 = Event::edge(2, 3, [0, 0, 255, 50]);
    let e3 = Event::edge(0b1111111111, 0b1101010101, [0, 1, 2, 3]);
    let b1 = Event::backdrop(1, 3, true);
    let b2 = Event::backdrop(2, 3, true);
    assert_eq!(e1.tile().to_tuple(), (1, 3));
    assert_eq!(e2.tile().to_tuple(), (2, 3));
    assert_eq!(e3.tile().to_tuple(), (0b1111111111, 0b1101010101));
    assert_eq!(b1.tile().to_tuple(), (1, 3));
    assert_eq!(b2.tile().to_tuple(), (2, 3));
    let mut v = vec![e3, e2, e1, b2, b1];
    v.sort_unstable();
    assert_eq!(v, vec![b1, e1, b2, e2, e3]);
}

#[test]
fn sort_events_matches_sort_unstable() {
    // Small xorshift so that the test doesn't need a dependency.
    let mut seed: u32 = 0x9E3779B9;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };

    let mut scratch = Vec::new();
    let mut counts = Vec::new();
    // Tile ranges small enough for the counting sort and large enough for
    // the fallback.
    for (range_x, range_y, len) in [(1, 1, 10), (3, 2, 30), (5, 5, 200), (40, 30, 20), (1000, 1000, 50)] {
        let mut events = Vec::new();
        for _ in 0..len {
            let x = (100 + rand() % range_x) as u16 & 0x3FF;
            let y = (50 + rand() % range_y) as u16 & 0x3FF;
            events.push(if rand() % 4 == 0 {
                Event::backdrop(x, y, rand() % 2 == 0)
            } else {
                Event::edge(x, y, rand().to_ne_bytes())
            });
        }

        let mut expected = events.clone();
        expected.sort_unstable();
        sort_events(&mut events, &mut scratch, &mut counts);

        // Only the order of the keys is guaranteed.
        let keys = |v: &[Event]| v.iter().map(|e| e.0 >> 32).collect::<Vec<_>>();
        assert_eq!(keys(&events), keys(&expected));
        events.sort_unstable();
        assert_eq!(events, expected);
    }
}

pub struct TilerOutput<'l> {
    pub paths: GpuBufferWriter<'l>,
    pub edges: GpuBufferWriter<'l>,
    pub opaque_tiles: GpuStreamWriter<'l> ,
    pub mask_tiles: Vec<EncodedTileInstance>,
    pub occlusion: OcclusionBuffer,
}

impl<'l> TilerOutput<'l> {
    pub fn new(
        paths: GpuBufferWriter<'l>,
        edges: GpuBufferWriter<'l>,
        opaque_tiles: GpuStreamWriter<'l> ,
    ) -> Self {
        TilerOutput {
            paths,
            edges,
            opaque_tiles,
            mask_tiles: Vec::new(),
            occlusion: OcclusionBuffer::disabled(),
        }
    }

    pub fn clear(&mut self) {
    }

    pub fn is_empty(&self) -> bool {
        self.edges.pushed_bytes() == 0
            && self.mask_tiles.is_empty()
            && self.opaque_tiles.pushed_bytes() == 0
    }
}

pub type EncodedEdge = u32;

// Note: The type to use for the memory layout/footprint on GPU is
// EncodedTileInstance.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct TileInstance {
    position: TilePosition,
    first_edge: u32,
    edge_count: u16,
    backdrop: i16,
    path_index: u32,
}

pub type EncodedTileInstance = [u32; 4];

impl TileInstance {
    pub fn encode(self) -> EncodedTileInstance {
        [
            self.position.to_u32(),
            self.first_edge,
            (self.edge_count as u32) << 16 | (self.backdrop as i32 + 128) as u32,
            self.path_index,
        ]
    }

    pub fn decode(data: EncodedTileInstance) -> Self {
        TileInstance {
            position: TilePosition(data[0]),
            first_edge: data[1],
            edge_count: (data[2] >> 16) as u16,
            backdrop: ((data[2] & 0xFFFF) as i32 - 128) as i16,
            path_index: data[3],
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct PathInfo {
    pub z_index: u32,
    pub pattern_data: u32,
    pub fill_rule: u16,
    pub opacity: f32,
    pub render_task: RenderTaskAdress,

    // TODO: this can be [u16;4]
    pub scissor: [u32; 4],
}

pub(crate) type EncodedPathInfo = [u32; 8];

impl PathInfo {
    pub fn encode(&self) -> EncodedPathInfo {
        [
            self.z_index,
            self.pattern_data,
            (self.fill_rule as u32) << 16 | (self.opacity.max(0.0).min(1.0) * 65535.0) as u32,
            self.render_task.to_u32(),
            self.scissor[0],
            self.scissor[1],
            self.scissor[2],
            self.scissor[3],
        ]
    }

    pub fn decode(data: EncodedPathInfo) -> Self {
        PathInfo {
            z_index: data[0],
            pattern_data: data[1],
            fill_rule: (data[2] >> 16) as u16,
            opacity: (data[2] & 0xFFFF) as f32 / 65535.0,
            render_task: RenderTaskAdress::from_u32(data[3]),
            scissor: [data[4], data[5], data[6], data[7]],
        }
    }
}

struct PanicLogger<'l, T: std::fmt::Debug> {
    _msg: &'l str,
    _payload: T,
}

impl<'l, T: std::fmt::Debug> PanicLogger<'l, T> {
    #[inline]
    pub fn new(_msg: &'l str, _payload: T) -> Self {
        PanicLogger {
            _msg,
            _payload,
        }
    }
}

impl<'l, T: std::fmt::Debug> Drop for PanicLogger<'l, T> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if std::thread::panicking() {
            println!("{} {:?}", self._msg, self._payload);
        }
    }
}


#[test]
fn size_of() {
    assert_eq!(std::mem::size_of::<TileInstance>(), 16);
}

#[test]
fn local_coord_round_trip() {
    // How tile.wgsl reads a coordinate back out of the rgba8 unorm edge texture.
    fn decode(byte: u8) -> f32 {
        byte as f32 / 255.0 * (255.0 / EDGE_UNITS_PER_PIXEL as f32)
    }

    let tile_bottom = EDGE_UNITS_PER_TILE as u8;

    // Pixel boundaries and pixel centers, including the two sides of the tile, are
    // encoded exactly. The shader's float decoding can still be off by one ulp.
    let units_per_pixel = UNITS_PER_TILE / TILE_SIZE;
    for half_pixels in 0..=(TILE_SIZE * 2) {
        let units = half_pixels * units_per_pixel / 2;
        let byte = encode_local_coord(units);
        assert_eq!(byte as i32, half_pixels * EDGE_UNITS_PER_PIXEL / 2, "{units} units");
        let error = (decode(byte) - half_pixels as f32 * 0.5).abs();
        assert!(error <= 1e-6, "{units} units: off by {error} px");
    }

    // encode_local_coord_f32 casts without checking, so it has to bring every
    // input into range first, including the ones that are not a number.
    assert_eq!(encode_local_coord_f32(0.0), 0);
    assert_eq!(encode_local_coord_f32(UNITS_PER_TILE_F32), tile_bottom);
    assert_eq!(encode_local_coord_f32(-0.5), 0);
    assert_eq!(encode_local_coord_f32(-1000.0), 0);
    assert_eq!(encode_local_coord_f32(1000.0), tile_bottom);
    assert_eq!(encode_local_coord_f32(f32::NAN), 0);
    assert_eq!(encode_local_coord_f32(f32::NEG_INFINITY), 0);
    assert_eq!(encode_local_coord_f32(f32::INFINITY), tile_bottom);
    for units in 0..=UNITS_PER_TILE {
        assert_eq!(
            encode_local_coord_f32(units as f32),
            encode_local_coord(units),
            "{units} units",
        );
    }

    // Everything in between lands on the nearest encoded position, so it is off
    // by at most half of the spacing between them.
    let tiler_unit = TILE_SIZE_F32 / UNITS_PER_TILE_F32;
    // Half the spacing, plus a little slack: a position exactly halfway between two
    // representable ones sits right on the bound.
    let max_error = 0.5 / EDGE_UNITS_PER_PIXEL as f32 + 1e-5;
    for units in 0..=UNITS_PER_TILE {
        let error = (decode(encode_local_coord(units)) - units as f32 * tiler_unit).abs();
        assert!(error <= max_error, "{units} units: off by {error} px");
    }
}
/*
#[test]
fn tiler2_svg() {
    use core::path::Builder;
    use core::gpu::shader::ShaderPatternId;
    use core::BindingsId;

    let mut path = Builder::new();
    path.begin(point(10.0, 0.0));
    //path.line_to(point(50.0, 100.0));
    path.cubic_bezier_to(point(100.0, 0.0), point(100.0, 100.0), point(10.0, 100.0));
    path.end(true);

    let path = path.build();

    let mut tiler = Tiler::new();
    tiler.begin_target(SurfaceIntRect {
        min: point(0, 0),
        max: point(800, 600),
    });

    let options = FillOptions {
        fill_rule: FillRule::EvenOdd,
        inverted: false,
        z_index: 0,
        tolerance: 0.25,
        opacity: 1.0,
        transform: None,
    };

    let pattern = BuiltPattern {
        data: 0,
        shader: ShaderPatternId::from_index(0),
        bindings: BindingsId::NONE,
        is_opaque: true,
        blend_mode: core::gpu::shader::BlendMode::None,
        can_stretch_horizontally: true,
        favor_prerendering: false,
    };

    let mut output = TilerOutput::new();

    tiler.fill_path(path.iter(), &options, &pattern, &mut output);

    use svg_fmt::*;

    let s = 100.0;
    let tile_style = Style {
        fill: Fill::Color(Color { r: 220, g: 220, b: 220, }),
        stroke: Stroke::Color(Color { r: 150, g: 200, b: 220, }, s * 0.01),
        opacity: 1.0,
        stroke_opacity: 1.0,
    };
    let solid_tile_style = Style {
        fill: Fill::Color(Color { r: 150, g: 150, b: 220, }),
        stroke: Stroke::Color(Color { r: 150, g: 200, b: 220, }, s * 0.01),
        opacity: 0.7,
        stroke_opacity: 1.0,
    };
    println!("xxxx{}", BeginSvg { w: s * 10.0, h: s * 10.0 });
    for tile in output.mask_tiles {
        let tile = TileInstance::decode(tile);
        let x = s * (tile.position.x() as f32);
        let y = s * (tile.position.y() as f32);
        let w = s * (1.0 + tile.position.extension() as f32);
        let h = s * (1.0);
        println!("xxxx{}", Rectangle { x, y, w, h, border_radius: 0.0, style: tile_style });
        let edges_start = tile.first_edge as usize;
        let edges_end = edges_start + tile.edge_count as usize;
        println!("edges: {edges_start}..{edges_end}");
        for edge in &output.edges[edges_start..edges_end] {
            let [x1, y1, x2, y2] = unsafe { std::mem::transmute::<u32, [u8;4]>(*edge) };
            let x1 = x + s * x1 as f32 / EDGE_UNITS_PER_TILE as f32;
            let y1 = y + s * y1 as f32 / EDGE_UNITS_PER_TILE as f32;
            let x2 = x + s * x2 as f32 / EDGE_UNITS_PER_TILE as f32;
            let y2 = y + s * y2 as f32 / EDGE_UNITS_PER_TILE as f32;
            println!("   - {x1} {y1}  {x2} {y2}");
            println!("xxxx    {}", LineSegment { x1, y1, x2, y2, color: Color { r: 250, g: 50, b: 70, }, width: s * 0.05 });
        }
    }
    for tile in output.opaque_tiles {
        let tile = TileInstance::decode(tile);
        let x = s * (tile.position.x() as f32);
        let y = s * (tile.position.y() as f32);
        let w = s * (1.0 + tile.position.extension() as f32);
        let h = s * (1.0);
        println!("xxxx{}", Rectangle { x, y, w, h, border_radius: 0.0, style: solid_tile_style });
    }
    println!("xxxx{}", EndSvg);
}
#[cfg(test)]
fn test_segment(from: Point, to: Point) {
    let seg = LineSegment { from: point(-526043.7, 1466.5547), to: point(-526063.0, 395.3828) };

    use core::path::Builder;
    use core::gpu::shader::ShaderPatternId;
    use core::BindingsId;

    let mut path = Builder::new();
    path.begin(from);
    path.line_to(to);
    path.line_to(from + vector(100.0, 0.0));
    path.end(true);

    let path = path.build();


    let mut tiler = Tiler::new();
    tiler.begin_target(SurfaceIntRect {
        min: point(0, 0),
        max: point(800, 600),
    });

    let options = FillOptions {
        fill_rule: FillRule::EvenOdd,
        inverted: false,
        z_index: 0,
        tolerance: 0.25,
        opacity: 1.0,
        transform: None,
    };

    let pattern = BuiltPattern {
        data: 0,
        shader: ShaderPatternId::from_index(0),
        bindings: BindingsId::NONE,
        is_opaque: true,
        blend_mode: core::gpu::shader::BlendMode::None,
        can_stretch_horizontally: true,
        favor_prerendering: false,
    };

    let mut output = TilerOutput::new();

    tiler.fill_path(path.iter(), &options, &pattern, &mut output);

}

#[test]
fn segment_01() {
    test_segment(point(-526043.7, 1466.5547), point(-526063.0, 395.3828))
}

#[test]
fn segment_02() {
    test_segment(point(330.918, -0.04), point(331.346, -0.85275))
}
*/

#[test]
fn count_tiles_unsorted_matches_sorted() {
    let mut seed: u32 = 0x1234567;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };

    let mut grid = Vec::new();
    for (range_x, range_y, len) in [(1, 1, 10), (3, 2, 30), (5, 5, 200), (8, 6, 20), (34, 3, 100)] {
        let mut events = Vec::new();
        for _ in 0..len {
            let x = (990 + rand() % range_x) as u16;
            let y = (50 + rand() % range_y) as u16;
            events.push(if rand() % 4 == 0 {
                Event::backdrop(x, y, rand() % 2 == 0)
            } else {
                Event::edge(x, y, rand().to_ne_bytes())
            });
        }
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for e in &events {
            let t = e.tile();
            x0 = x0.min(t.x as u32);
            x1 = x1.max(t.x as u32);
            y0 = y0.min(t.y as u32);
            y1 = y1.max(t.y as u32);
        }
        let c = count_tiles_unsorted(&events, (x0, y0), (x1 - x0 + 1, y1 - y0 + 1), &mut grid).unwrap();
        events.sort_unstable();
        let e = count_tiles_sorted(&events);
        assert_eq!(
            (c.tiles, c.edge_tiles, c.edge_tiles_before_gap, c.rows),
            (e.tiles, e.edge_tiles, e.edge_tiles_before_gap, e.rows),
        );
    }
}
