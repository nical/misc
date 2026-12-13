// Sorts and scans the events produced by the CPU binning step, producing the
// edge texture and the tile instances consumed by tile.wgsl.
//
// An event is a u32 key: bits 11..20 hold the tile's x coordinate, bits
// 21..30 its y coordinate, and bit 10 is set for edges. Bits 0..9 hold the
// winding of backdrops (0: -1, 1: +1, 2: 0) and, for the edges of a path that
// isn't presorted, the index of the edge in the path's edge list.
//
// A path's edges (packed in a u32) follow its event keys in the events
// buffer: one per edge for the paths sorted on the GPU, one per event in
// sorted order for presorted paths.
//
// Sorting by key groups the events per tile with tiles in row-major order,
// and backdrops before edges within a tile. See `push_compute_events` in
// tiler.rs.
//
// A group of GROUP_SIZE threads processes one path, so a workgroup processes
// WG_SIZE / GROUP_SIZE paths. The group size is read per workgroup from a
// table in `path_list`, so that paths of different group sizes share a
// dispatch. `params` selects the table: entry i holds the first path_list
// index of workgroup i, then its path count | log2(group size) << 16.
//
// Each path writes its instances into a range reserved on the CPU using an
// upper bound of its instance count. Unused slots are filled with null
// instances that the vertex shader discards. With `params.opaque_mode`, the
// opaque instances are allocated in their batch's opaque range through the
// batch's indirect draw arguments instead, so the opaque range has no null
// instances. Their order is then the order of the allocations, which is only
// correct with the depth buffer.
//
// The order of instances within a path does not matter because a path's
// tiles don't overlap, but paths of a batch must be drawn in order.

const WG_SIZE: u32 = 128u;
const MAX_GROUPS: u32 = 16u;
// Must match MAX_GPU_SORTED_EVENTS in compute.rs.
const MAX_SORTED_EVENTS: u32 = 1024u;
// Must match the edge texture width in tile.wgsl.
const EDGE_TEXTURE_WIDTH: u32 = 2048u;
const NULL_INSTANCE: u32 = 0xFFFFFFFFu;

// Must match the COMPUTE_PATH_* flags in compute.rs.
const PATH_NON_ZERO: u32 = 1u;
const PATH_INVERTED: u32 = 2u;
const PATH_OPAQUE: u32 = 4u;
const PATH_PRESORTED: u32 = 8u;

struct Path {
    event_offset: u32,
    event_count: u32,
    // In instances.
    mask_offset: u32,
    mask_capacity: u32,
    opaque_offset: u32,
    opaque_capacity: u32,
    // Address of the PathInfo in the path texture.
    path_index: u32,
    flags: u32,
    // Exclusive upper bound of the scissor rect in tiles: x | y << 16.
    max_tiles: u32,
    // Index of the path's first event in the edge texture.
    edge_base: u32,
    // Index of the path's batch.
    batch: u32,
    _pad2: u32,
};

struct Batch {
    first_path: u32,
    path_count: u32,
    // Start of the batch's instance ranges.
    mask_offset: u32,
    opaque_offset: u32,
};

struct Params {
    // Start of the workgroup table in path_list, and its number of entries.
    table_start: u32,
    workgroup_count: u32,
    _pad: u32,
    // 1 appends the opaque instances through the batch's indirect draw
    // instead of the path's reserved range, 2 does the same from the end of
    // the batch's range downwards, through first_instance.
    opaque_mode: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> paths: array<Path>;
@group(0) @binding(2) var<storage, read_write> events: array<u32>;
@group(0) @binding(3) var<storage, read_write> instances: array<vec4u>;
@group(0) @binding(4) var edge_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var<storage, read> batches: array<Batch>;
// One DrawIndexedIndirectArgs per batch, for its opaque instances. The
// instance count is incremented with `opaque_mode`.
@group(0) @binding(6) var<storage, read_write> draw_args: array<atomic<u32>>;
// Indices into `paths`, followed by the workgroup table.
@group(0) @binding(7) var<storage, read> path_list: array<u32>;

// Each group sorts in its own slice of MAX_SORTED_EVENTS / groups events.
var<workgroup> sorted: array<u32, MAX_SORTED_EVENTS>;
var<workgroup> sort_size: u32;

// Per-thread summaries for the row backdrop scan.
var<workgroup> chunk_first_row: array<u32, WG_SIZE>;
var<workgroup> chunk_last_row: array<u32, WG_SIZE>;
var<workgroup> chunk_tail_winding: array<i32, WG_SIZE>;
var<workgroup> chunk_flags: array<u32, WG_SIZE>;
var<workgroup> chunk_carry: array<i32, WG_SIZE>;

var<workgroup> mask_count: array<atomic<u32>, MAX_GROUPS>;
var<workgroup> opaque_count: array<atomic<u32>, MAX_GROUPS>;

// Where load_event reads from.
var<private> event_offset: u32;
var<private> sorted_base: u32;
var<private> events_in_workgroup_memory: bool;

// The workgroup's group size and its range of path_list.
var<private> wg_log2: u32;
var<private> wg_first: u32;
var<private> wg_groups: u32;
var<workgroup> wg_entry: vec2u;
var<private> sg_size: u32;

fn group_log2() -> u32 { return wg_log2; }
fn group_size() -> u32 { return 1u << group_log2(); }
fn group_count() -> u32 { return WG_SIZE >> group_log2(); }
fn local_id(tid: u32) -> u32 { return tid & (group_size() - 1u); }
fn group_id(tid: u32) -> u32 { return tid >> group_log2(); }
fn sort_slice_size() -> u32 { return (MAX_SORTED_EVENTS / WG_SIZE) << group_log2(); }

fn load_event(idx: u32) -> u32 {
    if events_in_workgroup_memory {
        return sorted[sorted_base + idx];
    }
    return events[event_offset + idx];
}

fn event_tile(e: u32) -> u32 { return e >> 11u; }
fn event_x(e: u32) -> u32 { return (e >> 11u) & 0x3FFu; }
fn event_row(e: u32) -> u32 { return e >> 21u; }
fn event_is_edge(e: u32) -> bool { return (e & 0x400u) != 0u; }
fn event_low(e: u32) -> u32 { return e & 0x3FFu; }
fn event_winding(e: u32) -> i32 {
    if event_is_edge(e) { return 0; }
    let w = event_low(e);
    if w == 0u { return -1; }
    if w == 1u { return 1; }
    return 0;
}

// The packed edge of the edge event at sorted index `idx`.
fn load_edge(path: Path, e: u32, idx: u32) -> u32 {
    var slot = idx;
    if (path.flags & PATH_PRESORTED) == 0u {
        slot = event_low(e);
    }
    return events[path.event_offset + path.event_count + slot];
}

fn next_pow2(n: u32) -> u32 {
    var x = max(n, 1u) - 1u;
    x |= x >> 1u;
    x |= x >> 2u;
    x |= x >> 4u;
    x |= x >> 8u;
    x |= x >> 16u;
    return x + 1u;
}

fn is_gpu_sorted(path: Path) -> bool {
    return (path.flags & PATH_PRESORTED) == 0u
        && path.event_count <= sort_slice_size();
}

// Loads the path of the calling thread's group. Groups past the end of the
// list get an empty path, so that they still reach the barriers.
fn load_group_path(tid: u32) -> Path {
    let g = group_id(tid);
    var path: Path;
    if g < wg_groups {
        path = paths[path_list[wg_first + g]];
    }
    return path;
}

// Sets up the workgroup's group size and path range. Returns false for the
// workgroups past the end of the dispatch. Must be called in uniform control
// flow.
fn init_workgroup(tid: u32, wid: vec3u, nwg: vec3u) -> bool {
    let w = wid.x + wid.y * nwg.x;
    if w >= params.workgroup_count {
        return false;
    }
    if tid == 0u {
        let i = params.table_start + w * 2u;
        wg_entry = vec2u(path_list[i], path_list[i + 1u]);
    }
    let entry = workgroupUniformLoad(&wg_entry);
    wg_first = entry.x;
    wg_groups = entry.y & 0xFFFFu;
    wg_log2 = entry.y >> 16u;
    return true;
}

// Sorts each group's events into its slice of workgroup memory, by key only
// (see subgroup_sort). Must be called in uniform control flow.
fn sort_events(tid: u32, path: Path) {
    let sortable = is_gpu_sorted(path);

    // The loop bounds must be uniform: sort every slice with the size of the
    // largest one.
    if tid == 0u {
        var size = 1u;
        for (var g = 0u; g < wg_groups; g++) {
            let p = paths[path_list[wg_first + g]];
            if is_gpu_sorted(p) {
                size = max(size, next_pow2(p.event_count));
            }
        }
        sort_size = size;
    }
    let size = workgroupUniformLoad(&sort_size);

    subgroup_sort(local_id(tid), sortable, path, size);
    events_in_workgroup_memory = sortable;
}

// Compare-exchange of two events of a thread's block.
fn block_cx(v: ptr<function, array<u32, 8>>, a: u32, b: u32, ascending: bool) {
    let x = (*v)[a];
    let y = (*v)[b];
    if (x > y) == ascending {
        (*v)[a] = y;
        (*v)[b] = x;
    }
}

// Bitonic sort of each group's events in registers: each thread holds a
// block of `b` consecutive events. Steps within a block are compare-exchanges
// in registers, steps across blocks exchange with the partner thread through
// subgroup shuffles, or through workgroup memory if the partner is in another
// subgroup. The lanes of a subgroup must be consecutive invocations. Writes
// the sorted events into the group's slice of workgroup memory. Must be
// called in uniform control flow.
fn subgroup_sort(lt: u32, sortable: bool, path: Path, size: u32) {
    let gs = group_size();
    let total = max(size, gs);
    // Elements per thread, annot be greater than 8.
    let b = total >> group_log2();
    let n = select(0u, path.event_count, sortable);
    let first = lt * b;

    var v: array<u32, 8>;
    // Initialize the local array.
    for (var c = 0u; c < 8u; c++) {
        let i = first + c;
        if c < b && i < n {
            v[c] = events[path.event_offset + i];
        } else {
            // Pad elements outside of the range that we care about
            // with 0xFFFFFFFFu which will be sorted to the end.
            v[c] = 0xFFFFFFFFu;
        }
    }

    // k is the size of the sub-sequence that the sort is currently merging.
    for (var k = 2u; k <= total; k = k << 1u) {
        // j is the half-size of the current level of the merge recursing, used
        // as the distance between the values being compared.
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            // If the distance between the elements being compared (the partners)
            // is greater than b, then they are not in the same thread and we
            // will have to use subgroup operations to do the swap accross threads.
            if j >= b {
                // The partner is in another thread's block.
                let lane_mask = j / b;
                let lower = (first & j) == 0u;
                let ascending = (first & k) == 0u;
                let keep_min = lower == ascending;
                if lane_mask < sg_size {
                    for (var c = 0u; c < 8u; c++) {
                        if c < b {
                            let other = subgroupShuffleXor(v[c], lane_mask);
                            v[c] = select(max(v[c], other), min(v[c], other), keep_min);
                        }
                    }
                } else {
                    // The partner is in another subgroup.
                    for (var c = 0u; c < 8u; c++) {
                        if c < b {
                            sorted[sorted_base + first + c] = v[c];
                        }
                    }
                    workgroupBarrier();
                    for (var c = 0u; c < 8u; c++) {
                        if c < b {
                            let other = sorted[sorted_base + (first ^ j) + c];
                            v[c] = select(max(v[c], other), min(v[c], other), keep_min);
                        }
                    }
                    workgroupBarrier();
                }
            } else {
                // The partner is within this thread's block.
                // Within the block: j is 1, 2 or 4, and k may be smaller
                // than the block.
                if j == 4u {
                    for (var c = 0u; c < 4u; c++) {
                        block_cx(&v, c, c + 4u, ((first + c) & k) == 0u);
                    }
                } else if j == 2u {
                    for (var c = 0u; c < 8u; c++) {
                        if (c & 2u) == 0u && c + 2u < b {
                            block_cx(&v, c, c + 2u, ((first + c) & k) == 0u);
                        }
                    }
                } else {
                    for (var c = 0u; c < 8u; c += 2u) {
                        if c + 1u < b {
                            block_cx(&v, c, c + 1u, ((first + c) & k) == 0u);
                        }
                    }
                }
            }
        }
    }

    for (var c = 0u; c < 8u; c++) {
        if c < b {
            sorted[sorted_base + first + c] = v[c];
        }
    }
    workgroupBarrier();
}

// Splits the events into one contiguous chunk per thread of the group, moved
// forward so that a tile's events are never split between two chunks.
fn chunk_start(t: u32, n: u32) -> u32 {
    if t >= group_size() {
        return n;
    }
    let l = group_log2();
    // equivalent to s = floor(n * t / gs)
    var s = (n >> l) * t + (((n & (group_size() - 1u)) * t) >> l);
    if s == 0u {
        return 0u;
    }
    let tile = event_tile(load_event(s - 1u));
    while s < n && event_tile(load_event(s)) == tile {
        s += 1u;
    }
    return s;
}

fn is_inside(backdrop: i32, flags: u32) -> bool {
    var inside: bool;
    if (flags & PATH_NON_ZERO) != 0u {
        inside = backdrop != 0;
    } else {
        inside = (backdrop % 2) != 0;
    }
    if (flags & PATH_INVERTED) != 0u {
        inside = !inside;
    }
    return inside;
}

fn encode_tile(x: u32, y: u32, extend: u32, first_edge: u32, edge_count: u32, backdrop: i32, path_index: u32) -> vec4u {
    return vec4u(
        (extend << 20u) | (x << 10u) | y,
        first_edge,
        (min(edge_count, 0xFFFFu) << 16u) | (u32(backdrop + 128) & 0xFFFFu),
        path_index,
    );
}

// Chunk summary flags.
const CHUNK_NON_EMPTY: u32 = 1u;
// All of the chunk's events are on the same row.
const CHUNK_SINGLE_ROW: u32 = 2u;

// Computes chunk_carry from the chunk summaries: the sum of the windings of
// the previous chunks of the group on the row the chunk starts with.
fn compute_carry(tid: u32) {
    let lt = local_id(tid);

    // Inclusive Hillis-Steele scan of the summaries. Combining an earlier
    // summary A with a later one B adds A's tail to B's if B is on a single
    // row that is A's last row.
    let own_first_row = chunk_first_row[tid];
    for (var d = 1u; d < group_size(); d = d << 1u) {
        var a_flags = 0u;
        var a_first = 0u;
        var a_last = 0u;
        var a_tail = 0;
        if lt >= d {
            a_flags = chunk_flags[tid - d];
            a_first = chunk_first_row[tid - d];
            a_last = chunk_last_row[tid - d];
            a_tail = chunk_tail_winding[tid - d];
        }
        workgroupBarrier();
        let b_flags = chunk_flags[tid];
        if (a_flags & CHUNK_NON_EMPTY) != 0u {
            if (b_flags & CHUNK_NON_EMPTY) == 0u {
                chunk_flags[tid] = a_flags;
                chunk_first_row[tid] = a_first;
                chunk_last_row[tid] = a_last;
                chunk_tail_winding[tid] = a_tail;
            } else {
                let joined = (b_flags & CHUNK_SINGLE_ROW) != 0u && chunk_first_row[tid] == a_last;
                if joined {
                    chunk_tail_winding[tid] += a_tail;
                    chunk_flags[tid] = CHUNK_NON_EMPTY | (a_flags & CHUNK_SINGLE_ROW);
                } else {
                    chunk_flags[tid] = CHUNK_NON_EMPTY;
                }
                chunk_first_row[tid] = a_first;
            }
        }
        workgroupBarrier();
    }

    // The carry is the inclusive result of the previous chunk.
    var carry = 0;
    if lt > 0u {
        let prev = tid - 1u;
        if (chunk_flags[prev] & CHUNK_NON_EMPTY) != 0u && chunk_last_row[prev] == own_first_row {
            carry = chunk_tail_winding[prev];
        }
    }
    workgroupBarrier();
    chunk_carry[tid] = carry;
    workgroupBarrier();
}

// Scans each group's sorted events.
//
// Writes the edges into the edge texture and the instances at `mask_base`
// and `opaque_base`. With `indirect_opaque` (see `Params::opaque_mode`), the
// opaque instances go at `opaque_base` plus a slot allocated from the batch's
// opaque draw arguments. The instance counts end up in mask_count and
// opaque_count. The lanes of a subgroup must be consecutive invocations. Must
// be called in uniform control flow.
fn scan(
    tid: u32,
    path: Path,
    mask_base: u32,
    opaque_base: u32,
    indirect_opaque: u32,
) {
    let lt = local_id(tid);
    let gid = group_id(tid);
    let n = path.event_count;
    // The end of a chunk is the start of the next one, read from the next
    // lane when it is in the same subgroup.
    let start = chunk_start(lt, n);
    let next_start = subgroupShuffleDown(start, 1u);
    let lane = tid & (sg_size - 1u);
    var end = n;
    if lt + 1u < group_size() {
        if lane + 1u < sg_size {
            end = next_start;
        } else {
            end = chunk_start(lt + 1u, n);
        }
    }

    if lt == 0u {
        atomicStore(&mask_count[gid], 0u);
        atomicStore(&opaque_count[gid], 0u);
    }

    // The backdrop is the sum of the windings since the start of the row,
    // which can begin in a previous chunk. Each chunk first summarizes the
    // winding of its last row.
    var flags = 0u;
    var first_row = 0u;
    var last_row = 0u;
    var tail_winding = 0;
    if start < end {
        flags = CHUNK_NON_EMPTY;
        first_row = event_row(load_event(start));
        last_row = event_row(load_event(end - 1u));
        if first_row == last_row {
            flags |= CHUNK_SINGLE_ROW;
        }
        for (var i = start; i < end; i++) {
            let e = load_event(i);
            if event_row(e) == last_row {
                tail_winding += event_winding(e);
            }
        }
    }
    chunk_first_row[tid] = first_row;
    chunk_last_row[tid] = last_row;
    chunk_tail_winding[tid] = tail_winding;
    chunk_flags[tid] = flags;
    workgroupBarrier();

    compute_carry(tid);

    let max_x = path.max_tiles & 0xFFFFu;
    let max_y = path.max_tiles >> 16u;
    let is_opaque = (path.flags & PATH_OPAQUE) != 0u;

    // Edges live in the edge texture at the index of their event. The group
    // writes them in event order, so that consecutive threads write
    // consecutive texels.
    for (var k = lt; k < n; k += group_size()) {
        let e = load_event(k);
        if event_is_edge(e) {
            let idx = path.edge_base + k;
            let uv = vec2u(idx % EDGE_TEXTURE_WIDTH, idx / EDGE_TEXTURE_WIDTH);
            textureStore(edge_texture, uv, unpack4x8unorm(load_edge(path, e, k)));
        }
    }

    var backdrop = chunk_carry[tid];
    var i = start;
    while i < end {
        let e0 = load_event(i);
        let tile = event_tile(e0);
        let x = event_x(e0);
        let y = event_row(e0);

        var first_edge = 0u;
        var edge_count = 0u;
        var j = i;
        loop {
            if j >= end { break; }
            let e = load_event(j);
            if event_tile(e) != tile { break; }

            backdrop += event_winding(e);
            if event_is_edge(e) {
                if edge_count == 0u {
                    first_edge = j;
                }
                edge_count += 1u;
            }
            j += 1u;
        }

        var span_start = x;
        if edge_count > 0u {
            let slot = atomicAdd(&mask_count[gid], 1u);
            if slot < path.mask_capacity {
                instances[mask_base + slot] = encode_tile(
                    x, y, 0u,
                    path.edge_base + first_edge, edge_count,
                    backdrop, path.path_index,
                );
            }
            span_start = x + 1u;
        }

        // Fill the solid tiles up to the next tile of the row, or the end of
        // the row. The next tile may belong to the next chunk.
        var span_end = max_x;
        var next_is_same_row = false;
        if j < n {
            let next = load_event(j);
            if event_row(next) == y {
                span_end = min(event_x(next), max_x);
                next_is_same_row = true;
            }
        }

        if y < max_y && span_start < span_end && is_inside(backdrop, path.flags) {
            let extend = span_end - span_start - 1u;
            let instance = encode_tile(span_start, y, extend, 0u, 0u, backdrop, path.path_index);
            if is_opaque {
                let slot = atomicAdd(&opaque_count[gid], 1u);
                if slot < path.opaque_capacity {
                    var dst = opaque_base + slot;
                    let args = path.batch * 5u;
                    if indirect_opaque == 1u {
                        dst = opaque_base + atomicAdd(&draw_args[args + 1u], 1u);
                    } else if indirect_opaque == 2u {
                        // The paths are dispatched roughly in back-to-front
                        // order, so allocating downwards draws the front-most
                        // tiles first, which helps the depth test.
                        atomicAdd(&draw_args[args + 1u], 1u);
                        dst = opaque_base + atomicSub(&draw_args[args + 4u], 1u) - 1u;
                    }
                    instances[dst] = instance;
                }
            } else {
                let slot = atomicAdd(&mask_count[gid], 1u);
                if slot < path.mask_capacity {
                    instances[mask_base + slot] = instance;
                }
            }
        }

        if !next_is_same_row {
            backdrop = 0;
        }
        i = j;
    }

    workgroupBarrier();
}

fn init_private(tid: u32, path: Path) {
    event_offset = path.event_offset;
    sorted_base = group_id(tid) * sort_slice_size();
    events_in_workgroup_memory = false;
}

// Single pass: sort, scan and write the instances into the reserved ranges.
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(subgroup_size) subgroup_size: u32,
) {
    sg_size = subgroup_size;
    if !init_workgroup(tid, wid, nwg) {
        return;
    }
    let path = load_group_path(tid);
    init_private(tid, path);

    sort_events(tid, path);

    let indirect_opaque = params.opaque_mode;
    var opaque_base = path.opaque_offset;
    if indirect_opaque != 0u {
        opaque_base = batches[path.batch].opaque_offset;
    }
    scan(tid, path, path.mask_offset, opaque_base, indirect_opaque);

    // Writing to the edge texture is expensive. We do it in a separate
    // loop such that neighboring threads write neighboring texels.

    let lt = local_id(tid);
    let gid = group_id(tid);
    let mc = atomicLoad(&mask_count[gid]);
    for (var s = mc + lt; s < path.mask_capacity; s += group_size()) {
        instances[path.mask_offset + s] = vec4u(NULL_INSTANCE, 0u, 0u, 0u);
    }
    if indirect_opaque == 0u {
        let oc = atomicLoad(&opaque_count[gid]);
        for (var s = oc + lt; s < path.opaque_capacity; s += group_size()) {
            instances[path.opaque_offset + s] = vec4u(NULL_INSTANCE, 0u, 0u, 0u);
        }
    }
}
