// Sorts the events of the large paths of a frame on the GPU, across
// workgroups, for paths that don't fit in one workgroup's sort in
// tile_compute.wgsl.
//
// The CPU writes the events of these paths unsorted, in the presorted layout
// of tile_compute.wgsl: the path's n keys at `event_offset`, followed by one
// edge word per event (zero for backdrops). This sort rewrites both arrays in
// sorted order in place, so that the main dispatch scans the path as a
// presorted path.
//
// All large paths are sorted in one segmented key-value sort. The sort key of
// an event is `key_base + ((y - min_y) * w + (x - min_x)) * 2 + is_edge`, with
// the path's tile box and `key_base` the sum of the `2 * w * h` of the
// preceding paths, so that keys order the events by path, then by tile, with
// backdrops before edges within a tile. The order of backdrops within a tile
// doesn't matter. The value is the event's index among all large-path events,
// which addresses its original key and edge in `src`.
//
// LSD radix sort with 8-bit digits, only over the digits of the largest key.
// Each pass is reduce-then-scan: per-block digit histograms, a scan of the
// histograms per digit, then a stable scatter. The init dispatch also
// computes the first pass's histograms. With few blocks, each scatter
// workgroup sums the histograms it needs itself and the scan dispatch is
// skipped. The scatter ranks the entries
// of a round (one per thread, in thread order) with subgroup ballots, so a
// pass keeps the order of equal digits. Unlike decoupled look-back, no
// workgroup waits on another one, which WebGPU's lack of forward progress
// guarantees between workgroups requires.
//
// The structure of the passes is inspired by the Onesweep implementation of
// https://github.com/Lichtso/splatter (MIT license).

const WG: u32 = 256u;
const RADIX: u32 = 256u;
const ROUNDS: u32 = 4u;
const BLOCK: u32 = WG * ROUNDS;
// Requires subgroups of at least 32 invocations.
const MAX_SUBGROUPS: u32 = 8u;

struct SortParams {
    // Number of entries.
    count: u32,
    num_blocks: u32,
    shift: u32,
    // Non-zero for the last pass, which writes the events.
    last: u32,
    path_count: u32,
    // Non-zero if the scatter sums the histograms itself.
    inline_scan: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LargePath {
    // Index of the path's first entry.
    entry_start: u32,
    event_count: u32,
    event_offset: u32,
    key_base: u32,
    // min_x | min_y << 16, in tiles.
    min_tile: u32,
    width: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SortParams;
@group(0) @binding(1) var<storage, read> large_paths: array<LargePath>;
@group(0) @binding(2) var<storage, read_write> events: array<u32>;
@group(0) @binding(3) var<storage, read> keys_in: array<u32>;
@group(0) @binding(4) var<storage, read> vals_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(6) var<storage, read_write> vals_out: array<u32>;
// RADIX * num_blocks counts, digit-major, followed by RADIX digit totals.
@group(0) @binding(7) var<storage, read_write> hist: array<u32>;
// Original key and edge word of each entry.
@group(0) @binding(8) var<storage, read_write> src: array<vec2u>;

var<workgroup> counts: array<atomic<u32>, RADIX>;
var<workgroup> scan_buf: array<u32, WG>;
var<workgroup> bucket_offset: array<u32, RADIX>;
var<workgroup> sg_counts: array<u32, 2048>; // RADIX * MAX_SUBGROUPS

// The slot of the large path that contains entry `g`.
fn find_path(g: u32) -> u32 {
    var lo = 0u;
    var hi = params.path_count;
    while hi - lo > 1u {
        let mid = (lo + hi) / 2u;
        if large_paths[mid].entry_start <= g {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Exclusive prefix sum over the workgroup's threads in thread order, and the
// total. Must be called in uniform control flow.
fn wg_scan(tid: u32, v: u32) -> vec2u {
    scan_buf[tid] = v;
    workgroupBarrier();
    for (var d = 1u; d < WG; d = d << 1u) {
        var x = 0u;
        if tid >= d {
            x = scan_buf[tid - d];
        }
        workgroupBarrier();
        scan_buf[tid] += x;
        workgroupBarrier();
    }
    let inclusive = scan_buf[tid];
    let total = scan_buf[WG - 1u];
    workgroupBarrier();
    return vec2u(inclusive - v, total);
}


// Computes the sort keys of the entries from the events, copies the events to
// `src`, and writes the block histograms of the first digit.
@compute @workgroup_size(256)
fn gsort_init(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wid: vec3u) {
    let block = wid.x;
    let nb = params.num_blocks;
    atomicStore(&counts[tid], 0u);
    workgroupBarrier();
    for (var r = 0u; r < ROUNDS; r++) {
        let g = block * BLOCK + r * WG + tid;
        if g < params.count {
            let p = large_paths[find_path(g)];
            let j = g - p.entry_start;
            let key = events[p.event_offset + j];
            let edge = events[p.event_offset + p.event_count + j];
            src[g] = vec2u(key, edge);
            let x = ((key >> 11u) & 0x3FFu) - (p.min_tile & 0xFFFFu);
            let y = (key >> 21u) - (p.min_tile >> 16u);
            let sort_key = p.key_base + (((y * p.width + x) << 1u) | ((key >> 10u) & 1u));
            keys_out[g] = sort_key;
            vals_out[g] = g;
            atomicAdd(&counts[sort_key & 0xFFu], 1u);
        }
    }
    workgroupBarrier();
    hist[tid * nb + block] = atomicLoad(&counts[tid]);
}

@compute @workgroup_size(256)
fn gsort_histogram(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wid: vec3u) {
    let block = wid.x;
    atomicStore(&counts[tid], 0u);
    workgroupBarrier();
    for (var r = 0u; r < ROUNDS; r++) {
        let g = block * BLOCK + r * WG + tid;
        if g < params.count {
            atomicAdd(&counts[(keys_in[g] >> params.shift) & 0xFFu], 1u);
        }
    }
    workgroupBarrier();
    hist[tid * params.num_blocks + block] = atomicLoad(&counts[tid]);
}

// One workgroup per digit: replaces the digit's block counts with their
// exclusive prefix sum and writes the digit's total.
@compute @workgroup_size(256)
fn gsort_scan(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wid: vec3u) {
    let digit = wid.x;
    let nb = params.num_blocks;
    let base = digit * nb;
    var carry = 0u;
    for (var c = 0u; c < nb; c += WG) {
        let i = c + tid;
        var v = 0u;
        if i < nb {
            v = hist[base + i];
        }
        let s = wg_scan(tid, v);
        if i < nb {
            hist[base + i] = carry + s.x;
        }
        carry += s.y;
    }
    if tid == 0u {
        hist[RADIX * nb + digit] = carry;
    }
}

fn lanes_below(lane: u32, word: u32) -> u32 {
    let first = word * 32u;
    if lane >= first + 32u {
        return 0xFFFFFFFFu;
    }
    if lane <= first {
        return 0u;
    }
    return (1u << (lane - first)) - 1u;
}

// Stable scatter of the block's entries by digit. The lanes of a subgroup
// must be consecutive invocations.
@compute @workgroup_size(256)
fn gsort_scatter(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let block = wid.x;
    let nb = params.num_blocks;
    let sg = tid / sg_size;
    let num_sg = WG / sg_size;

    // Start of each digit in the output: the totals of the smaller digits,
    // plus the counts of this digit in the preceding blocks.
    var total = 0u;
    var before = 0u;
    if params.inline_scan != 0u {
        for (var b = 0u; b < nb; b++) {
            let c = hist[tid * nb + b];
            before += select(0u, c, b < block);
            total += c;
        }
    } else {
        total = hist[RADIX * nb + tid];
        before = hist[tid * nb + block];
    }
    let digit_start = wg_scan(tid, total).x;
    bucket_offset[tid] = digit_start + before;

    let lt = vec4u(
        lanes_below(lane, 0u),
        lanes_below(lane, 1u),
        lanes_below(lane, 2u),
        lanes_below(lane, 3u),
    );

    for (var r = 0u; r < ROUNDS; r++) {
        for (var s = 0u; s < num_sg; s++) {
            sg_counts[s * RADIX + tid] = 0u;
        }
        workgroupBarrier();

        let g = block * BLOCK + r * WG + tid;
        let valid = g < params.count;
        var key = 0u;
        var val = 0u;
        if valid {
            key = keys_in[g];
            val = vals_in[g];
        }
        let digit = (key >> params.shift) & 0xFFu;

        // The lanes of the subgroup with the same digit.
        var peers = subgroupBallot(valid);
        for (var b = 0u; b < 8u; b++) {
            let bit = ((digit >> b) & 1u) != 0u;
            let ones = subgroupBallot(bit);
            peers &= select(~ones, ones, bit);
        }
        let below = countOneBits(peers & lt);
        let rank = below.x + below.y + below.z + below.w;
        let same = countOneBits(peers);
        let count = same.x + same.y + same.z + same.w;
        if valid && rank + 1u == count {
            sg_counts[sg * RADIX + digit] = count;
        }
        workgroupBarrier();

        var pos = 0u;
        if valid {
            pos = bucket_offset[digit] + rank;
            for (var s = 0u; s < sg; s++) {
                pos += sg_counts[s * RADIX + digit];
            }
        }
        workgroupBarrier();

        var round_total = 0u;
        for (var s = 0u; s < num_sg; s++) {
            round_total += sg_counts[s * RADIX + tid];
        }
        bucket_offset[tid] += round_total;

        if valid {
            if params.last != 0u {
                // An entry stays in its path's range of entries.
                let p = large_paths[find_path(val)];
                let j = pos - p.entry_start;
                let e = src[val];
                events[p.event_offset + j] = e.x;
                events[p.event_offset + p.event_count + j] = e.y;
            } else {
                keys_out[pos] = key;
                vals_out[pos] = val;
            }
        }
        workgroupBarrier();
    }
}
