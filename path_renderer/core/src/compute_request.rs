//! Compute work that renderers request while preparing a frame.
//!
//! A renderer often only knows which compute dispatches it needs, and which
//! passes consume their results, once it sees all of the frame's passes in
//! `Renderer::prepare`. It describes the dispatches as requests bounded by
//! the passes they must run after and before, and the instance places them
//! into compute passes before encoding the frame.
//!
//! Requests are grouped into as few compute passes as the bounds allow. Each
//! group is encoded in a compute pass of its own, right before the render
//! pass it runs before.

use crate::allocator::frame::{FrameAllocator, FrameVec};
use crate::render_pass::RenderCommandId;
use smallvec::SmallVec;
use std::ops::Range;

/// Index of a pass in the passes given to `Renderer::prepare`.
pub type RenderPassIndex = usize;

/// Identifies a compute request within a frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputeRequestId(u32);

/// A compute command and the passes it must run between.
///
/// The command is passed to `Renderer::compute` of the renderer it designates.
#[derive(Clone, Debug)]
pub struct ComputeRequest {
    pub command: RenderCommandId,
    /// The request runs after this pass. `None`: from the start of the frame.
    pub after: Option<RenderPassIndex>,
    /// The request runs before this pass. `None`: until the end of the frame.
    pub before: Option<RenderPassIndex>,
    /// Requests of the same frame that run before this one.
    pub after_requests: SmallVec<[ComputeRequestId; 2]>,
}

impl ComputeRequest {
    /// A request without constraints.
    pub fn new(command: RenderCommandId) -> Self {
        ComputeRequest {
            command,
            after: None,
            before: None,
            after_requests: SmallVec::new(),
        }
    }

    pub fn after(mut self, pass: RenderPassIndex) -> Self {
        self.after = Some(pass);
        self
    }

    pub fn before(mut self, pass: RenderPassIndex) -> Self {
        self.before = Some(pass);
        self
    }

    pub fn after_request(mut self, request: ComputeRequestId) -> Self {
        self.after_requests.push(request);
        self
    }
}

/// The compute requests of a frame.
pub struct ComputeRequests {
    requests: FrameVec<ComputeRequest>,
}

impl ComputeRequests {
    pub fn new() -> Self {
        Self::new_in(FrameAllocator::fallback())
    }

    pub fn new_in(allocator: FrameAllocator) -> Self {
        ComputeRequests {
            requests: FrameVec::new_in(allocator),
        }
    }

    pub fn request(&mut self, request: ComputeRequest) -> ComputeRequestId {
        let id = self.requests.len() as u32;
        debug_assert!(request.after_requests.iter().all(|dep| dep.0 < id));
        self.requests.push(request);

        ComputeRequestId(id)
    }

    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    pub fn clear(&mut self) {
        self.requests.clear();
    }

    /// Group the requests into compute passes.
    ///
    /// Each request may run before any render pass in `after + 1..=before`,
    /// where `num_render_passes` stands for the end of the frame. Requests
    /// are sorted by these bounds and swept once: a group grows while the
    /// next request's lower bound does not exceed the smallest upper bound of
    /// the group, and runs before the render pass at that upper bound. This
    /// greedy interval point cover produces the minimum number of groups.
    ///
    /// Panics if the bounds of a request cannot be satisfied.
    pub(crate) fn schedule(&self, num_render_passes: usize) -> ComputeSchedule {
        let n = self.requests.len();
        let allocator = self.requests.allocator().clone();

        let mut lo: FrameVec<RenderPassIndex> = FrameVec::with_capacity_in(n, allocator.clone());
        lo.extend(self.requests.iter().map(|r| r.after.map_or(0, |pass| pass + 1)));
        let mut hi: FrameVec<RenderPassIndex> = FrameVec::with_capacity_in(n, allocator.clone());
        hi.extend(self.requests.iter().map(|r| r.before.unwrap_or(num_render_passes)));

        // Dependencies always point to earlier requests, so a forward sweep
        // propagates the lower bounds down the chains and a backward sweep
        // propagates the upper bounds up.
        for (i, request) in self.requests.iter().enumerate() {
            for dep in &request.after_requests {
                lo[i] = lo[i].max(lo[dep.0 as usize]);
            }
        }
        for (i, request) in self.requests.iter().enumerate().rev() {
            for dep in &request.after_requests {
                let dep = dep.0 as usize;
                hi[dep] = hi[dep].min(hi[i]);
            }
        }

        for i in 0..n {
            debug_assert!(hi[i] <= num_render_passes);
            assert!(
                lo[i] <= hi[i],
                "Compute request {:?} cannot run after {:?} and before {:?}",
                self.requests[i].command, self.requests[i].after, self.requests[i].before,
            );
        }

        // After the dependency sweeps, a request's bounds are greater or equal
        // to the bounds of its dependencies, so it is sorted after them and
        // lands in the same group or a later one.
        let mut order: FrameVec<usize> = FrameVec::with_capacity_in(n, allocator.clone());
        order.extend(0..n);
        order.sort_unstable_by_key(|&i| (lo[i], hi[i], i));

        let mut schedule = ComputeSchedule {
            commands: FrameVec::with_capacity_in(n, allocator.clone()),
            groups: FrameVec::new_in(allocator.clone()),
            next_group: 0,
        };
        let mut members = FrameVec::new_in(allocator);
        let mut group_hi = RenderPassIndex::MAX;
        for i in order {
            if lo[i] > group_hi {
                schedule.push_group(group_hi, &mut members, &self.requests);
                group_hi = RenderPassIndex::MAX;
            }
            group_hi = group_hi.min(hi[i]);
            members.push(i);
        }
        if !members.is_empty() {
            schedule.push_group(group_hi, &mut members, &self.requests);
        }

        schedule
    }
}

impl Default for ComputeRequests {
    fn default() -> Self {
        Self::new()
    }
}

/// The compute requests of a frame, grouped by the render pass they run
/// before.
pub(crate) struct ComputeSchedule {
    commands: FrameVec<RenderCommandId>,
    /// The render pass each group runs before, in increasing order, and the
    /// group's range in `commands`.
    groups: FrameVec<(RenderPassIndex, Range<usize>)>,
    next_group: usize,
}

impl ComputeSchedule {
    /// Requests run in creation order within a group, which respects their
    /// dependencies.
    fn push_group(
        &mut self,
        before: RenderPassIndex,
        members: &mut FrameVec<usize>,
        requests: &[ComputeRequest],
    ) {
        members.sort_unstable();
        let start = self.commands.len();
        self.commands.extend(members.iter().map(|&i| requests[i].command));
        self.groups.push((before, start..self.commands.len()));
        members.clear();
    }

    /// The render pass before which the next group runs.
    pub fn next_group_pass(&self) -> Option<RenderPassIndex> {
        self.groups.get(self.next_group).map(|group| group.0)
    }

    /// Take the next group if it runs before `pass`, returning its range of
    /// commands (empty otherwise).
    pub fn take_group(&mut self, pass: RenderPassIndex) -> Range<usize> {
        match self.groups.get(self.next_group) {
            Some((before, commands)) if *before == pass => {
                self.next_group += 1;
                commands.clone()
            }
            _ => 0..0,
        }
    }

    pub fn commands(&self, range: Range<usize>) -> &[RenderCommandId] {
        &self.commands[range]
    }
}

#[cfg(test)]
fn cmd(index: u32) -> RenderCommandId {
    RenderCommandId::new(0, index)
}

#[cfg(test)]
fn groups(schedule: &ComputeSchedule) -> Vec<(RenderPassIndex, Vec<u32>)> {
    schedule.groups.iter()
        .map(|(before, range)| {
            (*before, schedule.commands[range.clone()].iter().map(|c| c.index).collect())
        })
        .collect()
}

#[test]
fn groups_overlapping_requests() {
    let mut requests = ComputeRequests::new();
    requests.request(ComputeRequest::new(cmd(0)).before(3));
    requests.request(ComputeRequest::new(cmd(1)).after(0).before(4));
    requests.request(ComputeRequest::new(cmd(2)).after(3));
    let schedule = requests.schedule(6);

    assert_eq!(groups(&schedule), vec![(3, vec![0, 1]), (6, vec![2])]);
}

#[test]
fn splits_disjoint_requests() {
    let mut requests = ComputeRequests::new();
    requests.request(ComputeRequest::new(cmd(0)).after(2));
    requests.request(ComputeRequest::new(cmd(1)).before(1));
    requests.request(ComputeRequest::new(cmd(2)).after(0).before(4));
    let schedule = requests.schedule(5);

    assert_eq!(groups(&schedule), vec![(1, vec![1, 2]), (5, vec![0])]);
}

#[test]
fn respects_request_dependencies() {
    let mut requests = ComputeRequests::new();
    let a = requests.request(ComputeRequest::new(cmd(0)));
    let b = requests.request(ComputeRequest::new(cmd(1)).after_request(a).before(2));
    requests.request(ComputeRequest::new(cmd(2)).after_request(b).after(0));
    let schedule = requests.schedule(4);

    // `a` is pulled before pass 2 by `b`, and all three share a group.
    assert_eq!(groups(&schedule), vec![(2, vec![0, 1, 2])]);
}

#[test]
fn takes_groups_in_order() {
    let mut requests = ComputeRequests::new();
    requests.request(ComputeRequest::new(cmd(0)).before(1));
    requests.request(ComputeRequest::new(cmd(1)).after(2));
    let mut schedule = requests.schedule(3);

    assert!(schedule.take_group(0).is_empty());
    let range = schedule.take_group(1);
    assert_eq!(schedule.commands(range), &[cmd(0)]);
    assert!(schedule.take_group(2).is_empty());
    assert_eq!(schedule.next_group_pass(), Some(3));
    let range = schedule.take_group(3);
    assert_eq!(schedule.commands(range), &[cmd(1)]);
    assert_eq!(schedule.next_group_pass(), None);
}

#[test]
#[should_panic]
fn unsatisfiable_bounds() {
    let mut requests = ComputeRequests::new();
    requests.request(ComputeRequest::new(cmd(0)).after(2).before(1));
    requests.schedule(4);
}
