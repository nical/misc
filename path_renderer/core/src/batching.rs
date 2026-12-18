use bitflags::bitflags;
use std::any::Any;
use std::collections::VecDeque;
use std::marker::PhantomData;

use crate::allocator::frame::{FrameAllocator, FrameBox, FrameVec};
use crate::render_pass::{BuiltRenderPass, RenderPassContext};
use crate::compute_pass::ComputePassContext;
use crate::render_task::{RenderTaskAdress, RenderTask};
use crate::units::{SurfaceIntPoint, SurfaceIntRect, SurfaceVector};
use crate::worker::SendPtr;
use crate::RenderPassConfig;

pub type Rect = crate::units::SurfaceRect;
pub type IntRect = crate::units::SurfaceIntRect;

pub type SurfaceIndex = u16;
pub type BrushId = u16;
pub type BatchIndex = u32;
pub type BatchKey = u64;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BatchId {
    pub index: BatchIndex,
    pub brush: BrushId,
    pub surface: SurfaceIndex,
    pub order_independent: bool,
    pub scissor: Option<ScissorRect>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScissorRect {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
}

impl ScissorRect {
    pub fn from_surface_rect(r: &IntRect) -> Self {
        ScissorRect {
            x: r.min.x as u16,
            y: r.min.y as u16,
            w: r.width() as u16,
            h: r.height() as u16,
        }
    }
}

bitflags! {
    #[derive(Copy, Clone, Debug, PartialEq)]
    pub struct BatchFlags: u8 {
        const ORDER_INDEPENDENT = 1;
        /// Hint to do extra work toward finding the earliest batch condidate
        /// instead of stopping at the most recent one.
        const EARLIEST_CANDIDATE = 2;
        const NO_OVERLAP = 4;
        /// Whether the item being added to the batch does not handle render
        /// task clips in the shader and may need a scissor rect to avoid
        /// overflowing the render task.
        const NEED_SCISSOR_RECT = 8;
    }
}

struct Batch {
    brush: BrushId,
    index: BatchIndex,
    key: BatchKey,
    rects: BatchRects,
    scissor: Option<IntRect>,
}

/// The maximum number of item rects tracked per batch for intersection tests.
const MAX_BATCH_ITEM_RECTS: usize = 64;

struct BatchRects {
    batch: Rect,
    items: FrameVec<Rect>,
}

impl BatchRects {
    fn new(rect: &Rect, allocator: FrameAllocator) -> Self {
        BatchRects {
            batch: *rect,
            items: FrameVec::new_in(allocator),
        }
    }

    fn add_rect(&mut self, rect: &Rect) {
        let union = self.batch.union(rect);

        if self.items.len() >= MAX_BATCH_ITEM_RECTS {
            // Past the limit, grow the last rect instead of adding one, so
            // that intersection tests stay cheap. Items tend to be added in
            // spatially coherent order, so this loses little precision.
            let last = self.items.last_mut().unwrap();
            *last = last.union(rect);
        } else if !self.items.is_empty() {
            self.items.push(*rect);
        } else if self.batch.area() + rect.area() < union.area() {
            // The batch's bounding rect would cover a lot of space that its
            // items don't, making intersection tests overly conservative.
            // Start tracking the items individually.
            self.items.reserve(16);
            self.items.push(self.batch);
            self.items.push(*rect);
        }

        self.batch = union;
    }

    fn intersects(&mut self, rect: &Rect) -> bool {
        if !self.batch.intersects(rect) {
            return false;
        }

        if self.items.is_empty() {
            true
        } else {
            self.items.iter().any(|item| item.intersects(rect))
        }
    }
}

pub struct OrderedBatcher {
    lookback: VecDeque<Batch>,
    batches: FrameVec<BatchId>,
    pass_idx: SurfaceIndex,
    allocator: FrameAllocator,
}

impl OrderedBatcher {
    fn find_compatible_batch(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
        rect: &Rect,
        scissor: Option<&IntRect>,
        flags: BatchFlags,
    ) -> Option<BatchIndex> {
        let selected = if flags.contains(BatchFlags::NO_OVERLAP) {
            self.find_no_overlap(brush, key, rect, flags)
        } else {
            self.find(brush, key, rect, scissor, flags)
        };

        if let Some(idx) = selected {
            let batch = &mut self.lookback[idx];
            batch.rects.add_rect(rect);
            return Some(batch.index);
        }

        return None;
    }

    pub fn add_batch(
        &mut self,
        brush: BrushId,
        batch_index: BatchIndex,
        key: &BatchKey,
        rect: &Rect,
        scissor: Option<&IntRect>,
        _flags: BatchFlags,
    ) {
        if self.lookback.capacity() == self.lookback.len() {
            self.lookback.pop_front();
        }
        self.lookback.push_back(Batch {
            brush,
            index: batch_index,
            key: *key,
            rects: BatchRects::new(rect, self.allocator.clone()),
            scissor: scissor.cloned(),
        });
        self.batches.push(BatchId {
            brush,
            index: batch_index,
            surface: self.pass_idx,
            order_independent: false,
            scissor: scissor.map(|r| ScissorRect::from_surface_rect(r)),
        });
    }

    pub fn set_render_pass(&mut self, pass_idx: u16) {
        self.pass_idx = pass_idx;
        self.lookback.clear();
    }

    pub fn begin(&mut self) {
        self.lookback.clear();
        self.batches.clear();
        self.pass_idx = 0;
    }

    pub fn batches(&self) -> &[BatchId] {
        &self.batches
    }

    pub fn new() -> Self {
        Self::with_lookback(64)
    }

    pub fn new_in(allocator: FrameAllocator) -> Self {
        Self::with_lookback_in(64, allocator)
    }

    pub fn with_lookback(lookback_limit: usize) -> Self {
        Self::with_lookback_in(lookback_limit, FrameAllocator::fallback())
    }

    pub fn with_lookback_in(lookback_limit: usize, allocator: FrameAllocator) -> Self {
        OrderedBatcher {
            lookback: VecDeque::with_capacity(lookback_limit),
            batches: FrameVec::new_in(allocator.clone()),
            pass_idx: 0,
            allocator,
        }
    }

    fn find(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
        rect: &Rect,
        scissor: Option<&IntRect>,
        flags: BatchFlags,
    ) -> Option<usize> {
        let mut selected = None;
        let first_candidate = !flags.contains(BatchFlags::EARLIEST_CANDIDATE);
        for (offset, batch) in self.lookback.iter_mut().enumerate().rev() {
            if batch.brush == brush && *key == batch.key && scissor == batch.scissor.as_ref() {
                selected = Some(offset);
                if first_candidate {
                    break;
                }
            }

            if batch.rects.intersects(rect) {
                break;
            }
        }

        selected
    }

    fn find_no_overlap(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
        rect: &Rect,
        flags: BatchFlags,
    ) -> Option<usize> {
        let mut selected = None;
        let first_candidate = !flags.contains(BatchFlags::EARLIEST_CANDIDATE);
        for (offset, batch) in self.lookback.iter_mut().enumerate().rev() {
            if batch.rects.intersects(rect) {
                break;
            }

            if batch.brush == brush && *key == batch.key {
                selected = Some(offset);
                if first_candidate {
                    break;
                }
            }
        }

        selected
    }
}

struct OrderIndependentBatch {
    brush: BrushId,
    index: BatchIndex,
    key: BatchKey,
    rect: Rect,
}

pub struct OrderIndependentBatcher {
    candidates: FrameVec<OrderIndependentBatch>,
    batches: FrameVec<BatchId>,
    splits: FrameVec<usize>,
    pass_idx: SurfaceIndex,
}

impl OrderIndependentBatcher {
    pub fn find_compatible_batch(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
        rect: &Rect,
        flags: BatchFlags,
    ) -> Option<BatchIndex> {
        if flags.contains(BatchFlags::NO_OVERLAP) {
            return self.find_no_overlap(brush, key, rect);
        }

        for batch in self.candidates.iter_mut().rev() {
            if batch.brush == brush && *key == batch.key {
                batch.rect = batch.rect.union(rect);
                return Some(batch.index);
            }
        }

        return None;
    }

    pub fn add_batch(
        &mut self,
        brush: BrushId,
        index: BatchIndex,
        key: &BatchKey,
        rect: &Rect,
        scissor: Option<&IntRect>,
        _flags: BatchFlags,
    ) {
        self.candidates.push(OrderIndependentBatch {
            brush,
            index,
            key: *key,
            rect: *rect,
        });
        self.batches.push(BatchId {
            brush,
            index,
            surface: self.pass_idx,
            order_independent: true,
            scissor: scissor.map(|r| ScissorRect::from_surface_rect(r)),
        });
    }

    pub fn set_render_pass(&mut self, pass_idx: SurfaceIndex) {
        self.candidates.clear();
        self.splits.push(self.batches.len());
        self.pass_idx = pass_idx;
    }

    pub fn begin(&mut self) {
        self.candidates.clear();
        self.batches.clear();
        self.splits.clear();
        self.pass_idx = 0;
    }

    pub fn batches(&self) -> &[BatchId] {
        &self.batches
    }

    pub fn new() -> Self {
        Self::new_in(FrameAllocator::fallback())
    }

    pub fn new_in(allocator: FrameAllocator) -> Self {
        OrderIndependentBatcher {
            batches: FrameVec::new_in(allocator.clone()),
            candidates: FrameVec::new_in(allocator.clone()),
            splits: FrameVec::new_in(allocator),
            pass_idx: 0,
        }
    }

    fn find_no_overlap(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
        rect: &Rect,
    ) -> Option<BatchIndex> {
        for batch in self.candidates.iter_mut().rev() {
            if batch.brush == brush && *key == batch.key && !batch.rect.intersects(rect) {
                batch.rect = batch.rect.union(rect);
                return Some(batch.index);
            }
        }

        return None;
    }
}

pub struct Batcher {
    ordered: OrderedBatcher,
    order_independent: OrderIndependentBatcher,
    view_port: Rect,
    view: RenderTask,
    // True if the current render task does not cover the entire
    // render target. In this case we may need to insert scissor
    // rects to ensure that drawing commands don't overlfow the
    // bounds of the render task.
    may_need_scissor: bool,
}

impl Batcher {
    pub fn find_compatible_batch(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
        rect: &Rect,
        flags: BatchFlags,
    ) -> Option<BatchIndex> {
        let scissor = if flags.contains(BatchFlags::NEED_SCISSOR_RECT) {
            Some(&self.view.target_rect)
        } else {
            None
        };
        if flags.contains(BatchFlags::ORDER_INDEPENDENT) {
            self.order_independent
                .find_compatible_batch(brush, key, rect, flags)
        } else {
            self.ordered
                .find_compatible_batch(brush, key, rect, scissor, flags)
        }
    }

    pub fn add_batch(
        &mut self,
        brush: BrushId,
        index: BatchIndex,
        key: &BatchKey,
        rect: &Rect,
        flags: BatchFlags,
    ) {
        let scissor = if flags.contains(BatchFlags::NEED_SCISSOR_RECT) {
            Some(&self.view.target_rect)
        } else {
            None
        };
        if flags.contains(BatchFlags::ORDER_INDEPENDENT) {
            self.order_independent
                .add_batch(brush, index, key, rect, scissor, flags);
        } else {
            self.ordered.add_batch(brush, index, key, rect, scissor, flags);
        }
    }

    pub fn find_or_add_batch(
        &mut self,
        brush: BrushId,
        or_add_index: BatchIndex,
        key: &BatchKey,
        rect: &Rect,
        flags: BatchFlags,
    ) -> BatchIndex {
        if let Some(idx) = self.find_compatible_batch(brush, key, rect, flags) {
            return idx;
        }
        self.add_batch(brush, or_add_index, key, rect, flags);

        or_add_index
    }

    pub fn set_render_pass(&mut self, pass_idx: SurfaceIndex, batches: &mut FrameVec<BatchId>) {
        self.flush_batches(batches);

        self.ordered.set_render_pass(pass_idx);
        self.order_independent.set_render_pass(pass_idx);
    }

    pub fn begin(&mut self, render_task: &RenderTask) {
        self.ordered.begin();
        self.order_independent.begin();
        self.view = *render_task;
        //let r = render_task.bounds.inflate(-20, -20);
        //self.view_port = r.to_f32();
        //self.view.bounds = r;
    }

    pub fn set_render_task(&mut self, render_task: &RenderTask) {
        self.view_port = render_task.bounds;
        self.view = *render_task;
        self.may_need_scissor = self.view.bounds.to_i32() != self.view.target_rect;
    }

    pub fn finish(&mut self, batches: &mut FrameVec<BatchId>) {
        self.flush_batches(batches);
    }

    pub fn new() -> Self {
        Self::new_in(FrameAllocator::fallback())
    }

    pub fn new_in(allocator: FrameAllocator) -> Self {
        use crate::units::point;
        let max_rect = SurfaceIntRect {
            min: SurfaceIntPoint::new(i32::MIN, i32::MIN),
            max: SurfaceIntPoint::new(i32::MAX, i32::MAX),
        };
        Batcher {
            ordered: OrderedBatcher::new_in(allocator.clone()),
            order_independent: OrderIndependentBatcher::new_in(allocator),
            view_port: Rect {
                min: point(f32::MIN, f32::MIN),
                max: point(f32::MAX, f32::MAX),
            },
            view: RenderTask {
                bounds: max_rect.to_f32(),
                target_rect: max_rect,
                offset: SurfaceVector::new(0.0, 0.0),
                gpu_address: RenderTaskAdress::NONE,
            },
            may_need_scissor: false,
        }
    }

    fn flush_batches(&mut self, batches: &mut FrameVec<BatchId>) {
        let count = self.order_independent.batches.len() + self.ordered.batches.len();
        batches.reserve(count);

        batches.extend_from_slice(&self.order_independent.batches);
        self.order_independent.batches.clear();

        batches.extend_from_slice(&self.ordered.batches);
        self.ordered.batches.clear();
    }
}

#[repr(transparent)]
pub struct BatchRef<'l, T, I> {
    inner: &'l mut (FrameVec<T>, RenderPassConfig, I),
}

impl <'l, T, I> BatchRef<'l, T, I> {
    #[inline]
    pub fn push(&mut self, val: T) {
        self.inner.0.push(val);
    }

    #[inline]
    pub fn render_pass_config(&mut self) -> RenderPassConfig {
        self.inner.1
    }

    #[inline]
    pub fn batch_data(&mut self) -> &mut I {
        &mut self.inner.2
    }
}

/// A helper class for storing batches in a brush.
pub struct BatchList<T, I, C = ()> {
    batches: FrameVec<(FrameVec<T>, RenderPassConfig, I)>,
    brush: BrushId,
    allocator: FrameAllocator,
    /// Brush-specific data shared by all batches of the list in this pass.
    pass_data: C,
}

impl<T, I, C> BatchList<T, I, C> {
    pub fn new(brush: BrushId, allocator: FrameAllocator) -> Self
    where
        C: Default,
    {
        BatchList {
            batches: FrameVec::new_in(allocator.clone()),
            brush,
            allocator,
            pass_data: C::default(),
        }
    }

    pub fn pass_data(&self) -> &C {
        &self.pass_data
    }

    pub fn pass_data_mut(&mut self) -> &mut C {
        &mut self.pass_data
    }

    pub fn add(
        &mut self,
        batcher: &mut Batcher,
        config: RenderPassConfig,
        batch_key: &BatchKey,
        aabb: &Rect,
        mut flags: BatchFlags,
        or_add: impl FnOnce() -> I,
        then: impl FnOnce(BatchRef<T, I>, &RenderTask),
    ) {
        let mut skip_scissor = !batcher.may_need_scissor;
        skip_scissor = skip_scissor || flags.contains(BatchFlags::NEED_SCISSOR_RECT)
            && batcher.view.bounds.contains_box(aabb);
        if skip_scissor {
            flags.remove(BatchFlags::NEED_SCISSOR_RECT);
        }

        // TODO: using the intersection with the viewport isn't quite correct in
        // the case of stencil and cover because while the cover geometry can be
        // clipped exactly, the stencil geometry may extend out of it.
        let clipped_aabb = aabb.intersection_unchecked(&batcher.view_port)
            .translate(batcher.view.offset);

        if clipped_aabb.is_empty() {
            return;
        }

        let new_batch_index = self.batches.len() as u32;
        let batch_index =
            batcher.find_or_add_batch(self.brush, new_batch_index, batch_key, aabb, flags);

        if batch_index == new_batch_index {
            self.batches.push((
                FrameVec::with_capacity_in(32, self.allocator.clone()),
                config,
                or_add(),
            ));
        }

        let b = &mut self.batches[batch_index as usize];

        then(BatchRef { inner: b }, &batcher.view);
    }

    pub fn add_compute(
        &mut self,
        batcher: &mut ComputeBatcher,
        batch_key: &BatchKey,
        or_add: impl FnOnce() -> I,
        then: impl FnOnce(BatchRef<T, I>),
    ) {
        let new_batch_index = self.batches.len() as u32;
        let batch_index =
            batcher.find_or_add_batch(self.brush, new_batch_index, batch_key);

        if batch_index == new_batch_index {
            self.batches.push((
                FrameVec::with_capacity_in(32, self.allocator.clone()),
                RenderPassConfig::compute(),
                or_add(),
            ));
        }

        let b = &mut self.batches[batch_index as usize];

        then(BatchRef { inner: b });
    }

    pub fn get(&self, index: BatchIndex) -> (&[T], &RenderPassConfig, &I) {
        let b = &self.batches[index as usize];
        (&b.0, &b.1, &b.2)
    }

    pub fn get_mut(
        &mut self,
        index: BatchIndex,
    ) -> (&mut FrameVec<T>, &RenderPassConfig, &mut I) {
        let b = &mut self.batches[index as usize];
        (&mut b.0, &b.1, &mut b.2)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&FrameVec<T>, &RenderPassConfig, &I)> {
        self.batches.iter().map(|b| (&b.0, &b.1, &b.2))
    }

    pub fn iter_mut(
        &mut self,
    ) -> impl Iterator<Item = (&mut FrameVec<T>, &RenderPassConfig, &mut I)> {
        self.batches.iter_mut().map(|b| (&mut b.0, &b.1, &mut b.2))
    }

    /// # Safety
    ///
    /// batch ids in the render pass must appear at most once.
    #[allow(private_bounds)]
    pub unsafe fn par_iter_mut<D, Op>(
        &mut self,
        ctx: &mut crate::worker::Context<D>,
        batches: &[BatchId],
        brush_id: BrushId,
        op: &Op,
    )
    where
        D: crate::worker::WorkerData,
        I: Send + Sync,
        T: Send,
        Op: Fn(&mut crate::worker::Context<D>, BatchId, &[T], &RenderPassConfig, &mut I) + Send + Sync,
    {
        let batches_ptr = self.batches.as_mut_ptr();
        let batches = batches
            .iter()
            .filter(|batch| batch.brush == brush_id)
            .map(|id| unsafe {
                (*id, SendPtr::from_ptr(batches_ptr.add(id.index as usize)))
            });

        ctx.for_each(batches, &|ctx, (id, batch)| {
            let batch = unsafe { batch.ptr().as_mut().unwrap() };
            op(ctx, *id,  &batch.0, &batch.1, &mut batch.2)
        })
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub fn batch_count(&self) -> usize {
        self.batches.len()
    }

    pub fn clear(&mut self)
    where
        C: Default,
    {
        self.batches.clear();
        self.pass_data = C::default();
    }

    pub fn take(&mut self) -> Self
    where
        C: Default,
    {
        BatchList {
            batches: std::mem::replace(&mut self.batches, FrameVec::new_in(self.allocator.clone())),
            brush: self.brush,
            allocator: self.allocator.clone(),
            pass_data: std::mem::take(&mut self.pass_data),
        }
    }
}

/// Type-erased storage for the batch lists of a single render pass.
///
/// Batch ids are local to a pass, so all of the mutable batch data can live
/// here until the pass is encoded. Parallel pass builders each have their own
/// store and therefore never touch each other's lists.
pub struct BatchStore {
    lists: FrameVec<Option<FrameBox<dyn Any + Send>>>,
    allocator: FrameAllocator,
}

impl BatchStore {
    pub fn new(allocator: FrameAllocator) -> Self {
        BatchStore {
            lists: FrameVec::new_in(allocator.clone()),
            allocator,
        }
    }

    pub fn clear(&mut self) {
        self.lists.clear();
    }

    pub fn allocator(&self) -> FrameAllocator {
        self.allocator.clone()
    }

    pub fn is_empty(&self) -> bool {
        self.lists.iter().all(|list| list.is_none())
    }

    fn get_or_create<T, I, C>(&mut self, brush: BrushId) -> &mut BatchList<T, I, C>
    where
        T: 'static + Send,
        I: 'static + Send,
        C: Default + 'static + Send,
    {
        let index = brush as usize;
        if self.lists.len() <= index {
            self.lists.resize_with(index + 1, || None);
        }

        let slot = &mut self.lists[index];
        if slot.is_none() {
            let allocator = self.allocator.clone();
            let list = FrameBox::new_in(
                BatchList::<T, I, C>::new(brush, allocator.clone()),
                allocator,
            );
            let list: FrameBox<dyn Any + Send> = list;
            *slot = Some(list);
        }

        slot.as_mut()
            .unwrap()
            .downcast_mut::<BatchList<T, I, C>>()
            .expect("batch list type mismatch")
    }

    pub fn get<T, I, C>(&self, brush: BrushId) -> Option<&BatchList<T, I, C>>
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        self.lists
            .get(brush as usize)?
            .as_ref()?
            .downcast_ref::<BatchList<T, I, C>>()
    }

    pub fn get_mut<T, I, C>(&mut self, brush: BrushId) -> Option<&mut BatchList<T, I, C>>
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        self.lists
            .get_mut(brush as usize)?
            .as_mut()?
            .downcast_mut::<BatchList<T, I, C>>()
    }
}

impl Default for BatchStore {
    fn default() -> Self {
        Self::new(FrameAllocator::fallback())
    }
}

/// A stable, typed handle to a brush's batch list in a [`BatchStore`].
///
/// The handle is copied into every render pass builder; the actual list lives
/// in the pass's store.
pub struct BatchHandle<T, I, C = ()> {
    brush: BrushId,
    _marker: PhantomData<fn() -> (T, I, C)>,
}

impl<T, I, C> Copy for BatchHandle<T, I, C> {}

impl<T, I, C> Clone for BatchHandle<T, I, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, I, C> BatchHandle<T, I, C> {
    pub const fn new(brush: BrushId) -> Self {
        BatchHandle {
            brush,
            _marker: PhantomData,
        }
    }

    pub const fn brush(&self) -> BrushId {
        self.brush
    }

    #[inline]
    pub fn add(
        &self,
        ctx: &mut RenderPassContext,
        batch_key: &BatchKey,
        aabb: &Rect,
        flags: BatchFlags,
        or_add: impl FnOnce() -> I,
        then: impl FnOnce(BatchRef<T, I>, &RenderTask),
    ) where
        T: 'static + Send,
        I: 'static + Send,
        C: Default + 'static + Send,
    {
        let RenderPassContext { batcher, batch_store, config, .. } = ctx;
        batch_store
            .get_or_create::<T, I, C>(self.brush)
            .add(batcher, *config, batch_key, aabb, flags, or_add, then);
    }

    #[inline]
    pub fn add_compute(
        &self,
        ctx: &mut ComputePassContext,
        batch_key: &BatchKey,
        or_add: impl FnOnce() -> I,
        then: impl FnOnce(BatchRef<T, I>),
    ) where
        T: 'static + Send,
        I: 'static + Send,
        C: Default + 'static + Send,
    {
        let ComputePassContext { batcher, batch_store } = ctx;
        batch_store
            .get_or_create::<T, I, C>(self.brush)
            .add_compute(batcher, batch_key, or_add, then);
    }

    #[inline]
    pub fn get<'a>(
        &self,
        store: &'a BatchStore,
        index: BatchIndex,
    ) -> (&'a [T], &'a RenderPassConfig, &'a I)
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store
            .get::<T, I, C>(self.brush)
            .expect("batch list is missing from the pass")
            .get(index)
    }

    #[inline]
    pub fn get_mut<'a>(
        &self,
        store: &'a mut BatchStore,
        index: BatchIndex,
    ) -> (&'a mut FrameVec<T>, &'a RenderPassConfig, &'a mut I)
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store
            .get_mut::<T, I, C>(self.brush)
            .expect("batch list is missing from the pass")
            .get_mut(index)
    }

    pub fn iter<'a>(
        &self,
        store: &'a BatchStore,
    ) -> impl Iterator<Item = (&'a FrameVec<T>, &'a RenderPassConfig, &'a I)> + 'a
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store
            .get::<T, I, C>(self.brush)
            .into_iter()
            .flat_map(|list| list.iter())
    }

    pub fn iter_mut<'a>(
        &self,
        store: &'a mut BatchStore,
    ) -> impl Iterator<Item = (&'a mut FrameVec<T>, &'a RenderPassConfig, &'a mut I)> + 'a
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store
            .get_mut::<T, I, C>(self.brush)
            .into_iter()
            .flat_map(|list| list.iter_mut())
    }

    pub fn is_empty(&self, store: &BatchStore) -> bool
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        self.iter(store).next().is_none()
    }

    pub fn batch_count(&self, store: &BatchStore) -> usize
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store.get::<T, I, C>(self.brush).map_or(0, |list| list.batch_count())
    }

    pub fn pass_data<'a>(&self, store: &'a BatchStore) -> Option<&'a C>
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store.get::<T, I, C>(self.brush).map(|list| list.pass_data())
    }

    pub fn pass_data_mut<'a>(&self, store: &'a mut BatchStore) -> Option<&'a mut C>
    where
        T: 'static + Send,
        I: 'static + Send,
        C: 'static + Send,
    {
        store.get_mut::<T, I, C>(self.brush).map(|list| list.pass_data_mut())
    }

    /// # Safety
    ///
    /// batch ids in the render pass must appear at most once.
    #[allow(private_bounds)]
    pub unsafe fn par_iter_mut<D, Op>(
        &self,
        pass: &mut BuiltRenderPass,
        ctx: &mut crate::worker::Context<D>,
        op: &Op,
    ) where
        D: crate::worker::WorkerData,
        I: Send + Sync + 'static,
        T: Send + 'static,
        C: 'static + Send,
        Op: Fn(&mut crate::worker::Context<D>, BatchId, &[T], &RenderPassConfig, &mut I) + Send + Sync,
    {
        let batches = &pass.batches;
        let list = pass
            .batch_store
            .get_mut::<T, I, C>(self.brush)
            .expect("batch list is missing from the pass");

        unsafe { list.par_iter_mut(ctx, batches, self.brush, op) }
    }
}

struct ComputeBatch {
    brush: BrushId,
    index: BatchIndex,
    key: BatchKey,
}

pub struct ComputeBatcher {
    lookback: VecDeque<ComputeBatch>,
    batches: FrameVec<BatchId>,
    pass_idx: SurfaceIndex,
}

impl ComputeBatcher {
    pub fn new() -> Self {
        Self::new_in(FrameAllocator::fallback())
    }

    pub fn new_in(allocator: FrameAllocator) -> Self {
        ComputeBatcher {
            lookback: VecDeque::with_capacity(64),
            batches: FrameVec::new_in(allocator),
            pass_idx: 0,
        }
    }

    fn find_compatible_batch(
        &mut self,
        brush: BrushId,
        key: &BatchKey,
    ) -> Option<BatchIndex> {
        for batch in self.lookback.iter().rev() {
            if batch.brush == brush && *key == batch.key {
                return Some(batch.index)
            }
        }

        None
    }

    pub fn find_or_add_batch(
        &mut self,
        brush: BrushId,
        or_add_index: BatchIndex,
        key: &BatchKey,
    ) -> BatchIndex {
        if let Some(index) = self.find_compatible_batch(brush, key) {
            return index;
        }

        self.add_batch(brush, or_add_index, key);

        or_add_index
    }

    fn add_batch(
        &mut self,
        brush: BrushId,
        index: BatchIndex,
        key: &BatchKey,
    ) {
        if self.lookback.capacity() == self.lookback.len() {
            self.lookback.pop_front();
        }

        self.lookback.push_back(ComputeBatch {
            brush,
            index,
            key: *key,
        });

        self.batches.push(BatchId {
            brush,
            index,
            surface: self.pass_idx,
            order_independent: false,
            scissor: None,
        });
    }

    pub fn finish(&mut self, batches: &mut FrameVec<BatchId>) {
        batches.extend_from_slice(&self.batches);
        self.batches.clear();
    }
}

#[cfg(test)]
fn test_scenarios(n: usize) -> Vec<(&'static str, Vec<(BatchKey, Rect)>)> {
    use crate::units::point;
    let r = |x: f32, y: f32, w: f32, h: f32| Rect { min: point(x, y), max: point(x + w, y + h) };

    let mut scenarios = Vec::new();
    // Image gallery: 8 columns of cards, an image and a caption per card.
    let mut gallery = Vec::new();
    for i in 0..n {
        let (col, row) = ((i % 8) as f32, (i / 8) as f32);
        gallery.push((0, r(col * 200.0, row * 250.0, 180.0, 180.0)));
        gallery.push((1, r(col * 200.0, row * 250.0 + 190.0, 180.0, 40.0)));
    }
    scenarios.push(("gallery", gallery));
    // List rows: a background, an icon and a label on top of it.
    let mut list = Vec::new();
    for i in 0..n {
        let y = i as f32 * 30.0;
        list.push((0, r(0.0, y, 1000.0, 28.0)));
        list.push((1, r(4.0, y + 4.0, 20.0, 20.0)));
        list.push((2, r(30.0, y + 6.0, 300.0, 16.0)));
    }
    scenarios.push(("list", list));
    // Scattered overlapping squares with 3 batch keys.
    let mut scatter = Vec::new();
    let mut seed = 12345u32;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for _ in 0..(n * 2) {
        let x = (rand() % 1900) as f32;
        let y = (rand() % (n as u32 * 5)) as f32;
        let s = 10.0 + (rand() % 80) as f32;
        scatter.push(((rand() % 3) as BatchKey, r(x, y, s, s)));
    }
    scenarios.push(("scatter", scatter));

    scenarios
}

/// Assigns each item to a batch, like a brush would. Batches are drawn
/// in the order of their index.
#[cfg(test)]
fn run_batcher(items: &[(BatchKey, Rect)]) -> Vec<BatchIndex> {
    use crate::units::point;
    let task = RenderTask {
        bounds: Rect { min: point(0.0, 0.0), max: point(1e6, 1e6) },
        target_rect: IntRect { min: SurfaceIntPoint::new(0, 0), max: SurfaceIntPoint::new(1_000_000, 1_000_000) },
        offset: SurfaceVector::new(0.0, 0.0),
        gpu_address: RenderTaskAdress::NONE,
    };
    let mut batcher = Batcher::new();
    batcher.begin(&task);
    batcher.set_render_task(&task);

    let mut next = 0;
    items.iter().map(|(key, rect)| {
        let idx = batcher.find_or_add_batch(0, next, key, rect, BatchFlags::empty());
        if idx == next {
            next += 1;
        }
        idx
    }).collect()
}

#[test]
fn batch_stores_are_isolated_per_pass() {
    let allocator = FrameAllocator::fallback();
    let mut a = BatchStore::new(allocator.clone());
    let b = BatchStore::new(allocator.clone());
    let mut items = FrameVec::new_in(allocator);

    items.push(1);
    items.push(2);
    a.get_or_create::<u32, u32, ()>(0)
        .batches
        .push((items, RenderPassConfig::default(), 3));

    assert_eq!(a.get::<u32, u32, ()>(0).unwrap().get(0).0, &[1, 2]);
    assert!(b.get::<u32, u32, ()>(0).is_none());
    assert!(b.is_empty());
}

#[test]
fn batching_respects_paint_order() {
    for (name, items) in test_scenarios(300) {
        let batches = run_batcher(&items);
        // An item painted later must not end up below an overlapping item
        // painted earlier, which happens if it is placed in an earlier batch.
        for j in 0..items.len() {
            for i in 0..j {
                if batches[i] > batches[j] {
                    assert!(
                        !items[i].1.intersects(&items[j].1),
                        "{name}: item {j} in batch {} is drawn below overlapping item {i} in batch {}",
                        batches[j], batches[i],
                    );
                }
            }
        }
    }
}

#[test]
#[ignore]
fn batching_scenarios() {
    // Timing and batch counts, run with:
    // cargo test --release -p core batching_scenarios -- --ignored --nocapture
    for (name, items) in test_scenarios(4000) {
        let mut best = f64::MAX;
        let mut num_batches = 0;
        for _ in 0..5 {
            let start = std::time::Instant::now();
            let batches = run_batcher(&items);
            best = best.min(start.elapsed().as_secs_f64() * 1000.0);
            num_batches = batches.iter().max().map_or(0, |b| b + 1);
        }
        println!("{name}: {} items, {num_batches} batches, {best:.3} ms", items.len());
    }
}
