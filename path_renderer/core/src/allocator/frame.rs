use header_buffer::allocator::scoped_allocator::{ScopedAllocator, ScopedAllocatorStorage};
use std::ptr::NonNull;

use super::ChunkPool;
use super::{AllocError, Allocator, BumpAllocator, BumpAllocatorStorage, Global, Layout};

pub type LocalFrameVec<T> = std::vec::Vec<T, BumpAllocator>;
pub type FrameVec<T> = std::vec::Vec<T, FrameAllocator>;
pub type FrameBox<T> = std::boxed::Box<T, FrameAllocator>;
pub type TmpVec<'l, T> = std::vec::Vec<T, ScopedAllocator<'l>>;

/// A reference-counted handle to the current frame's bump allocator.
///
/// The handle does not borrow from the allocator storage. It can be copied into
/// any frame-scoped data structure. The storage panics when dropped if any
/// handles or allocations are still alive.
#[derive(Clone)]
pub struct FrameAllocator {
    inner: FrameAllocatorInner,
}

#[derive(Clone)]
enum FrameAllocatorInner {
    Bump(BumpAllocator),
    Global,
}

impl FrameAllocator {
    /// Create an allocator that falls back to the global allocator.
    ///
    /// Used by tests and code that is not attached to a frame.
    pub fn fallback() -> Self {
        FrameAllocator {
            inner: FrameAllocatorInner::Global,
        }
    }
}

unsafe impl Send for FrameAllocator {}

unsafe impl Allocator for FrameAllocator {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        match &self.inner {
            FrameAllocatorInner::Bump(allocator) => allocator.allocate(layout),
            FrameAllocatorInner::Global => Global.allocate(layout),
        }
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        match &self.inner {
            FrameAllocatorInner::Bump(allocator) => unsafe { allocator.deallocate(ptr, layout) },
            FrameAllocatorInner::Global => unsafe { Global.deallocate(ptr, layout) },
        }
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match &self.inner {
            FrameAllocatorInner::Bump(allocator) => unsafe {
                allocator.grow(ptr, old_layout, new_layout)
            },
            FrameAllocatorInner::Global => unsafe { Global.grow(ptr, old_layout, new_layout) },
        }
    }

    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match &self.inner {
            FrameAllocatorInner::Bump(allocator) => unsafe {
                allocator.shrink(ptr, old_layout, new_layout)
            },
            FrameAllocatorInner::Global => unsafe { Global.shrink(ptr, old_layout, new_layout) },
        }
    }
}

/// Storage for a frame allocator.
///
/// This lives in [`crate::instance::Frame`] and must outlive all
/// [`FrameAllocator`] handles and all allocations made through them. Dropping
/// it with live handles or allocations panics.
pub struct FrameAllocatorStorage {
    inner: BumpAllocatorStorage,
}

impl FrameAllocatorStorage {
    pub fn new(chunks: ChunkPool) -> Self {
        FrameAllocatorStorage {
            inner: BumpAllocatorStorage::new(chunks),
        }
    }

    /// Create a handle for the current frame.
    pub fn allocator(&self) -> FrameAllocator {
        FrameAllocator {
            inner: FrameAllocatorInner::Bump(self.inner.allocator()),
        }
    }

    pub fn allocation_count(&self) -> i32 {
        self.inner.allocation_count()
    }

    pub fn ref_count(&self) -> i32 {
        self.inner.ref_count()
    }
}

unsafe impl Send for FrameAllocatorStorage {}

/// Per-worker allocators.
pub struct WorkerAllocators {
    pub local: BumpAllocatorStorage,
    pub frame: super::ConcurrentBumpAllocatorStorage,
    pub tmp: ScopedAllocatorStorage,
}

impl WorkerAllocators {
    pub fn new(chunks: ChunkPool) -> WorkerAllocators {
        WorkerAllocators {
            local: BumpAllocatorStorage::new(chunks.clone()),
            frame: super::ConcurrentBumpAllocatorStorage::new(chunks.clone()),
            tmp: ScopedAllocatorStorage::new(chunks),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn allocations_and_handles_are_released() {
        let storage = FrameAllocatorStorage::new(ChunkPool::new());
        let allocator = storage.allocator();

        let mut values: FrameVec<u32> = FrameVec::new_in(allocator);
        for i in 0..1024 {
            values.push(i);
        }
        assert_eq!(&values[..], &(0..1024).collect::<std::vec::Vec<_>>()[..]);

        drop(values);
        assert_eq!(storage.allocation_count(), 0);
        assert_eq!(storage.ref_count(), 0);
        drop(storage);
    }

    #[test]
    fn dropping_storage_with_handles_panics() {
        let storage = FrameAllocatorStorage::new(ChunkPool::new());
        let allocator = storage.allocator();

        let result = catch_unwind(AssertUnwindSafe(|| drop(storage)));
        assert!(result.is_err());

        drop(allocator);
    }

    #[test]
    fn dropping_storage_with_allocations_panics() {
        let storage = FrameAllocatorStorage::new(ChunkPool::new());
        let allocator = storage.allocator();
        let values: FrameVec<u32> = FrameVec::with_capacity_in(64, allocator);
        std::mem::forget(values);

        let result = catch_unwind(AssertUnwindSafe(|| drop(storage)));
        assert!(result.is_err());
    }
}
