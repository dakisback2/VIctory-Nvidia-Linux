//! Methods of COM objects hooked by patching their vtables in place while
//! keeping every object's `lpVtbl` pointer untouched.
//!
//! Leaving `lpVtbl` intact is required for vkd3d-proton on Linux, whose
//! `impl_from_ID3D12*` helpers validate `iface->lpVtbl == &d3d12_*_vtbl`
//! (e.g. inside `ExecuteCommandLists` and `CreateCommittedResource`) and
//! return `NULL` if an object's vtable pointer is swapped to a heap copy.
//! Per-object state and hook membership live in [`OBJECTS`], keyed by object
//! pointer, so unhooked objects of the same class pass straight through to
//! their original methods.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

/// Methods in a copied table: more than any D3D12 interface has.
pub(super) const SLOTS: usize = 512;

/// Maximum distinct COM vtables patched in place.
const MAX_TABLES: usize = 32;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO_USIZE: AtomicUsize = AtomicUsize::new(0);

/// Lock-free map of patched vtable address -> saved original table copy.
static TABLE_KEYS: [AtomicUsize; MAX_TABLES] = [ZERO_USIZE; MAX_TABLES];
static TABLE_ORIG: [AtomicUsize; MAX_TABLES] = [ZERO_USIZE; MAX_TABLES];
static TABLE_HAVE: [AtomicUsize; MAX_TABLES] = [ZERO_USIZE; MAX_TABLES];
static TABLE_LEN: AtomicUsize = AtomicUsize::new(0);

/// Serializes in-place vtable patching / unpatching.
static PATCH_LOCK: Mutex<()> = Mutex::new(());

/// Hooked COM objects: `this as usize -> state as usize`.
static OBJECTS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());

/// Original method pointers for [`noted`] trampolines, indexed by `AT`.
static ORIG_NOTED: [AtomicUsize; CLASSES * SLOTS] = [ZERO_USIZE; CLASSES * SLOTS];

/// Maps each `noted::<AT>` trampoline address back to its `AT` index.
static NOTED_INDEX: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

fn find_table(vtbl: usize) -> Option<usize> {
    let n = TABLE_LEN.load(Ordering::Acquire);
    for i in 0..n {
        if TABLE_KEYS[i].load(Ordering::Relaxed) == vtbl {
            return Some(i);
        }
    }
    None
}

/// The object's own method table, as `T` (an interface's `_Vtbl`).
///
/// # Safety
/// `this` is a live COM object of an interface `T` is the table of.
pub(super) unsafe fn orig<T>(this: *mut c_void) -> &'static T {
    // SAFETY: a live COM object starts with its vtable pointer.
    unsafe {
        let vtbl = *this.cast::<usize>();
        if let Some(i) = find_table(vtbl) {
            return &*(TABLE_ORIG[i].load(Ordering::Relaxed) as *const T);
        }
        &*(vtbl as *const T)
    }
}

/// What [`install`] was given for `this`, or `None` if `this` is not hooked.
///
/// # Safety
/// If `this` was passed to [`install`], `T` is what `state` pointed at.
pub(super) unsafe fn try_state<T>(this: *mut c_void) -> Option<&'static T> {
    let ptr = OBJECTS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(this as usize))
        .copied()?;
    if ptr == 0 {
        return None;
    }
    // SAFETY: the caller's.
    Some(unsafe { &*(ptr as *const T) })
}

/// Removes a destroyed COM object from [`OBJECTS`] so a later allocation at
/// the same address does not inherit stale state.
pub(super) fn forget(ptr: usize) {
    OBJECTS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ptr);
}

/// Bytes readable from `at` on (up to a limit): what is copied of a table
/// must not run past its module's data.
fn readable(at: usize, most: usize) -> usize {
    use windows_sys::Win32::System::Memory::*;
    let mut end = at;
    while end < at + most {
        // SAFETY: a plain query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        let n = unsafe {
            VirtualQuery(
                end as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        const READ: u32 = PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY;
        if n == 0
            || info.State != MEM_COMMIT
            || info.Protect & READ == 0
            || info.Protect & PAGE_GUARD != 0
        {
            break;
        }
        end = info.BaseAddress as usize + info.RegionSize;
    }
    end.min(at + most) - at
}

/// Overwrites `vtbl[min..=max]` where `new[i] != cur[i]`, temporarily making
/// those pages writable.
unsafe fn write_vtable_slots(vtbl: usize, cur: &[usize], new: &[usize], have: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut min_i = usize::MAX;
    let mut max_i = 0usize;
    for i in 0..have {
        if new[i] != cur[i] {
            min_i = min_i.min(i);
            max_i = max_i.max(i);
        }
    }
    if min_i > max_i {
        return;
    }
    let start = (vtbl + min_i * size_of::<usize>()) as *const c_void;
    let len = (max_i - min_i + 1) * size_of::<usize>();
    let mut old = 0u32;
    // SAFETY: `start..start+len` lies within the object's live COM vtable.
    let ok = unsafe { VirtualProtect(start, len, PAGE_READWRITE, &mut old) };
    assert!(ok != 0, "VirtualProtect(PAGE_READWRITE) on COM vtable failed");
    for i in min_i..=max_i {
        if new[i] != cur[i] {
            // SAFETY: slot `i` is inside the writable range just protected.
            unsafe {
                let slot = AtomicUsize::from_ptr((vtbl as *mut usize).add(i));
                slot.store(new[i], Ordering::Release);
            }
        }
    }
    let mut dummy = 0u32;
    // SAFETY: restores the page's prior protection.
    unsafe {
        let _ = VirtualProtect(start, len, old, &mut dummy);
    }
}

/// Hooks `this` by patching its COM vtable in place (up to `limit` slots, the
/// highest interface version `this` actually implements) and registering
/// `state` in [`OBJECTS`]. Returns `false` if `this` is already registered
/// and its current vtable is already patched.
///
/// # Safety
/// `this` is a live COM object implementing at least `limit` vtable slots;
/// what `patch` puts into `0..limit` are functions of those methods' types.
pub(super) unsafe fn install(
    this: *mut c_void,
    state: *const c_void,
    limit: usize,
    patch: impl FnOnce(&mut [usize; SLOTS]),
) -> bool {
    // SAFETY: a live COM object starts with its vtable pointer.
    let vtbl = unsafe { *this.cast::<usize>() };
    let already_obj = OBJECTS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&(this as usize));
    if already_obj && find_table(vtbl).is_some() {
        return false;
    }
    {
        let _guard = PATCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if find_table(vtbl).is_none() {
            let have = (readable(vtbl, SLOTS * size_of::<usize>()) / size_of::<usize>())
                .min(limit)
                .min(SLOTS);
            let mut orig = Box::new([0usize; SLOTS]);
            // SAFETY: `have` entries are readable within the object's vtable.
            unsafe {
                std::ptr::copy_nonoverlapping(vtbl as *const usize, orig.as_mut_ptr(), have);
            }
            let mut new = *orig;
            patch(&mut new);
            {
                let noted = NOTED_INDEX.lock().unwrap_or_else(|e| e.into_inner());
                for i in 0..have {
                    if new[i] != orig[i]
                        && let Some(&at) = noted.get(&new[i])
                    {
                        ORIG_NOTED[at].store(orig[i], Ordering::Release);
                    }
                }
            }
            let orig_ref: &'static [usize; SLOTS] = Box::leak(orig);
            let idx = TABLE_LEN.load(Ordering::Relaxed);
            assert!(idx < MAX_TABLES, "too many distinct COM vtables patched");
            TABLE_ORIG[idx].store(orig_ref.as_ptr() as usize, Ordering::Relaxed);
            TABLE_HAVE[idx].store(have, Ordering::Relaxed);
            TABLE_KEYS[idx].store(vtbl, Ordering::Relaxed);
            // Publish original table BEFORE patching `vtbl` so concurrent
            // callers immediately find `orig(this)`.
            TABLE_LEN.store(idx + 1, Ordering::Release);
            // SAFETY: `0..have` belongs to `this`'s COM interface vtable.
            unsafe { write_vtable_slots(vtbl, orig_ref, &new, have) };
        }
    }
    OBJECTS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(this as usize, state as usize);
    !already_obj
}

/// The table the object points at.
///
/// # Safety
/// `this` is a live COM object.
pub(super) unsafe fn table(this: *mut c_void) -> usize {
    // SAFETY: the caller's.
    unsafe { *this.cast::<usize>() }
}

/// Whether `this` is a hooked object whose vtable is patched.
///
/// # Safety
/// `this` is a live COM object.
pub(super) unsafe fn ours(this: *mut c_void) -> bool {
    // SAFETY: the caller's.
    let vtbl = unsafe { table(this) };
    find_table(vtbl).is_some()
        && OBJECTS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&(this as usize))
}

/// After a method that may have switched the object's vtable pointer to
/// another COM vtable (e.g. `ID3D12GraphicsCommandList::Reset` on Windows):
/// patches the new vtable in place if it is not patched yet.
///
/// # Safety
/// As [`install`].
pub(super) unsafe fn again(
    this: *mut c_void,
    before: usize,
    limit: usize,
    patch: impl FnOnce(&mut [usize; SLOTS]),
) {
    // SAFETY: the caller's.
    let now = unsafe { table(this) };
    if now == before || find_table(now).is_some() {
        return;
    }
    let state = OBJECTS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(this as usize))
        .copied()
        .unwrap_or(0) as *const c_void;
    // SAFETY: the caller's.
    unsafe {
        install(this, state, limit, patch);
    }
}

/// Unregisters `this` from [`OBJECTS`]; when no hooked objects remain,
/// restores all patched vtables to their original entries (tests).
///
/// # Safety
/// `this` is a live object, used by no other thread now.
pub(super) unsafe fn remove(this: *mut c_void) {
    let empty = {
        let mut objs = OBJECTS.write().unwrap_or_else(|e| e.into_inner());
        objs.remove(&(this as usize));
        objs.is_empty()
    };
    if empty {
        let _guard = PATCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n = TABLE_LEN.load(Ordering::Acquire);
        for i in 0..n {
            let vtbl = TABLE_KEYS[i].load(Ordering::Relaxed);
            let orig_ptr = TABLE_ORIG[i].load(Ordering::Relaxed) as *const [usize; SLOTS];
            let have = TABLE_HAVE[i].load(Ordering::Relaxed);
            if vtbl != 0 && !orig_ptr.is_null() && have > 0 {
                // SAFETY: restores the slots we patched in `install`.
                unsafe {
                    let cur = std::slice::from_raw_parts(vtbl as *const usize, have);
                    write_vtable_slots(vtbl, cur, &*orig_ptr, have);
                }
            }
            TABLE_KEYS[i].store(0, Ordering::Relaxed);
            TABLE_ORIG[i].store(0, Ordering::Relaxed);
            TABLE_HAVE[i].store(0, Ordering::Relaxed);
        }
        TABLE_LEN.store(0, Ordering::Release);
    }
}

/// Classes of [`uncounted`] calls.
pub(super) const LIST: usize = 0;
pub(super) const DEVICE: usize = 1;
pub(super) const QUEUE: usize = 2;
const CLASSES: usize = 3;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static COUNTS: [AtomicU64; CLASSES * SLOTS] = [ZERO; CLASSES * SLOTS];

/// How often a method the recorder does not record was called.
pub(super) fn count(class: usize, slot: usize) -> u64 {
    COUNTS[class * SLOTS + slot].load(Ordering::Relaxed)
}

/// A method the recorder does not know how to record: counts the call in
/// [`COUNTS`] and tail-jumps to the saved original method in [`ORIG_NOTED`].
/// Any arguments pass untouched.
#[unsafe(naked)]
unsafe extern "system" fn noted<const AT: usize>() {
    core::arch::naked_asm!(
        "lock inc qword ptr [rip + {counts} + {at} * 8]",
        "jmp qword ptr [rip + {orig} + {at} * 8]",
        counts = sym COUNTS,
        orig = sym ORIG_NOTED,
        at = const AT,
    )
}

/// [`noted`] for method `SLOT` of a class, `AT` being `class * SLOTS + slot`.
pub(super) fn noted_entry<const AT: usize>() -> usize {
    let addr = noted::<AT> as *const () as usize;
    NOTED_INDEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(addr, AT);
    addr
}

/// The slot of a method in its table.
macro_rules! method {
    ($vtbl:ident . $name:ident) => {
        std::mem::offset_of!(windows::Win32::Graphics::Direct3D12::$vtbl, $name) / 8
    };
}
pub(super) use method;

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct Vtbl {
        methods: [usize; 8],
    }

    #[repr(C)]
    struct Object {
        vtbl: *const Vtbl,
        value: u64,
    }

    unsafe extern "system" fn add(
        this: *mut c_void,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: f64,
    ) -> u64 {
        // SAFETY: one of the test's objects.
        unsafe { (*this.cast::<Object>()).value + a + b + c + d + e as u64 }
    }

    type Add = unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, f64) -> u64;

    unsafe extern "system" fn double(
        this: *mut c_void,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: f64,
    ) -> u64 {
        // SAFETY: an object whose vtable's first method is `add`.
        unsafe {
            let first = orig::<[Add; 1]>(this)[0];
            let base = first(this, a, b, c, d, e);
            match try_state::<u64>(this) {
                Some(extra) => base * 2 + *extra,
                None => base,
            }
        }
    }

    unsafe fn call(object: &mut Object, slot: usize) -> u64 {
        // SAFETY: an entry of `Add`'s type.
        unsafe {
            let f: Add = std::mem::transmute((*object.vtbl).methods[slot]);
            f((&raw mut *object).cast(), 1, 2, 3, 4, 5.0)
        }
    }

    #[test]
    fn one_object_is_changed_and_changed_back() {
        static STATE: u64 = 1000;
        let vtbl = Vtbl {
            methods: [add as *const () as usize; 8],
        };
        let mut a = Object {
            vtbl: &vtbl,
            value: 100,
        };
        let mut b = Object {
            vtbl: &vtbl,
            value: 200,
        };
        // SAFETY: the test's objects; entries of `Add`'s type.
        unsafe {
            let this: *mut c_void = (&raw mut a).cast();
            let patch = |t: &mut [usize; SLOTS]| {
                t[0] = double as *const () as usize;
                t[2] = noted_entry::<{ QUEUE * SLOTS + 2 }>();
            };
            assert!(install(this, (&raw const STATE).cast(), 8, patch));
            assert!(
                !install(this, (&raw const STATE).cast(), 8, patch),
                "only once"
            );
            // `lpVtbl` pointer itself must stay identical (vkd3d-proton invariant).
            assert!(std::ptr::eq(a.vtbl, &vtbl));
            assert_eq!(call(&mut a, 0), 230 + 1000);
            assert_eq!(call(&mut a, 1), 115);
            assert_eq!(call(&mut b, 0), 215, "other objects are untouched");
            // Counted, and passed on with all its arguments.
            let before = count(QUEUE, 2);
            assert_eq!(call(&mut a, 2), 115);
            assert_eq!(call(&mut a, 2), 115);
            assert_eq!(count(QUEUE, 2), before + 2);
            // A method that switches the object to another vtable.
            let before_vtbl = table(this);
            assert!(ours(this));
            let other = Vtbl {
                methods: [add as *const () as usize; 8],
            };
            a.vtbl = &other;
            assert!(!ours(this));
            again(this, before_vtbl, 8, patch);
            assert!(ours(this) && std::ptr::eq(a.vtbl, &other));
            assert_eq!(call(&mut a, 0), 230 + 1000);
            remove(this);
            assert!(std::ptr::eq(a.vtbl, &other));
            assert_eq!(call(&mut a, 0), 115);
            assert_eq!(call(&mut b, 0), 215);
        }
    }
}
