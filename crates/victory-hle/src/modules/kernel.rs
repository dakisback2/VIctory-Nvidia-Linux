//! Overrides of shared Windows APIs whose console meaning differs.
//!
//! Only the differences live here; everything else passes through to the
//! host (see `HostPolicy`).
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::{CStr, OsStr, c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, RwLock};

use crate::{HleModule, HostPolicy, hle_export, registry, runtime};

/// `GetModuleHandleW(NULL)` must return the title's image, not our exe;
/// title images and our console modules are found by name.
pub extern "system" fn GetModuleHandleW(name: *const u16) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    with_wide(name, |s| find_module(s, false)).unwrap_or_else(|| host::get_module_handle_w(name))
}

/// See [`GetModuleHandleW`].
pub extern "system" fn GetModuleHandleA(name: *const u8) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    find_module(&narrow_cow(name), false).unwrap_or_else(|| host::get_module_handle_a(name))
}

/// A NUL-terminated string from the title (borrows without allocating for
/// valid UTF-8/ASCII names).
fn narrow_cow<'a>(text: *const u8) -> Cow<'a, str> {
    // SAFETY: the title passes a NUL-terminated string.
    unsafe { CStr::from_ptr(text.cast()) }.to_string_lossy()
}

/// A NUL-terminated string from the title.
fn narrow(text: *const u8) -> String {
    narrow_cow(text).into_owned()
}

/// Decodes a NUL-terminated UTF-16 string onto a stack buffer when pure ASCII
/// and `<= 260` code units (eliminating heap allocation on hot module lookups).
fn with_wide<R>(text: *const u16, f: impl FnOnce(&str) -> R) -> R {
    const STACK_MAX: usize = 260;
    let mut buf = [0u8; STACK_MAX];
    let mut i = 0;
    // SAFETY: the title passes a NUL-terminated UTF-16 string.
    unsafe {
        while i < STACK_MAX {
            let u = *text.add(i);
            if u == 0 {
                // SAFETY: every written byte is `< 0x80` (valid ASCII / UTF-8).
                let s = std::str::from_utf8_unchecked(&buf[..i]);
                return f(s);
            }
            if u >= 0x80 {
                break;
            }
            buf[i] = u as u8;
            i += 1;
        }
    }
    f(&wide(text))
}

/// See [`narrow`].
fn wide(text: *const u16) -> String {
    // SAFETY: the title passes a NUL-terminated string.
    unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    }
}

/// A title image's path is its original file, not our cache copy;
/// `NULL` means the title's exe.
pub extern "system" fn GetModuleFileNameW(module: *mut c_void, out: *mut u16, size: u32) -> u32 {
    let Some(path) = title_path(module) else {
        return host::get_module_file_name_w(module, out, size);
    };
    let wide: Vec<u16> = path.encode_utf16().collect();
    copy_truncated(&wide, title_buffer(out, size))
}

/// See [`GetModuleFileNameW`].
pub extern "system" fn GetModuleFileNameA(module: *mut c_void, out: *mut u8, size: u32) -> u32 {
    let Some(path) = title_path(module) else {
        return host::get_module_file_name_a(module, out, size);
    };
    copy_truncated(path.as_bytes(), title_buffer(out, size))
}

/// The title's buffer of `size` elements; none for a null pointer (a slice
/// may not start at null, even an empty one, so `(NULL, 0)` would be
/// undefined behaviour).
fn title_buffer<'a, T>(out: *mut T, size: u32) -> &'a mut [T] {
    if out.is_null() {
        return &mut [];
    }
    // SAFETY: the title passes a buffer of `size` elements.
    unsafe { std::slice::from_raw_parts_mut(out, size as usize) }
}

fn title_path(module: *mut c_void) -> Option<String> {
    let base = if module.is_null() {
        runtime::main_image()?
    } else {
        module as usize
    };
    Some(runtime::image_path(base)?.to_string_lossy().into_owned())
}

/// `GetModuleFileName`'s contract: copy with a NUL; if it does not fit,
/// truncate to the buffer, report `ERROR_INSUFFICIENT_BUFFER` and return
/// the buffer size.
fn copy_truncated<T: Copy + Default>(text: &[T], out: &mut [T]) -> u32 {
    let Some(room) = out.len().checked_sub(1) else {
        host::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    };
    let n = text.len().min(room);
    out[..n].copy_from_slice(&text[..n]);
    out[n] = T::default();
    if n < text.len() {
        host::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return out.len() as u32;
    }
    n as u32
}

const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

/// Console-only DLLs we implement load as a pseudo handle (titles load
/// `xgameruntime.dll` this way), the title's DLLs as the images we map
/// (on first use if nothing imports them); anything else loads on the host.
pub extern "system" fn LoadLibraryExA(
    name: *const u8,
    file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let Some(handle) = find_module(&narrow_cow(name), runs_code(flags))
    {
        return handle;
    }
    host::load_library_ex_a(name, file, flags)
}

/// See [`LoadLibraryExA`].
pub extern "system" fn LoadLibraryExW(
    name: *const u16,
    file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let Some(handle) = with_wide(name, |s| find_module(s, runs_code(flags)))
    {
        return handle;
    }
    host::load_library_ex_w(name, file, flags)
}

/// False for loads as data or resources (`DONT_RESOLVE_DLL_REFERENCES`,
/// `LOAD_LIBRARY_AS_DATAFILE(_EXCLUSIVE)`, `AS_IMAGE_RESOURCE`): those run
/// no code, so a title DLL we have not mapped can go to the host.
fn runs_code(flags: u32) -> bool {
    flags & (0x1 | 0x2 | 0x20 | 0x40) == 0
}

pub extern "system" fn LoadLibraryA(name: *const u8) -> *mut c_void {
    LoadLibraryExA(name, std::ptr::null_mut(), 0)
}

pub extern "system" fn LoadLibraryW(name: *const u16) -> *mut c_void {
    LoadLibraryExW(name, std::ptr::null_mut(), 0)
}

/// Looks up our implementations behind a pseudo handle; real modules go to
/// the host.
pub extern "system" fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void {
    // `NULL` is the process's exe, which for the title is its own image.
    let module = if module.is_null() {
        runtime::main_image().unwrap_or(0) as *mut c_void
    } else {
        module
    };
    let Some(m) = registry().iter().find(|m| handle(m) == module) else {
        return host_override(module, name).unwrap_or_else(|| host::get_proc_address(module, name));
    };
    // Values below 0x10000 are ordinals; we export by name only.
    if (name as usize) < 0x1_0000 {
        tracing::warn!(
            module = m.name,
            ordinal = name as usize,
            "GetProcAddress by ordinal"
        );
        return std::ptr::null_mut();
    }
    // SAFETY: not an ordinal, so the title passes a NUL-terminated name.
    let name = unsafe { CStr::from_ptr(name.cast()) }.to_string_lossy();
    match m.exports.iter().find(|e| e.name == name) {
        Some(e) => e.address as *mut c_void,
        None => {
            tracing::warn!(module = m.name, %name, "GetProcAddress: not implemented");
            std::ptr::null_mut()
        }
    }
}

/// Cached basenames of host module handles (`HMODULE -> "kernel32.dll"`) to
/// avoid repeated `GetModuleFileNameW` syscalls + UTF-16 decoding on
/// `GetProcAddress`. Evicted on `FreeLibrary`.
static HOST_MODULE_NAMES: LazyLock<RwLock<HashMap<usize, Arc<str>>>> =
    LazyLock::new(Default::default);

fn host_module_file(module: *mut c_void) -> Option<Arc<str>> {
    let key = module as usize;
    if let Some(cached) = HOST_MODULE_NAMES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        return Some(cached);
    }
    let mut path = [0u16; 260];
    let len = host::get_module_file_name_w(module, path.as_mut_ptr(), path.len() as u32) as usize;
    if len == 0 {
        return None;
    }
    let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
    let file = path.rsplit(['\\', '/']).next()?;
    let file: Arc<str> = Arc::from(file);
    let mut cache = HOST_MODULE_NAMES.write().unwrap_or_else(|e| e.into_inner());
    if cache.len() < 512 {
        cache.insert(key, file.clone());
    }
    Some(file)
}

/// What a host module's `name` (or ordinal) is bound to at import binding
/// when we override it: a title that looks a function up by name must not
/// get past our overrides (the network guard, path rewriting).
fn host_override(module: *mut c_void, name: *const u8) -> Option<*mut c_void> {
    if module.is_null() {
        return None;
    }
    let symbol: Cow<'_, str> = if (name as usize) < 0x1_0000 {
        Cow::Owned(format!("#{}", name as usize))
    } else {
        narrow_cow(name)
    };
    // Lock-free early reject: almost every `GetProcAddress` asks for a host
    // symbol we do not override, skipping `IMAGE_PATHS` and `HOST_MODULE_NAMES`.
    if !crate::registry::has_export(&symbol) {
        return None;
    }
    if runtime::has_image(module as usize) {
        return None;
    }
    let file = host_module_file(module)?;
    crate::registry::lookup(&file, &symbol).map(|address| address as *mut c_void)
}

/// Our pseudo modules and the title's images stay loaded: `LoadLibrary`
/// took no reference on them, so the host's count must not drop.
pub extern "system" fn FreeLibrary(module: *mut c_void) -> i32 {
    if registry().iter().any(|m| handle(m) == module) || runtime::has_image(module as usize) {
        return 1;
    }
    let ok = host::free_library(module);
    let key = module as usize;
    if HOST_MODULE_NAMES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&key)
    {
        HOST_MODULE_NAMES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }
    ok
}

/// Title images hear of thread starts and ends from us, not from the
/// Windows loader (`victory_loader::disable_thread_calls`).
pub extern "system" fn DisableThreadLibraryCalls(module: *mut c_void) -> i32 {
    host::disable_thread_library_calls(module)
}

/// Title debug output goes to our log (no debugger needs to be attached).
pub extern "system" fn OutputDebugStringA(text: *const u8) {
    if !text.is_null() {
        let text = narrow(text);
        host::note_title_output(text.trim());
        tracing::info!(target: "title", "{}", text.trim_end());
    }
}

/// See [`OutputDebugStringA`].
pub extern "system" fn OutputDebugStringW(text: *const u16) {
    if !text.is_null() {
        let text = wide(text);
        host::note_title_output(text.trim());
        tracing::info!(target: "title", "{}", text.trim_end());
    }
}

/// The CRT's `exit`, through which the title's entry point returns: logs
/// the code and the caller, then exits on the host.
pub extern "C" fn exit(code: i32) -> ! {
    tracing::warn!(code, from = %host::callers(), "title exits");
    host::exit(code)
}

/// The CRT's `abort` (also reached from `terminate`): logged like [`exit`].
pub extern "C" fn abort() -> ! {
    tracing::error!(from = %host::callers(), "title aborts");
    host::abort()
}

/// The CRT's `terminate` and the STL's invalid-argument exit: logged, then
/// the host's `abort`.
pub extern "C" fn terminate() -> ! {
    tracing::error!(from = %host::callers(), "title calls terminate");
    host::abort()
}

/// See [`terminate`].
pub extern "C" fn _invalid_parameter_noinfo_noreturn() -> ! {
    tracing::error!(from = %host::callers(), "title passed an invalid parameter");
    host::abort()
}

/// The title's unhandled-exception filter. Ours stands in front of it and
/// reports the crash first; the title still gets its own back.
static TITLE_FILTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub extern "system" fn SetUnhandledExceptionFilter(filter: usize) -> usize {
    host::set_unhandled_exception_filter(report_unhandled);
    TITLE_FILTER.swap(filter, std::sync::atomic::Ordering::AcqRel)
}

extern "system" fn report_unhandled(info: *const c_void) -> i32 {
    host::report_unhandled(info);
    match TITLE_FILTER.load(std::sync::atomic::Ordering::Acquire) {
        0 => 0, // EXCEPTION_CONTINUE_SEARCH
        filter => {
            type Filter = extern "system" fn(*const c_void) -> i32;
            // SAFETY: the title registered this filter.
            let filter: Filter = unsafe { std::mem::transmute(filter) };
            filter(info)
        }
    }
}

/// See [`exit`]; only the current process is logged.
pub extern "system" fn TerminateProcess(process: *mut c_void, code: u32) -> i32 {
    if process as isize == -1 {
        tracing::warn!(code, from = %host::callers(), "title terminates the process");
    }
    host::terminate_process(process, code)
}

/// The pseudo handle of one of our modules: its address, never a real image.
fn handle(m: &HleModule) -> *mut c_void {
    m as *const HleModule as *mut c_void
}

/// The title's images and our console modules by name; `None` leaves the
/// name to the host, which only DLLs `HostPolicy` passes through get (as at
/// import binding); others fail. With `load`, a title DLL not mapped yet is
/// mapped now.
fn find_module(path: &str, load: bool) -> Option<*mut c_void> {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    // As the Windows loader does, a name without extension means a DLL.
    let file: Cow<'_, str> = if file.contains('.') {
        Cow::Borrowed(file)
    } else {
        Cow::Owned(format!("{file}.dll"))
    };
    // Loads go through the title DLL loader first: it waits for a DLL that
    // another thread is still initialising, as the Windows loader lock does.
    if load {
        match runtime::load_title_dll(&file) {
            Ok(Some(base)) => return Some(base as *mut c_void),
            Ok(None) => {}
            // Not the host: it would load the unpatched DLL from the title's folder.
            Err(error) => {
                tracing::error!(dll = %file, %error, "mapping a title DLL failed");
                host::set_last_error(ERROR_MOD_NOT_FOUND);
                return Some(std::ptr::null_mut());
            }
        }
    }
    if let Some(base) = runtime::image_named(&file) {
        return Some(base as *mut c_void);
    }
    // DLLs the host has too are real host modules, whatever `--strict` says.
    let host_dll = HostPolicy::default_allows(&file);
    if !host_dll && let Some(m) = registry().iter().find(|m| m.serves(&file)) {
        if load {
            tracing::info!(dll = %file, "loaded as a pseudo module");
        }
        return Some(handle(m));
    }
    if host_dll {
        return None;
    }
    // Any other host DLL (wininet, urlmon, ...) is beyond what we guard, and
    // the console does not have it.
    refuse(&file);
    host::set_last_error(ERROR_MOD_NOT_FOUND);
    Some(std::ptr::null_mut())
}

/// Logs a DLL name the title is refused, once.
fn refuse(file: &str) {
    static REFUSED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let file = file.to_ascii_lowercase();
    let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if !refused.contains(&file) {
        tracing::warn!(dll = file, "a host DLL outside the host policy: refused");
        refused.push(file);
    }
}

const ERROR_MOD_NOT_FOUND: u32 = 126;

/// The title's argument list: the program, then what was given after `--`.
/// The host's own would be ours (`victory run <exe> ...`), and the title
/// looks at fixed places in it (`-skipToIIS` only as the first argument).
struct TitleArgv {
    count: std::cell::UnsafeCell<i32>,
    list: std::cell::UnsafeCell<*mut *mut c_char>,
}

// SAFETY: never written here after it was made; the title's C runtime start
// reads it once, on one thread.
unsafe impl Send for TitleArgv {}
// SAFETY: as above.
unsafe impl Sync for TitleArgv {}

/// Kept for the whole run: the title holds on to the pointers.
fn title_argv(program: &str, args: &[String]) -> TitleArgv {
    let list: Vec<*mut c_char> = std::iter::once(program)
        .chain(args.iter().map(String::as_str))
        .filter_map(|a| std::ffi::CString::new(a).ok())
        .map(std::ffi::CString::into_raw)
        .collect();
    let count = list.len() as i32;
    // `argv[argc]` is null.
    let list: Box<[*mut c_char]> = list.into_iter().chain(Some(std::ptr::null_mut())).collect();
    TitleArgv {
        count: count.into(),
        list: Box::leak(list).as_mut_ptr().into(),
    }
}

fn argv() -> &'static TitleArgv {
    static ARGV: std::sync::OnceLock<TitleArgv> = std::sync::OnceLock::new();
    ARGV.get_or_init(|| {
        // The program's name stays what the host says (as it was before).
        let program = std::env::args_os().next().unwrap_or_default();
        let args = runtime::title_args();
        tracing::info!(?args, "the title's arguments");
        title_argv(&program.to_string_lossy(), args)
    })
}

/// See [`TitleArgv`].
pub extern "C" fn __p___argc() -> *mut i32 {
    argv().count.get()
}

/// See [`TitleArgv`].
pub extern "C" fn __p___argv() -> *mut *mut *mut c_char {
    argv().list.get()
}

/// The title's thread priorities, but for the lowest two, which become
/// "below normal". Six of the title's threads run at "idle", the streaming
/// pager's among them; on the console they have what the rest of the title
/// leaves of its cores. A PC's processors are also wanted by other programs
/// and by our own workers (sixteen when pipelines are made): with every
/// one of them busy such a thread ran once in four seconds or so, when the
/// host's scheduler took pity, and the loading that waits for it with it
/// (run stream-3: loads seen to be done 1.1 s late on average, 4.8 s at
/// worst). `VICTORY_TITLE_PRIORITIES=0`: as the title sets them.
fn title_priority(asked: i32) -> i32 {
    const IDLE: i32 = -15;
    const LOWEST: i32 = -2;
    const BELOW_NORMAL: i32 = -1;
    match asked {
        IDLE..=LOWEST => BELOW_NORMAL,
        other => other,
    }
}

/// [`title_priority`].
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    static AS_SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let as_set = *AS_SET.get_or_init(|| std::env::var_os("VICTORY_TITLE_PRIORITIES").is_some_and(|v| v == "0"));
    let priority = if as_set { priority } else { title_priority(priority) };
    #[cfg(windows)]
    {
        // SAFETY: the title passes a thread handle.
        unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(thread, priority) }
    }
    #[cfg(not(windows))]
    {
        let _ = (thread, priority);
        1
    }
}

const ERROR_INVALID_PARAMETER: u32 = 87;

/// How console thread-affinity pins are mapped on high-core-count PCs.
///
/// Console titles pin threads onto their fixed 7-core Xbox topology (often
/// placing several threads onto the same single core mask). On a 16+ thread
/// host, hard-pinning multiple game threads onto one core starves them while
/// dozens of cores sit idle:
/// - `Soft` (default on `>= 16` CPUs): keeps the full process affinity mask
///   (respecting `taskset` / `WINE_CPU_TOPOLOGY`) and passes single-core masks
///   as a soft `SetThreadIdealProcessor` locality hint.
/// - `Mask(bits)` (`VICTORY_TITLE_AFFINITY=mask:0x3f00003f` or `0xfff000fff`):
///   constrains ONLY guest title threads to an L3-local CCD mask while leaving
///   all host CPUs open for VIctory's background Rust worker pools.
/// - `Host` (`VICTORY_TITLE_AFFINITY=host` or `0`): passes masks unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AffinityMode {
    Host,
    Soft,
    Mask(usize),
}

fn parse_hex_mask(raw: &str) -> Option<usize> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    usize::from_str_radix(hex, 16).ok().filter(|&m| m != 0)
}

fn parse_affinity_mode(value: Option<&OsStr>, cpus: usize) -> AffinityMode {
    match value.and_then(OsStr::to_str).map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("host") || v == "0" => AffinityMode::Host,
        Some(v)
            if v.eq_ignore_ascii_case("soft")
                || v.eq_ignore_ascii_case("free")
                || v.eq_ignore_ascii_case("unlock")
                || v == "1" =>
        {
            AffinityMode::Soft
        }
        Some(v)
            if v.get(..5)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("mask:")) =>
        {
            parse_hex_mask(&v[5..]).map_or_else(
                || if cpus >= 16 { AffinityMode::Soft } else { AffinityMode::Host },
                AffinityMode::Mask,
            )
        }
        Some(v) if v.starts_with("0x") || v.starts_with("0X") => parse_hex_mask(v).map_or_else(
            || if cpus >= 16 { AffinityMode::Soft } else { AffinityMode::Host },
            AffinityMode::Mask,
        ),
        _ if cpus >= 16 => AffinityMode::Soft,
        _ => AffinityMode::Host,
    }
}

fn affinity_mode() -> AffinityMode {
    static MODE: std::sync::OnceLock<AffinityMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let mode = parse_affinity_mode(std::env::var_os("VICTORY_TITLE_AFFINITY").as_deref(), cpus);
        tracing::info!(
            ?mode,
            cpus,
            "title thread affinity mode (VICTORY_TITLE_AFFINITY=host|soft|mask:<hex>)"
        );
        mode
    })
}

/// Returns the `(index % popcount)`-th set CPU bit position in `mask`.
fn nth_set_bit(mut mask: usize, index: u32) -> Option<u32> {
    let count = mask.count_ones();
    if count == 0 {
        return None;
    }
    let mut target = index % count;
    while mask != 0 {
        let bit = mask.trailing_zeros();
        if target == 0 {
            return Some(bit);
        }
        target -= 1;
        mask &= mask - 1;
    }
    None
}

/// Intersects a guest CCD mask with the process affinity mask, falling back to
/// `process_mask` (or `guest_mask` if `process_mask == 0`) when disjoint.
fn resolve_guest_mask(guest_mask: usize, process_mask: usize) -> usize {
    let allowed = if process_mask != 0 {
        guest_mask & process_mask
    } else {
        guest_mask
    };
    if allowed != 0 {
        allowed
    } else {
        process_mask
    }
}

/// Host CPUs outside the guest CCD mask for VIctory background worker threads.
/// Returns `None` unless `mode` is `AffinityMode::Mask` and at least one host
/// CPU lies outside the guest mask.
fn background_worker_mask(process_mask: usize, mode: AffinityMode) -> Option<usize> {
    let AffinityMode::Mask(guest_mask) = mode else {
        return None;
    };
    let bg = process_mask & !guest_mask;
    (bg != 0).then_some(bg)
}

/// Pins the calling VIctory background worker thread onto host CPUs outside
/// the guest CCD mask when `VICTORY_TITLE_AFFINITY=mask:<hex>` is active, so
/// HLE helper threads (`victory-xma-*`, `victory-gameinput`, `victory-xasync-timer`)
/// do not preempt title threads or pollute L3 cache on the guest CCD.
pub(crate) fn pin_host_worker_off_title_ccd() {
    let mode = affinity_mode();
    let Some(bg_mask) = host::process_affinity_mask()
        .and_then(|proc_mask| background_worker_mask(proc_mask, mode))
    else {
        return;
    };
    let _ = host::set_thread_affinity_mask(host::current_thread(), bg_mask);
}

/// Remaps an explicit ideal processor hint into the guest CCD mask when
/// `VICTORY_TITLE_AFFINITY=mask:<hex>` is active and the requested CPU falls
/// outside it (passing `MAXIMUM_PROCESSORS` queries `>= usize::BITS` unchanged).
fn resolve_ideal_processor(cpu: u32, process_mask: usize, mode: AffinityMode) -> u32 {
    if cpu >= usize::BITS {
        return cpu;
    }
    let AffinityMode::Mask(guest_mask) = mode else {
        return cpu;
    };
    let target = resolve_guest_mask(guest_mask, process_mask);
    if target == 0 || (target & (1usize << cpu)) != 0 {
        return cpu;
    }
    nth_set_bit(target, cpu).unwrap_or(cpu)
}

/// Computes `(effective_mask, optional_ideal_cpu)` for a requested affinity mask.
fn resolve_affinity_mask(
    requested: usize,
    process_mask: usize,
    mode: AffinityMode,
) -> Option<(usize, Option<u32>)> {
    if requested == 0 {
        return None;
    }
    match mode {
        AffinityMode::Host => Some((requested, None)),
        AffinityMode::Soft => {
            let target = if process_mask != 0 {
                process_mask
            } else {
                requested
            };
            let ideal = (requested.count_ones() == 1 && (requested & target) != 0)
                .then(|| requested.trailing_zeros());
            Some((target, ideal))
        }
        AffinityMode::Mask(guest_mask) => {
            let resolved = resolve_guest_mask(guest_mask, process_mask);
            let target = if resolved != 0 { resolved } else { requested };
            let ideal = if requested.count_ones() == 1 {
                let cpu = requested.trailing_zeros();
                if (requested & target) != 0 {
                    Some(cpu)
                } else {
                    nth_set_bit(target, cpu)
                }
            } else {
                None
            };
            Some((target, ideal))
        }
    }
}

/// Logs the first 16 distinct affinity masks the title requests, without
/// contention on repeated calls.
fn note_affinity_mask(requested: usize, target: usize, mode: AffinityMode) {
    static SEEN: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
    for slot in &SEEN {
        let current = slot.load(Ordering::Relaxed);
        if current == requested {
            return;
        }
        if current == 0
            && slot
                .compare_exchange(0, requested, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            tracing::info!(
                requested = format_args!("{requested:#x}"),
                effective = format_args!("{target:#x}"),
                ?mode,
                "title thread affinity"
            );
            return;
        }
    }
}

/// [`AffinityMode`].
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    let mode = affinity_mode();
    let process_mask = if mode != AffinityMode::Host {
        host::process_affinity_mask().unwrap_or(0)
    } else {
        0
    };
    let Some((target, ideal)) = resolve_affinity_mask(mask, process_mask, mode) else {
        host::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    note_affinity_mask(mask, target, mode);
    let prev = host::set_thread_affinity_mask(thread, target);
    if prev != 0
        && let Some(cpu) = ideal
    {
        host::set_thread_ideal_processor(thread, cpu);
    }
    prev
}

/// Win32 `GROUP_AFFINITY` layout (`kernel32!SetThreadGroupAffinity`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

/// [`AffinityMode`] for titles using `SetThreadGroupAffinity` on group 0.
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    if affinity.is_null() {
        return host::set_thread_group_affinity(thread, affinity, previous);
    }
    // SAFETY: checked non-null; caller passes a `GROUP_AFFINITY`.
    let requested = unsafe { *affinity };
    let mode = affinity_mode();
    if mode == AffinityMode::Host || requested.group != 0 || requested.mask == 0 {
        return host::set_thread_group_affinity(thread, affinity, previous);
    }
    let process_mask = host::process_affinity_mask().unwrap_or(0);
    let Some((target, ideal)) = resolve_affinity_mask(requested.mask, process_mask, mode) else {
        host::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    note_affinity_mask(requested.mask, target, mode);
    let effective = GroupAffinity {
        mask: target,
        ..requested
    };
    let ok = host::set_thread_group_affinity(thread, &effective, previous);
    if ok != 0
        && let Some(cpu) = ideal
    {
        host::set_thread_ideal_processor(thread, cpu);
    }
    ok
}

/// [`AffinityMode`] for titles setting ideal processors directly (keeps
/// console core hints inside the guest CCD mask when active).
pub extern "system" fn SetThreadIdealProcessor(thread: *mut c_void, processor: u32) -> u32 {
    let mode = affinity_mode();
    let mapped = if matches!(mode, AffinityMode::Mask(_)) && processor < usize::BITS {
        resolve_ideal_processor(processor, host::process_affinity_mask().unwrap_or(0), mode)
    } else {
        processor
    };
    host::set_thread_ideal_processor(thread, mapped)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "kernel",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-libraryloader-*",
            "api-ms-win-core-processthreads-*",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-debug-*",
            "api-ms-win-core-errorhandling-*",
            "api-ms-win-crt-runtime-*",
        ],
        exports: vec![
            hle_export!(__p___argc),
            hle_export!(__p___argv),
            hle_export!(GetModuleHandleW),
            hle_export!(GetModuleHandleA),
            hle_export!(GetModuleFileNameW),
            hle_export!(GetModuleFileNameA),
            hle_export!(LoadLibraryExA),
            hle_export!(LoadLibraryExW),
            hle_export!(LoadLibraryA),
            hle_export!(LoadLibraryW),
            hle_export!(GetProcAddress),
            hle_export!(FreeLibrary),
            hle_export!(DisableThreadLibraryCalls),
            hle_export!(OutputDebugStringA),
            hle_export!(OutputDebugStringW),
            hle_export!(exit),
            hle_export!(abort),
            hle_export!(terminate),
            hle_export!(_invalid_parameter_noinfo_noreturn),
            hle_export!(TerminateProcess),
            hle_export!(SetUnhandledExceptionFilter),
            hle_export!(SetThreadPriority),
            hle_export!(SetThreadAffinityMask),
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadIdealProcessor),
        ],
    }
}

/// The return addresses above the caller, as `module+rva`, for logs.
#[cfg(feature = "diagnostics")]
pub(crate) fn callers() -> String {
    host::callers()
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;

    use windows_sys::Win32::Foundation::{FreeLibrary, SetLastError};
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{
        DisableThreadLibraryCalls, GetModuleFileNameA, GetModuleFileNameW, GetModuleHandleA,
        GetModuleHandleW, GetProcAddress, LoadLibraryExA, LoadLibraryExW,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
        SetThreadIdealProcessor, TerminateProcess,
    };

    unsafe extern "C" {
        #[link_name = "exit"]
        fn crt_exit(code: i32) -> !;
        #[link_name = "abort"]
        fn crt_abort() -> !;
    }

    // SAFETY (every function): forwarding the title's own arguments to the
    // host API of the same name.

    pub(super) fn get_module_handle_w(name: *const u16) -> *mut c_void {
        // SAFETY: see above.
        unsafe { GetModuleHandleW(name) }
    }

    pub(super) fn get_module_handle_a(name: *const u8) -> *mut c_void {
        // SAFETY: see above.
        unsafe { GetModuleHandleA(name) }
    }

    pub(super) fn get_module_file_name_w(module: *mut c_void, out: *mut u16, size: u32) -> u32 {
        // SAFETY: see above.
        unsafe { GetModuleFileNameW(module, out, size) }
    }

    pub(super) fn get_module_file_name_a(module: *mut c_void, out: *mut u8, size: u32) -> u32 {
        // SAFETY: see above.
        unsafe { GetModuleFileNameA(module, out, size) }
    }

    pub(super) fn set_last_error(code: u32) {
        // SAFETY: see above.
        unsafe { SetLastError(code) }
    }

    pub(super) fn current_thread() -> *mut c_void {
        // SAFETY: returns the pseudo-handle for the calling thread.
        unsafe { GetCurrentThread() }
    }

    pub(super) fn load_library_ex_a(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void {
        // SAFETY: see above.
        unsafe { LoadLibraryExA(name, file, flags) }
    }

    pub(super) fn load_library_ex_w(
        name: *const u16,
        file: *mut c_void,
        flags: u32,
    ) -> *mut c_void {
        // SAFETY: see above.
        unsafe { LoadLibraryExW(name, file, flags) }
    }

    pub(super) fn get_proc_address(module: *mut c_void, name: *const u8) -> *mut c_void {
        // SAFETY: see above.
        unsafe { GetProcAddress(module, name) }.map_or(std::ptr::null_mut(), |f| f as *mut c_void)
    }

    pub(super) fn free_library(module: *mut c_void) -> i32 {
        // SAFETY: see above.
        unsafe { FreeLibrary(module) }
    }

    pub(super) fn disable_thread_library_calls(module: *mut c_void) -> i32 {
        match victory_loader::disable_thread_calls(module as usize) {
            Some(done) => i32::from(done),
            // SAFETY: see above.
            None => unsafe { DisableThreadLibraryCalls(module) },
        }
    }

    pub(super) fn exit(code: i32) -> ! {
        // SAFETY: see above.
        unsafe { crt_exit(code) }
    }

    pub(super) fn abort() -> ! {
        // SAFETY: see above.
        unsafe { crt_abort() }
    }

    pub(super) fn terminate_process(process: *mut c_void, code: u32) -> i32 {
        // SAFETY: see above.
        unsafe { TerminateProcess(process, code) }
    }

    pub(super) fn process_affinity_mask() -> Option<usize> {
        let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
        // SAFETY: plain process query into valid stack pointers.
        let ok = unsafe {
            GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask)
        };
        (ok != 0 && proc_mask != 0).then_some(proc_mask)
    }

    pub(super) fn set_thread_affinity_mask(thread: *mut c_void, mask: usize) -> usize {
        // SAFETY: see above.
        unsafe { SetThreadAffinityMask(thread, mask) }
    }

    pub(super) fn set_thread_ideal_processor(thread: *mut c_void, processor: u32) -> u32 {
        // SAFETY: see above.
        unsafe { SetThreadIdealProcessor(thread, processor) }
    }

    pub(super) fn set_thread_group_affinity(
        thread: *mut c_void,
        affinity: *const super::GroupAffinity,
        previous: *mut super::GroupAffinity,
    ) -> i32 {
        type Fn = extern "system" fn(
            *mut c_void,
            *const super::GroupAffinity,
            *mut super::GroupAffinity,
        ) -> i32;
        static ADDR: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let Some(addr) = *ADDR.get_or_init(|| {
            crate::host::function("kernel32.dll", "SetThreadGroupAffinity")
        }) else {
            return 0;
        };
        // SAFETY: `kernel32!SetThreadGroupAffinity` uses the exact `GROUP_AFFINITY` ABI.
        let f: Fn = unsafe { std::mem::transmute(addr) };
        f(thread, affinity, previous)
    }

    pub(super) fn set_unhandled_exception_filter(filter: extern "system" fn(*const c_void) -> i32) {
        // SAFETY: our filter takes the exception pointers as an opaque pointer.
        unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::SetUnhandledExceptionFilter(
                std::mem::transmute::<
                    extern "system" fn(*const c_void) -> i32,
                    windows_sys::Win32::System::Diagnostics::Debug::LPTOP_LEVEL_EXCEPTION_FILTER,
                >(filter),
            )
        };
    }

    pub(super) fn report_unhandled(info: *const c_void) {
        // SAFETY: the system's exception pointers, passed to the filter.
        unsafe { victory_loader::report_unhandled(info.cast()) };
    }

    pub(super) fn note_title_output(line: &str) {
        victory_loader::note_title_output(line);
    }

    /// Our caller's callers, as `module+rva`.
    pub(super) fn callers() -> String {
        let mut frames = [std::ptr::null_mut(); 12];
        // SAFETY: fills at most `frames.len()` return addresses.
        let n = unsafe {
            RtlCaptureStackBackTrace(
                2,
                frames.len() as u32,
                frames.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        let names: Vec<_> = frames[..usize::from(n)]
            .iter()
            .map(|&f| victory_loader::locate(f as usize))
            .collect();
        names.join(" < ")
    }
}

#[cfg(not(windows))]
mod host {
    use std::ffi::c_void;

    pub(super) fn get_module_handle_w(_: *const u16) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn get_module_handle_a(_: *const u8) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn load_library_ex_a(_: *const u8, _: *mut c_void, _: u32) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn get_module_file_name_w(_: *mut c_void, _: *mut u16, _: u32) -> u32 {
        0
    }

    pub(super) fn get_module_file_name_a(_: *mut c_void, _: *mut u8, _: u32) -> u32 {
        0
    }

    pub(super) fn set_last_error(_: u32) {}

    pub(super) fn current_thread() -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn load_library_ex_w(_: *const u16, _: *mut c_void, _: u32) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn get_proc_address(_: *mut c_void, _: *const u8) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn free_library(_: *mut c_void) -> i32 {
        0
    }

    pub(super) fn disable_thread_library_calls(_: *mut c_void) -> i32 {
        0
    }

    pub(super) fn exit(code: i32) -> ! {
        std::process::exit(code)
    }

    pub(super) fn abort() -> ! {
        std::process::abort()
    }

    pub(super) fn terminate_process(_: *mut c_void, code: u32) -> i32 {
        std::process::exit(code as i32)
    }

    pub(super) fn process_affinity_mask() -> Option<usize> {
        None
    }

    pub(super) fn set_thread_affinity_mask(_: *mut c_void, mask: usize) -> usize {
        mask
    }

    pub(super) fn set_thread_ideal_processor(_: *mut c_void, processor: u32) -> u32 {
        processor
    }

    pub(super) fn set_thread_group_affinity(
        _: *mut c_void,
        affinity: *const super::GroupAffinity,
        previous: *mut super::GroupAffinity,
    ) -> i32 {
        if affinity.is_null() {
            return 0;
        }
        if !previous.is_null() {
            // SAFETY: non-null caller buffer; echo requested affinity on non-Windows.
            unsafe { previous.write(*affinity) };
        }
        1
    }

    pub(super) fn set_unhandled_exception_filter(_: extern "system" fn(*const c_void) -> i32) {}

    pub(super) fn report_unhandled(_: *const c_void) {}

    pub(super) fn note_title_output(_: &str) {}

    pub(super) fn callers() -> String {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's idle and lowest threads run below normal; the others as
    /// it sets them.
    #[test]
    fn no_title_thread_waits_for_idle_processors() {
        let given: Vec<i32> = [-15, -2, -1, 0, 1, 2, 15].into_iter().map(title_priority).collect();
        assert_eq!(given, [-1, -1, -1, 0, 1, 2, 15]);
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
            std::thread::spawn(|| {
                // SAFETY: plain calls on this thread.
                let thread = unsafe { GetCurrentThread() };
                assert_eq!(SetThreadPriority(thread, -15), 1);
                // SAFETY: as above.
                assert_eq!(unsafe { GetThreadPriority(thread) }, -1);
            })
            .join()
            .unwrap();
        }
    }

    #[test]
    fn title_images_report_their_original_path() {
        let base = 0x7000_0000_0000;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\game.exe"));
        let module = base as *mut c_void;
        let mut buf = [0xFFFFu16; 32];
        let n = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32);
        assert_eq!(
            String::from_utf16_lossy(&buf[..n as usize]),
            r"C:\title\game.exe"
        );
        assert_eq!(buf[n as usize], 0);

        // Too small: truncated, NUL-terminated, the buffer size returned.
        let mut small = [0u8; 4];
        assert_eq!(GetModuleFileNameA(module, small.as_mut_ptr(), 4), 4);
        assert_eq!(&small, &[b'C', b':', b'\\', 0]);
    }

    /// The title's arguments come right after the program, and the list ends
    /// in a null pointer; without any there is only the program.
    #[test]
    fn the_title_gets_its_own_arguments() {
        let read = |made: &TitleArgv| {
            // SAFETY: made above, kept for the whole run.
            unsafe {
                let (count, list) = (*made.count.get() as usize, *made.list.get());
                assert!((*list.add(count)).is_null());
                (0..count)
                    .map(|i| CStr::from_ptr(*list.add(i)).to_str().unwrap().to_owned())
                    .collect::<Vec<_>>()
            }
        };
        let some = title_argv("victory.exe", &["-skipToIIS".into(), "-x=1".into()]);
        assert_eq!(read(&some), ["victory.exe", "-skipToIIS", "-x=1"]);
        assert_eq!(read(&title_argv("victory.exe", &[])), ["victory.exe"]);
        // What the title is given: the same list every time.
        assert_eq!(__p___argc(), __p___argc());
        // SAFETY: as above.
        unsafe { assert_eq!((*__p___argc(), (**__p___argv()).is_null()), (1, false)) };
    }

    fn w(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    #[cfg(windows)]
    #[test]
    fn host_lookups_by_name_get_our_overrides() {
        let kernel32 = GetModuleHandleW(w("kernel32.dll").as_ptr());
        assert!(!kernel32.is_null());
        let ours = crate::registry::lookup("kernel32.dll", "CreateFileW").unwrap();
        assert_eq!(
            GetProcAddress(kernel32, c"CreateFileW".as_ptr().cast()) as usize,
            ours
        );
        // A plain name stays the host's.
        let host = host::get_proc_address(kernel32, c"GetTickCount".as_ptr().cast());
        assert!(!host.is_null());
        assert_eq!(
            GetProcAddress(kernel32, c"GetTickCount".as_ptr().cast()),
            host
        );
        // Host DLLs outside the host policy do not exist for the title.
        assert!(LoadLibraryW(w("wininet.dll").as_ptr()).is_null());
        assert!(LoadLibraryA(c"C:\\Windows\\System32\\urlmon".as_ptr().cast()).is_null());
        assert!(GetModuleHandleW(w("WININET.DLL").as_ptr()).is_null());
        assert_eq!(
            // SAFETY: reads this thread's last error.
            unsafe { windows_sys::Win32::Foundation::GetLastError() },
            ERROR_MOD_NOT_FOUND
        );
        assert!(!LoadLibraryW(w("kernel32").as_ptr()).is_null());
        // By ordinal too (ws2_32 #4 is `connect`).
        let ws2 = LoadLibraryW(w("ws2_32.dll").as_ptr());
        assert_eq!(
            GetProcAddress(ws2, 4 as *const u8) as usize,
            crate::registry::lookup("ws2_32.dll", "connect").unwrap()
        );
    }

    #[test]
    fn title_dlls_and_pseudo_modules_are_found_by_name() {
        let base = 0x7100_0000_0000usize;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\Mapped.dll"));
        runtime::set_title_dll_loader(Box::new(|file| match file {
            "late.dll" => Ok(Some(0x7200_0000_0000)),
            "broken.dll" => Err("bad image".into()),
            _ => Ok(None),
        }));
        let mapped = base as *mut c_void;
        assert_eq!(GetModuleHandleW(w("MAPPED").as_ptr()), mapped);
        assert_eq!(GetModuleHandleA(c"sub\\mapped.dll".as_ptr().cast()), mapped);
        assert_eq!(LoadLibraryW(w("mapped.dll").as_ptr()), mapped);
        assert_eq!(FreeLibrary(mapped), 1, "title images stay loaded");

        // Not mapped yet: `LoadLibrary` maps it, `GetModuleHandle` does not.
        assert!(GetModuleHandleW(w("late.dll").as_ptr()).is_null());
        assert_eq!(
            LoadLibraryA(c"late".as_ptr().cast()) as usize,
            0x7200_0000_0000
        );
        assert!(LoadLibraryA(c"broken.dll".as_ptr().cast()).is_null());
        // As data it runs no code, so the host loads it (and finds nothing).
        let data = LoadLibraryExW(w("late.dll").as_ptr(), std::ptr::null_mut(), 0x2);
        assert_ne!(data as usize, 0x7200_0000_0000);

        let runtime = LoadLibraryA(c"xgameruntime.dll".as_ptr().cast());
        assert!(!runtime.is_null());
        assert_eq!(GetModuleHandleW(w("XGameRuntime.dll").as_ptr()), runtime);
    }

    /// No buffer: nothing written, the error says it was too small.
    #[test]
    fn a_title_image_name_into_no_buffer() {
        let base = 0x7300_0000_0000;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\game.exe"));
        let module = base as *mut c_void;
        assert_eq!(GetModuleFileNameW(module, std::ptr::null_mut(), 0), 0);
        assert_eq!(GetModuleFileNameA(module, std::ptr::null_mut(), 0), 0);
        #[cfg(windows)]
        {
            // SAFETY: reads this thread's last error.
            let last = unsafe { windows_sys::Win32::Foundation::GetLastError() };
            assert_eq!(last, ERROR_INSUFFICIENT_BUFFER);
        }
    }

    #[test]
    fn affinity_mode_and_mask_resolution_handle_high_core_hosts() {
        assert_eq!(parse_affinity_mode(None, 48), AffinityMode::Soft);
        assert_eq!(parse_affinity_mode(None, 16), AffinityMode::Soft);
        assert_eq!(parse_affinity_mode(None, 8), AffinityMode::Host);
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("host")), 48),
            AffinityMode::Host
        );
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("0")), 48),
            AffinityMode::Host
        );
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("soft")), 8),
            AffinityMode::Soft
        );
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("free")), 8),
            AffinityMode::Soft
        );

        let all48 = (1usize << 48) - 1;
        assert_eq!(resolve_affinity_mask(0, all48, AffinityMode::Soft), None);
        assert_eq!(resolve_affinity_mask(0, all48, AffinityMode::Host), None);
        assert_eq!(
            resolve_affinity_mask(1 << 3, all48, AffinityMode::Host),
            Some((1 << 3, None))
        );
        assert_eq!(
            resolve_affinity_mask(1 << 3, all48, AffinityMode::Soft),
            Some((all48, Some(3)))
        );
        assert_eq!(
            resolve_affinity_mask(0x7f, all48, AffinityMode::Soft),
            Some((all48, None))
        );
        // Restricted process mask (e.g. taskset / CCD pin): stays within proc_mask
        // and omits out-of-range ideal processor hints.
        assert_eq!(
            resolve_affinity_mask(1 << 0, 0x0fc0, AffinityMode::Soft),
            Some((0x0fc0, None))
        );
        // Guest-CCD mask mode (`VICTORY_TITLE_AFFINITY=mask:<hex>`): constrains
        // title threads onto L3-local CCD bits while leaving host pools free.
        let ccd0 = 0x0000_3f00_003f_usize; // CPUs 0..5, 24..29
        let ccd1 = 0x0000_0fc0_usize; // CPUs 6..11
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("mask:0x3f00003f")), 48),
            AffinityMode::Mask(ccd0)
        );
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("0x0fc0")), 48),
            AffinityMode::Mask(ccd1)
        );
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("mask:0")), 48),
            AffinityMode::Soft
        );
        // Non-ASCII multi-byte UTF-8 straddling byte index 5 must never panic.
        assert_eq!(
            parse_affinity_mode(Some(OsStr::new("éééé")), 48),
            AffinityMode::Soft
        );
        assert_eq!(
            crate::registry::lookup(
                "api-ms-win-core-processtopology-l1-1-0.dll",
                "SetThreadGroupAffinity"
            ),
            Some(SetThreadGroupAffinity as *const () as usize)
        );
        assert_eq!(
            resolve_affinity_mask(1 << 2, all48, AffinityMode::Mask(ccd0)),
            Some((ccd0, Some(2)))
        );
        // Single-bit pins outside `ccd1` remap onto distinct set bits of `ccd1`.
        assert_eq!(
            resolve_affinity_mask(1 << 0, all48, AffinityMode::Mask(ccd1)),
            Some((ccd1, Some(6)))
        );
        assert_eq!(
            resolve_affinity_mask(1 << 1, all48, AffinityMode::Mask(ccd1)),
            Some((ccd1, Some(7)))
        );
        // Intersection with restricted `process_mask` falls back cleanly if disjoint.
        assert_eq!(
            resolve_affinity_mask(0x7f, 0x003f, AffinityMode::Mask(ccd0)),
            Some((0x003f, None))
        );
        assert_eq!(
            resolve_affinity_mask(0x7f, 0x003f, AffinityMode::Mask(ccd1)),
            Some((0x003f, None))
        );
        assert_eq!(SetThreadAffinityMask(std::ptr::null_mut(), 0), 0);

        // `SetThreadGroupAffinity` handles null and group 0 cleanly.
        assert_eq!(
            SetThreadGroupAffinity(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            0
        );
        #[cfg(windows)]
        // SAFETY: returns the pseudo-handle for the current thread.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThread() };
        #[cfg(not(windows))]
        let thread = std::ptr::null_mut();
        let single_bit = host::process_affinity_mask()
            .filter(|&m| m != 0)
            .map_or(1usize, |m| 1usize << m.trailing_zeros());
        let req = GroupAffinity {
            mask: single_bit,
            group: 0,
            reserved: [0; 3],
        };
        let mut prev = GroupAffinity {
            mask: 0,
            group: 0,
            reserved: [0; 3],
        };
        let ok = SetThreadGroupAffinity(thread, &req, &mut prev);
        assert_ne!(ok, 0);
        if prev.mask != 0 {
            let _ = host::set_thread_group_affinity(thread, &prev, std::ptr::null_mut());
        }

        // Background worker mask pins host helpers off the guest CCD when
        // `AffinityMode::Mask` is active and leaves them alone otherwise.
        assert_eq!(background_worker_mask(all48, AffinityMode::Soft), None);
        assert_eq!(background_worker_mask(all48, AffinityMode::Host), None);
        assert_eq!(
            background_worker_mask(all48, AffinityMode::Mask(ccd0)),
            Some(all48 & !ccd0)
        );
        assert_eq!(background_worker_mask(ccd0, AffinityMode::Mask(ccd0)), None);

        // Ideal processor hints outside the guest CCD remap cleanly onto CCD bits;
        // `MAXIMUM_PROCESSORS` (64) query passes through unchanged.
        assert_eq!(resolve_ideal_processor(2, all48, AffinityMode::Mask(ccd0)), 2);
        assert_eq!(resolve_ideal_processor(6, all48, AffinityMode::Mask(ccd0)), 24);
        assert_eq!(resolve_ideal_processor(7, all48, AffinityMode::Mask(ccd0)), 25);
        assert_eq!(resolve_ideal_processor(64, all48, AffinityMode::Mask(ccd0)), 64);
        assert_eq!(resolve_ideal_processor(6, all48, AffinityMode::Soft), 6);
        assert_eq!(
            crate::registry::lookup("kernel32.dll", "SetThreadIdealProcessor"),
            Some(SetThreadIdealProcessor as *const () as usize)
        );
        assert!(crate::registry::has_export("SetThreadIdealProcessor"));
        assert!(!crate::registry::has_export("NonExistentWin32Export"));
        // Querying the current ideal processor (`MAXIMUM_PROCESSORS = 64`) works.
        assert_ne!(SetThreadIdealProcessor(thread, 64), u32::MAX);

        // Zero-alloc `with_wide` handles ASCII stack path and non-ASCII fallback.
        let ascii = w("kernel32.dll");
        assert_eq!(with_wide(ascii.as_ptr(), str::to_owned), "kernel32.dll");
        let unicode = w("café.dll");
        assert_eq!(with_wide(unicode.as_ptr(), str::to_owned), "café.dll");

        // Zero-alloc default host allowlist matches `HostPolicy::default()`.
        let policy = HostPolicy::default();
        for dll in [
            "KERNEL32.DLL",
            "api-ms-win-core-processthreads-l1-1-0.dll",
            "vcruntime140_1.dll",
            "wininet.dll",
            "xgameruntime.dll",
        ] {
            assert_eq!(HostPolicy::default_allows(dll), policy.allows(dll), "{dll}");
        }
    }
}
