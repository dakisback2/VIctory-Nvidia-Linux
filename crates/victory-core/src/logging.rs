//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.
//!
//! By default, non-error log events are written off-thread through a bounded
//! channel and a 64 KiB buffered `stderr` writer so high-frequency bursts across
//! parallel GPU/HLE threads never stall real-time workers on Wine `WriteFile`
//! syscalls or pipe backpressure. `ERROR` events bypass the queue and write
//! directly to `stderr` so crash diagnostics are never lost.
//!
//! Environment overrides:
//! - `VICTORY_LOG_SYNC=1`: write all levels synchronously to `stderr`.
//! - `VICTORY_LOG_ANSI=0|1`: force ANSI color off or on (default: on only when
//!   `stderr` is a terminal and `NO_COLOR` is unset).

use std::ffi::OsStr;
use std::io::{self, BufWriter, IsTerminal, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::writer::{MakeWriter, MakeWriterExt};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// Maximum queued log events before non-critical (`INFO`/`DEBUG`/`TRACE`)
/// messages are dropped and counted rather than stalling the calling thread.
const CHANNEL_CAPACITY: usize = 4096;

/// Maximum events coalesced into a single `BufWriter::flush` call.
const MAX_BATCH_EVENTS: usize = 256;

/// Size of the background `stderr` `BufWriter`.
const STDERR_BUF_BYTES: usize = 64 * 1024;

/// Recycled scratch buffers kept in the pool to avoid per-event heap traffic.
const MAX_POOLED_BUFFERS: usize = 64;

/// Buffers larger than this are released back to the allocator rather than kept
/// in the pool indefinitely.
const MAX_POOLED_BUF_CAP: usize = 4096;

/// Default initial capacity for newly allocated event buffers.
const DEFAULT_BUF_CAP: usize = 256;

/// Upper bound on how long [`flush`] waits for the background writer thread.
const FLUSH_TIMEOUT: Duration = Duration::from_millis(250);

static GLOBAL_ASYNC: OnceLock<Arc<AsyncCore>> = OnceLock::new();

pub fn init(default_level: &str) {
    let filter = build_filter(default_level, |k| std::env::var_os(k));
    let ansi = resolve_ansi(std::io::stderr().is_terminal(), |k| std::env::var_os(k));
    let sync_mode = resolve_sync(|k| std::env::var_os(k));

    if sync_mode {
        let _ = tracing_subscriber::registry()
            .with(CAP)
            .with(filter)
            .with(
                tracing_subscriber::fmt::layer()
                    .with_target(true)
                    .with_ansi(ansi)
                    .with_writer(std::io::stderr),
            )
            .try_init();
        return;
    }

    if GLOBAL_ASYNC.get().is_some() {
        return;
    }

    let core = AsyncCore::spawn(
        CHANNEL_CAPACITY,
        || BufWriter::with_capacity(STDERR_BUF_BYTES, io::stderr()),
        write_stderr_fallback,
    );

    let error_level = LevelFilter::ERROR
        .into_level()
        .expect("LevelFilter::ERROR maps to Level::ERROR");
    let warn_level = LevelFilter::WARN
        .into_level()
        .expect("LevelFilter::WARN maps to Level::WARN");

    let warn_writer = AsyncMakeWriter {
        core: Arc::clone(&core),
        drop_on_full: false,
    };
    let info_writer = AsyncMakeWriter {
        core: Arc::clone(&core),
        drop_on_full: true,
    };

    // ERROR writes directly to stderr synchronously so fatal diagnostics are
    // never lost if the process aborts immediately; WARN queues off-thread and
    // falls back to stderr if full; INFO/DEBUG/TRACE never stall hot threads.
    let writer = io::stderr
        .with_max_level(error_level)
        .or_else(warn_writer.with_max_level(warn_level).or_else(info_writer));

    if tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_ansi(ansi)
                .with_writer(writer),
        )
        .try_init()
        .is_ok()
    {
        let _ = GLOBAL_ASYNC.set(core);
    }
    // If `try_init` failed (a subscriber was already installed), `core` and
    // both `AsyncMakeWriter`s drop here, closing `tx` and shutting down the
    // background thread cleanly without leaking.
}

/// Drains queued asynchronous log lines to `stderr` (up to a short timeout so
/// a wedged pipe can never hang process teardown).
pub fn flush() {
    if let Some(core) = GLOBAL_ASYNC.get() {
        core.flush(FLUSH_TIMEOUT);
    }
    let _ = io::stderr().flush();
}

fn write_stderr_fallback(bytes: &[u8]) {
    let mut err = io::stderr().lock();
    let _ = err.write_all(bytes);
}

fn build_filter(
    default_level: &str,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> EnvFilter {
    let nonempty = |k: &str| {
        env(k)
            .and_then(|v| v.into_string().ok())
            .filter(|v| !v.is_empty())
    };
    nonempty("VICTORY_LOG")
        .or_else(|| nonempty("RUST_LOG"))
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level))
}

fn parse_bool_flag(v: &OsStr) -> Option<bool> {
    let s = v.to_str()?.trim();
    if s.eq_ignore_ascii_case("1")
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("yes")
        || s.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("no")
        || s.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

fn resolve_ansi(is_tty: bool, env: impl Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    if let Some(flag) = env("VICTORY_LOG_ANSI").as_deref().and_then(parse_bool_flag) {
        return flag;
    }
    if env("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return false;
    }
    is_tty
}

fn resolve_sync(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    env("VICTORY_LOG_SYNC")
        .as_deref()
        .and_then(parse_bool_flag)
        .unwrap_or(false)
}

enum Msg {
    Line(Vec<u8>),
    Flush(Arc<(Mutex<bool>, Condvar)>),
}

/// State shared between producers and the background worker without holding
/// `SyncSender`, so dropping all `AsyncCore` handles closes the channel and
/// terminates the worker thread cleanly.
struct AsyncShared {
    pool: Mutex<Vec<Vec<u8>>>,
    dropped: AtomicU64,
}

impl AsyncShared {
    fn recycle_batch(&self, batch: &mut Vec<Vec<u8>>) {
        if batch.is_empty() {
            return;
        }
        if let Ok(mut pool) = self.pool.lock() {
            for mut buf in batch.drain(..) {
                if pool.len() >= MAX_POOLED_BUFFERS {
                    break;
                }
                if buf.capacity() <= MAX_POOLED_BUF_CAP {
                    buf.clear();
                    pool.push(buf);
                }
            }
        }
        batch.clear();
    }
}

struct AsyncCore {
    tx: SyncSender<Msg>,
    shared: Arc<AsyncShared>,
    fallback: fn(&[u8]),
}

impl AsyncCore {
    fn spawn<W, F>(capacity: usize, make_sink: F, fallback: fn(&[u8])) -> Arc<Self>
    where
        W: Write + Send + 'static,
        F: FnOnce() -> W + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel::<Msg>(capacity.max(1));
        let shared = Arc::new(AsyncShared {
            pool: Mutex::new(Vec::with_capacity(MAX_POOLED_BUFFERS)),
            dropped: AtomicU64::new(0),
        });
        let worker_shared = Arc::clone(&shared);
        let _ = std::thread::Builder::new()
            .name("victory-log".to_owned())
            .spawn(move || {
                let mut out = make_sink();
                let mut recycled = Vec::with_capacity(MAX_POOLED_BUFFERS);
                let mut waiters = Vec::new();
                while let Ok(first) = rx.recv() {
                    handle_msg(first, &mut out, &mut recycled, &mut waiters);
                    for _ in 1..MAX_BATCH_EVENTS {
                        match rx.try_recv() {
                            Ok(msg) => handle_msg(msg, &mut out, &mut recycled, &mut waiters),
                            Err(_) => break,
                        }
                    }
                    let dropped = worker_shared.dropped.swap(0, Ordering::Relaxed);
                    if dropped > 0 {
                        let _ = writeln!(
                            out,
                            "[victory-log] dropped {dropped} log lines due to stderr backpressure"
                        );
                    }
                    let _ = out.flush();
                    worker_shared.recycle_batch(&mut recycled);
                    for waiter in waiters.drain(..) {
                        let (lock, cv) = &*waiter;
                        if let Ok(mut done) = lock.lock() {
                            *done = true;
                            cv.notify_all();
                        }
                    }
                }
            });
        Arc::new(Self {
            tx,
            shared,
            fallback,
        })
    }

    fn take_buf(&self, min_cap: usize) -> Vec<u8> {
        if let Ok(mut pool) = self.shared.pool.try_lock()
            && let Some(mut buf) = pool.pop()
        {
            buf.clear();
            buf.reserve(min_cap);
            return buf;
        }
        Vec::with_capacity(min_cap.max(DEFAULT_BUF_CAP))
    }

    fn recycle_one(&self, mut buf: Vec<u8>) {
        if buf.capacity() > MAX_POOLED_BUF_CAP {
            return;
        }
        buf.clear();
        if let Ok(mut pool) = self.shared.pool.try_lock()
            && pool.len() < MAX_POOLED_BUFFERS
        {
            pool.push(buf);
        }
    }

    fn submit(&self, buf: Vec<u8>, drop_on_full: bool) {
        if buf.is_empty() {
            self.recycle_one(buf);
            return;
        }
        match self.tx.try_send(Msg::Line(buf)) {
            Ok(()) => {}
            Err(TrySendError::Full(Msg::Line(buf))) => {
                if drop_on_full {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                } else {
                    (self.fallback)(&buf);
                }
                self.recycle_one(buf);
            }
            Err(TrySendError::Disconnected(Msg::Line(buf))) => {
                (self.fallback)(&buf);
                self.recycle_one(buf);
            }
            Err(TrySendError::Full(Msg::Flush(_)) | TrySendError::Disconnected(Msg::Flush(_))) => {}
        }
    }

    fn flush(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let signal = Arc::new((Mutex::new(false), Condvar::new()));
        let mut msg = Msg::Flush(Arc::clone(&signal));
        loop {
            match self.tx.try_send(msg) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return,
                Err(TrySendError::Full(returned)) => {
                    if Instant::now() >= deadline {
                        return;
                    }
                    msg = returned;
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return;
        }
        let (lock, cv) = &*signal;
        if let Ok(guard) = lock.lock() {
            let _ = cv.wait_timeout_while(guard, remaining, |done| !*done);
        }
    }
}

fn handle_msg<W: Write>(
    msg: Msg,
    out: &mut W,
    recycled: &mut Vec<Vec<u8>>,
    waiters: &mut Vec<Arc<(Mutex<bool>, Condvar)>>,
) {
    match msg {
        Msg::Line(buf) => {
            let _ = out.write_all(&buf);
            if recycled.len() < MAX_POOLED_BUFFERS && buf.capacity() <= MAX_POOLED_BUF_CAP {
                recycled.push(buf);
            }
        }
        Msg::Flush(waiter) => waiters.push(waiter),
    }
}

#[derive(Clone)]
struct AsyncMakeWriter {
    core: Arc<AsyncCore>,
    drop_on_full: bool,
}

impl<'a> MakeWriter<'a> for AsyncMakeWriter {
    type Writer = AsyncEventWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        AsyncEventWriter {
            core: &self.core,
            drop_on_full: self.drop_on_full,
            buf: None,
        }
    }
}

struct AsyncEventWriter<'a> {
    core: &'a AsyncCore,
    drop_on_full: bool,
    buf: Option<Vec<u8>>,
}

impl Write for AsyncEventWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let buf = self
            .buf
            .get_or_insert_with(|| self.core.take_buf(data.len()));
        buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for AsyncEventWriter<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.core.submit(buf, self.drop_on_full);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::Barrier;

    #[derive(Clone, Default)]
    struct SharedSink {
        bytes: Arc<Mutex<Vec<u8>>>,
        flushes: Arc<AtomicU64>,
    }

    struct SinkWriter(SharedSink);

    impl Write for SinkWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.bytes.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.0.flushes.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    static FALLBACK_HITS: AtomicU64 = AtomicU64::new(0);
    fn count_fallback(_bytes: &[u8]) {
        FALLBACK_HITS.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn ansi_defaults_to_tty_and_honors_overrides() {
        let none = |_: &str| None;
        assert!(resolve_ansi(true, none));
        assert!(!resolve_ansi(false, none));

        let no_color = |k: &str| (k == "NO_COLOR").then(|| OsString::from("1"));
        assert!(!resolve_ansi(true, no_color));

        let force_on = |k: &str| match k {
            "VICTORY_LOG_ANSI" => Some(OsString::from("1")),
            "NO_COLOR" => Some(OsString::from("1")),
            _ => None,
        };
        assert!(resolve_ansi(false, force_on));

        let force_off = |k: &str| (k == "VICTORY_LOG_ANSI").then(|| OsString::from("0"));
        assert!(!resolve_ansi(true, force_off));
    }

    #[test]
    fn sync_override_parses_boolean_values() {
        assert!(!resolve_sync(|_| None));
        assert!(resolve_sync(|k| {
            (k == "VICTORY_LOG_SYNC").then(|| OsString::from("1"))
        }));
        assert!(resolve_sync(|k| {
            (k == "VICTORY_LOG_SYNC").then(|| OsString::from("true"))
        }));
        assert!(!resolve_sync(|k| {
            (k == "VICTORY_LOG_SYNC").then(|| OsString::from("0"))
        }));
    }

    #[test]
    fn filter_prefers_victory_log_over_rust_log_and_falls_back_on_invalid() {
        let both = |k: &str| match k {
            "VICTORY_LOG" => Some(OsString::from("warn,victory_gpu=info")),
            "RUST_LOG" => Some(OsString::from("error")),
            _ => None,
        };
        let f = build_filter("info", both);
        let rendered = f.to_string();
        assert!(rendered.contains("victory_gpu=info"), "got {rendered}");
        assert!(rendered.contains("warn"), "got {rendered}");
        assert!(!rendered.contains("error"), "got {rendered}");

        let only_rust = |k: &str| (k == "RUST_LOG").then(|| OsString::from("warn"));
        assert_eq!(build_filter("info", only_rust).to_string(), "warn");

        let empty_victory_falls_back_to_rust = |k: &str| match k {
            "VICTORY_LOG" => Some(OsString::new()),
            "RUST_LOG" => Some(OsString::from("warn")),
            _ => None,
        };
        assert_eq!(
            build_filter("info", empty_victory_falls_back_to_rust).to_string(),
            "warn"
        );

        let empty = |k: &str| (k == "VICTORY_LOG").then(OsString::new);
        assert_eq!(build_filter("info", empty).to_string(), "info");

        let invalid = |k: &str| (k == "VICTORY_LOG").then(|| OsString::from("[invalid"));
        assert_eq!(build_filter("warn", invalid).to_string(), "warn");
    }

    #[test]
    fn async_writer_delivers_multithreaded_burst_and_recycles_buffers() {
        let sink = SharedSink::default();
        let sink_clone = sink.clone();
        let core = AsyncCore::spawn(
            512,
            move || BufWriter::with_capacity(16 * 1024, SinkWriter(sink_clone)),
            count_fallback,
        );
        let mk = AsyncMakeWriter {
            core: Arc::clone(&core),
            drop_on_full: true,
        };

        let threads = 4;
        let per_thread = 50;
        let start = Arc::new(Barrier::new(threads));
        let mut handles = Vec::new();
        for t in 0..threads {
            let mk = mk.clone();
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                for i in 0..per_thread {
                    let mut w = mk.make_writer();
                    writeln!(w, "t{t}-line-{i}").unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        core.flush(Duration::from_secs(2));

        let output = String::from_utf8(sink.bytes.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines.len(), threads * per_thread);
        assert!(sink.flushes.load(Ordering::Relaxed) >= 1);
        assert!(!core.shared.pool.lock().unwrap().is_empty());

        // Recycled buffer must reserve full requested min_cap when reused.
        let grown = core.take_buf(512);
        assert!(grown.capacity() >= 512);
    }

    #[test]
    fn dropping_async_core_shuts_down_worker_cleanly() {
        let exited = Arc::new((Mutex::new(false), Condvar::new()));
        let exited_worker = Arc::clone(&exited);

        struct DropNotifySink(Arc<(Mutex<bool>, Condvar)>);
        impl Write for DropNotifySink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Drop for DropNotifySink {
            fn drop(&mut self) {
                let (lock, cv) = &*self.0;
                if let Ok(mut done) = lock.lock() {
                    *done = true;
                    cv.notify_all();
                }
            }
        }

        let core = AsyncCore::spawn(8, move || DropNotifySink(exited_worker), count_fallback);
        core.submit(b"hello\n".to_vec(), true);
        drop(core);

        let (lock, cv) = &*exited;
        let guard = lock.lock().unwrap();
        let (done, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |done| !*done)
            .unwrap();
        assert!(
            *done,
            "victory-log worker thread must exit when all AsyncCore handles drop"
        );
    }

    #[test]
    fn full_queue_drops_noncritical_and_falls_back_for_critical() {
        let gate = Arc::new(Barrier::new(2));
        let gate_worker = Arc::clone(&gate);
        let sink = SharedSink::default();
        let sink_clone = sink.clone();

        struct BlockingSink {
            gate: Option<Arc<Barrier>>,
            inner: SinkWriter,
        }
        impl Write for BlockingSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if let Some(g) = self.gate.take() {
                    g.wait();
                }
                self.inner.write(buf)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.inner.flush()
            }
        }

        let core = AsyncCore::spawn(
            1,
            move || BlockingSink {
                gate: Some(gate_worker),
                inner: SinkWriter(sink_clone),
            },
            count_fallback,
        );
        let info_mk = AsyncMakeWriter {
            core: Arc::clone(&core),
            drop_on_full: true,
        };
        let warn_mk = AsyncMakeWriter {
            core: Arc::clone(&core),
            drop_on_full: false,
        };

        // First line blocks the worker on the barrier; second fills the 1-slot
        // channel; subsequent info lines must drop without blocking while warn
        // lines invoke the fallback writer.
        let before = FALLBACK_HITS.load(Ordering::Relaxed);
        for i in 0..16 {
            let mut w = info_mk.make_writer();
            writeln!(w, "info-{i}").unwrap();
        }
        for i in 0..4 {
            let mut w = warn_mk.make_writer();
            writeln!(w, "warn-{i}").unwrap();
        }
        let after = FALLBACK_HITS.load(Ordering::Relaxed);
        assert!(after > before, "warn lines must fall back when queue is full");
        assert!(
            core.shared.dropped.load(Ordering::Relaxed) > 0,
            "excess info lines must be counted as dropped rather than blocking"
        );

        gate.wait();
        core.flush(Duration::from_secs(2));
        let output = String::from_utf8(sink.bytes.lock().unwrap().clone()).unwrap();
        assert!(
            output.contains("dropped ") && output.contains("stderr backpressure"),
            "expected drop summary in output, got: {output}"
        );
    }
}
