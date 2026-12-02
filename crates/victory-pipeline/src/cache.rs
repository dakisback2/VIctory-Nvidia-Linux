use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        Self::new_with_salt(converter, &[], input)
    }

    /// Computes the identical key as [`CacheKey::new`] over `[salt, input].concat()`
    /// without allocating a combined buffer.
    pub fn new_with_salt(converter: &dyn Converter, salt: &[u8], input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        let id = converter.id().as_bytes();
        let ver = converter.version().to_le_bytes();
        if id.len() <= 59 {
            let mut hdr = [0u8; 64];
            hdr[..id.len()].copy_from_slice(id);
            hdr[id.len()] = 0;
            hdr[id.len() + 1..id.len() + 5].copy_from_slice(&ver);
            h.update(&hdr[..id.len() + 5]);
        } else {
            h.update(id);
            h.update(&[0]);
            h.update(&ver);
        }
        if !salt.is_empty() {
            h.update(salt);
        }
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

#[derive(Debug)]
struct Inflight {
    done: Mutex<bool>,
    ready: Condvar,
}

/// 64 shards eliminate lock contention across 48-thread prebuilds and
/// concurrent pipeline compilation.
const SHARDS: usize = 64;

/// Default in-memory byte cache budget (512 MiB) for `get_or_convert_bytes`,
/// keeping the entire hot shader working set in RAM on high-memory hosts.
pub const DEFAULT_MEMORY_BUDGET: usize = 512 << 20;

#[derive(Debug)]
struct Shard {
    /// Single-flight deduplication so concurrent workers missing on the same
    /// key convert it once while distinct keys run in parallel.
    inflight: Mutex<HashMap<CacheKey, Arc<Inflight>>>,
    /// Monotonic counter incremented when a leader publishes into this shard,
    /// letting uncontended leaders skip a redundant second `is_file` stat.
    published: AtomicU64,
    /// Sharded in-memory byte cache populated by [`Cache::get_or_convert_bytes`].
    mem: RwLock<HashMap<CacheKey, Arc<[u8]>>>,
}

impl Shard {
    fn new() -> Self {
        Shard {
            inflight: Mutex::new(HashMap::new()),
            published: AtomicU64::new(0),
            mem: RwLock::new(HashMap::new()),
        }
    }
}

#[derive(Debug)]
struct CacheInner {
    root: PathBuf,
    pid: u32,
    /// 256-bit set of `00..ff` hex shard directories already confirmed created.
    created_dirs: [AtomicU64; 4],
    shards: [Shard; SHARDS],
    mem_bytes: AtomicUsize,
    max_mem_bytes: usize,
}

impl CacheInner {
    fn shard(&self, key: &CacheKey) -> &Shard {
        &self.shards[usize::from(key.0.as_bytes()[0]) & (SHARDS - 1)]
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    inner: Arc<CacheInner>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        Self::open_with_memory_budget(root, DEFAULT_MEMORY_BUDGET)
    }

    /// Opens (creating) a cache at `root` with an explicit byte budget for
    /// [`Cache::get_or_convert_bytes`]'s in-memory cache (`0` disables RAM caching).
    pub fn open_with_memory_budget(
        root: impl Into<PathBuf>,
        max_mem_bytes: usize,
    ) -> Result<Self> {
        let root = root.into();
        victory_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache {
            inner: Arc::new(CacheInner {
                root,
                pid: std::process::id(),
                created_dirs: [const { AtomicU64::new(0) }; 4],
                shards: std::array::from_fn(|_| Shard::new()),
                mem_bytes: AtomicUsize::new(0),
                max_mem_bytes,
            }),
        })
    }

    /// Bytes currently held in the in-memory cache.
    pub fn memory_bytes(&self) -> usize {
        self.inner.mem_bytes.load(Ordering::Acquire)
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.0.to_hex();
        let s = hex.as_bytes();
        let mut rel = [0u8; 65];
        rel[0] = s[0];
        rel[1] = s[1];
        rel[2] = std::path::MAIN_SEPARATOR as u8;
        rel[3..65].copy_from_slice(&s[2..64]);
        let rel_str = std::str::from_utf8(&rel).expect("ASCII hex cache path");
        let mut path = PathBuf::with_capacity(self.inner.root.as_os_str().len() + 66);
        path.push(&self.inner.root);
        path.push(rel_str);
        path
    }

    fn ensure_shard_dir(&self, shard: u8, dir: &Path) -> io::Result<()> {
        let word = (shard >> 6) as usize;
        let bit = 1u64 << (shard & 63);
        if self.inner.created_dirs[word].load(Ordering::Acquire) & bit != 0 {
            return Ok(());
        }
        std::fs::create_dir_all(dir)?;
        self.inner.created_dirs[word].fetch_or(bit, Ordering::Release);
        Ok(())
    }

    fn cache_mem(&self, shard: &Shard, key: CacheKey, bytes: Arc<[u8]>) {
        let len = bytes.len();
        let limit = self.inner.max_mem_bytes;
        if limit == 0 || len > limit {
            return;
        }
        if self
            .inner
            .mem_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = cur.checked_add(len)?;
                (next <= limit).then_some(next)
            })
            .is_err()
        {
            return;
        }
        let mut mem = shard.mem.write().unwrap_or_else(|e| e.into_inner());
        match mem.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(bytes);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                // Already cached by a racing reader/leader; refund reservation.
                self.inner.mem_bytes.fetch_sub(len, Ordering::AcqRel);
            }
        }
    }

    /// Evicts `key` from the in-memory cache and deletes its on-disk file if
    /// present (e.g. when a caller detects a corrupted payload).
    pub fn invalidate(&self, key: &CacheKey) {
        let shard = self.inner.shard(key);
        let removed = shard
            .mem
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
        if let Some(bytes) = removed {
            self.inner
                .mem_bytes
                .fetch_sub(bytes.len(), Ordering::AcqRel);
        }
        let _ = std::fs::remove_file(self.path_for(key));
    }

    fn publish_bytes(&self, output: &[u8], key: CacheKey, path: &Path) -> Result<()> {
        let dir = path.parent().expect("hashed path has a parent");
        let shard = key.0.as_bytes()[0];
        self.ensure_shard_dir(shard, dir)?;
        // Write-then-rename so readers never see partial output.
        let (tmp, mut file) = match tempfile_in(dir, self.inner.pid) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let word = (shard >> 6) as usize;
                let bit = 1u64 << (shard & 63);
                self.inner.created_dirs[word].fetch_and(!bit, Ordering::Relaxed);
                self.ensure_shard_dir(shard, dir)?;
                tempfile_in(dir, self.inner.pid)?
            }
            Err(e) => return Err(e.into()),
        };
        let written = file.write_all(output);
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, path));
        if let Err(err) = published {
            let _ = std::fs::remove_file(&tmp);
            // Another process may have published the identical content-addressed
            // file concurrently (on Windows rename fails over an existing open
            // target). Never accept a directory (`is_file`).
            if path.is_file() {
                return Ok(());
            }
            return Err(err.into());
        }
        Ok(())
    }

    fn convert_and_publish(
        &self,
        converter: &dyn Converter,
        input: &[u8],
        key: CacheKey,
        path: &Path,
    ) -> Result<Vec<u8>> {
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        self.publish_bytes(&output, key, path)?;
        Ok(output)
    }

    /// Returns the cached output path for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let shard = self.inner.shard(&key);
        let mut checked_epoch = shard.published.load(Ordering::Acquire);
        if path.is_file() {
            tracing::trace!(converter = converter.id(), key = %key.0.to_hex(), "cache hit");
            return Ok(path);
        }
        loop {
            enum Role {
                Leader(Arc<Inflight>),
                Follower(Arc<Inflight>),
            }
            let role = {
                let mut inflight = shard.inflight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(existing) = inflight.get(&key) {
                    Role::Follower(existing.clone())
                } else {
                    let gate = Arc::new(Inflight {
                        done: Mutex::new(false),
                        ready: Condvar::new(),
                    });
                    inflight.insert(key, gate.clone());
                    Role::Leader(gate)
                }
            };
            match role {
                Role::Follower(gate) => {
                    let mut done = gate.done.lock().unwrap_or_else(|e| e.into_inner());
                    while !*done {
                        done = gate.ready.wait(done).unwrap_or_else(|e| e.into_inner());
                    }
                    checked_epoch = shard.published.load(Ordering::Acquire);
                    if path.is_file() {
                        tracing::trace!(
                            converter = converter.id(),
                            key = %key.0.to_hex(),
                            "cache hit (coalesced)"
                        );
                        return Ok(path);
                    }
                }
                Role::Leader(gate) => {
                    struct Guard<'a> {
                        shard: &'a Shard,
                        key: CacheKey,
                        gate: Arc<Inflight>,
                    }
                    impl Drop for Guard<'_> {
                        fn drop(&mut self) {
                            self.shard
                                .inflight
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&self.key);
                            *self.gate.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            self.gate.ready.notify_all();
                        }
                    }
                    let _guard = Guard { shard, key, gate };
                    // Only re-stat if another leader published into this shard
                    // between our initial miss check and acquiring leadership.
                    if shard.published.load(Ordering::Acquire) != checked_epoch && path.is_file() {
                        tracing::trace!(
                            converter = converter.id(),
                            key = %key.0.to_hex(),
                            "cache hit"
                        );
                        return Ok(path);
                    }
                    self.convert_and_publish(converter, input, key, &path)?;
                    shard.published.fetch_add(1, Ordering::Release);
                    return Ok(path);
                }
            }
        }
    }

    /// Returns `(path, bytes)` for `input`, serving repeated lookups from the
    /// bounded sharded RAM cache with zero disk I/O and returning converted
    /// bytes directly without re-reading the published file.
    pub fn get_or_convert_bytes(
        &self,
        converter: &dyn Converter,
        input: &[u8],
    ) -> Result<(PathBuf, Arc<[u8]>)> {
        self.get_or_convert_bytes_salted(converter, &[], input)
    }

    /// Like [`Cache::get_or_convert_bytes`], hashing `[salt, input]` for the
    /// cache key (bit-identical to passing `[salt, input].concat()` to
    /// [`Cache::get_or_convert`]) while passing `input` directly to `converter`
    /// with zero intermediate concatenation allocation.
    pub fn get_or_convert_bytes_salted(
        &self,
        converter: &dyn Converter,
        salt: &[u8],
        input: &[u8],
    ) -> Result<(PathBuf, Arc<[u8]>)> {
        let key = CacheKey::new_with_salt(converter, salt, input);
        let shard = self.inner.shard(&key);
        if let Some(bytes) = shard
            .mem
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
        {
            tracing::trace!(converter = converter.id(), key = %key.0.to_hex(), "cache hit (mem)");
            return Ok((self.path_for(&key), bytes));
        }
        let path = self.path_for(&key);
        let mut checked_epoch = shard.published.load(Ordering::Acquire);
        if let Ok(vec) = std::fs::read(&path) {
            let bytes: Arc<[u8]> = Arc::from(vec);
            self.cache_mem(shard, key, bytes.clone());
            tracing::trace!(converter = converter.id(), key = %key.0.to_hex(), "cache hit (disk)");
            return Ok((path, bytes));
        }
        loop {
            enum Role {
                Leader(Arc<Inflight>),
                Follower(Arc<Inflight>),
            }
            let role = {
                let mut inflight = shard.inflight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(existing) = inflight.get(&key) {
                    Role::Follower(existing.clone())
                } else {
                    let gate = Arc::new(Inflight {
                        done: Mutex::new(false),
                        ready: Condvar::new(),
                    });
                    inflight.insert(key, gate.clone());
                    Role::Leader(gate)
                }
            };
            match role {
                Role::Follower(gate) => {
                    let mut done = gate.done.lock().unwrap_or_else(|e| e.into_inner());
                    while !*done {
                        done = gate.ready.wait(done).unwrap_or_else(|e| e.into_inner());
                    }
                    if let Some(bytes) = shard
                        .mem
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&key)
                        .cloned()
                    {
                        tracing::trace!(
                            converter = converter.id(),
                            key = %key.0.to_hex(),
                            "cache hit (coalesced mem)"
                        );
                        return Ok((path, bytes));
                    }
                    checked_epoch = shard.published.load(Ordering::Acquire);
                    if let Ok(vec) = std::fs::read(&path) {
                        let bytes: Arc<[u8]> = Arc::from(vec);
                        self.cache_mem(shard, key, bytes.clone());
                        tracing::trace!(
                            converter = converter.id(),
                            key = %key.0.to_hex(),
                            "cache hit (coalesced disk)"
                        );
                        return Ok((path, bytes));
                    }
                }
                Role::Leader(gate) => {
                    struct Guard<'a> {
                        shard: &'a Shard,
                        key: CacheKey,
                        gate: Arc<Inflight>,
                    }
                    impl Drop for Guard<'_> {
                        fn drop(&mut self) {
                            self.shard
                                .inflight
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&self.key);
                            *self.gate.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            self.gate.ready.notify_all();
                        }
                    }
                    let _guard = Guard { shard, key, gate };
                    if shard.published.load(Ordering::Acquire) != checked_epoch {
                        if let Some(bytes) = shard
                            .mem
                            .read()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&key)
                            .cloned()
                        {
                            return Ok((path, bytes));
                        }
                        if let Ok(vec) = std::fs::read(&path) {
                            let bytes: Arc<[u8]> = Arc::from(vec);
                            self.cache_mem(shard, key, bytes.clone());
                            return Ok((path, bytes));
                        }
                    }
                    let output = self.convert_and_publish(converter, input, key, &path)?;
                    let bytes: Arc<[u8]> = Arc::from(output);
                    self.cache_mem(shard, key, bytes.clone());
                    shard.published.fetch_add(1, Ordering::Release);
                    return Ok((path, bytes));
                }
            }
        }
    }
}

fn tempfile_in(dir: &Path, pid: u32) -> io::Result<(PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    create_tempfile_in(dir, pid, &COUNTER)
}

fn create_tempfile_in(dir: &Path, pid: u32, counter: &AtomicU64) -> io::Result<(PathBuf, File)> {
    // An interrupted writer can leave a file behind, and process IDs are
    // reused. Keep it intact and try a new name rather than failing a miss.
    let mut name_buf = [0u8; 48];
    for _ in 0..128 {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        let mut cursor = io::Cursor::new(&mut name_buf[..]);
        write!(&mut cursor, ".tmp-{pid}-{n}").expect("temp name fits in 48 bytes");
        let len = cursor.position() as usize;
        let name = std::str::from_utf8(&name_buf[..len]).expect("ASCII temp name");
        let path = dir.join(name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not create a unique cache staging file after 128 attempts",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Upper {
        version: u32,
        runs: AtomicUsize,
    }

    impl Converter for Upper {
        fn id(&self) -> &'static str {
            "test.upper"
        }
        fn version(&self) -> u32 {
            self.version
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            Ok(input.to_ascii_uppercase())
        }
    }

    #[test]
    fn converts_once_then_hits() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let a = cache.get_or_convert(&conv, b"abc").unwrap();
        let b = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(a, b);
        assert_eq!(std::fs::read(&a).unwrap(), b"ABC");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn failed_publication_removes_the_staging_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let path = cache.path_for(&CacheKey::new(&conv, b"abc"));
        std::fs::create_dir_all(&path).unwrap();

        assert!(cache.get_or_convert(&conv, b"abc").is_err());
        assert!(path.is_dir());
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn staging_retries_collisions_without_changing_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let counter = AtomicU64::new(0);
        for n in 0..2 {
            std::fs::write(dir.path().join(format!(".tmp-{pid}-{n}")), b"stale").unwrap();
        }

        let (path, mut file) = create_tempfile_in(dir.path(), pid, &counter).unwrap();
        file.write_all(b"fresh").unwrap();
        drop(file);
        assert_eq!(
            path.file_name().unwrap(),
            format!(".tmp-{pid}-2").as_str()
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"fresh");
        for n in 0..2 {
            assert_eq!(
                std::fs::read(dir.path().join(format!(".tmp-{pid}-{n}"))).unwrap(),
                b"stale"
            );
        }
        assert_eq!(counter.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn staging_collision_retries_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let counter = AtomicU64::new(0);
        for n in 0..128 {
            std::fs::write(dir.path().join(format!(".tmp-{pid}-{n}")), b"stale").unwrap();
        }

        let error = create_tempfile_in(dir.path(), pid, &counter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(counter.load(Ordering::Relaxed), 128);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 128);
    }

    #[test]
    fn staging_does_not_retry_other_io_errors() {
        let dir = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let counter = AtomicU64::new(0);
        let missing = dir.path().join("missing");

        let error = create_tempfile_in(&missing, pid, &counter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        assert!(!missing.exists());
    }

    #[test]
    fn version_bump_invalidates() {
        let v1 = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let v2 = Upper {
            version: 2,
            runs: AtomicUsize::new(0),
        };
        assert_ne!(CacheKey::new(&v1, b"x"), CacheKey::new(&v2, b"x"));
    }

    #[test]
    fn refuses_cache_inside_repo() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        assert!(Cache::open(inside).is_err());
    }

    #[test]
    fn concurrent_misses_coalesce_to_single_conversion() {
        use std::sync::Barrier;
        use std::time::Duration;

        struct SlowUpper {
            runs: AtomicUsize,
        }
        impl Converter for SlowUpper {
            fn id(&self) -> &'static str {
                "test.slow_upper"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                self.runs.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(30));
                Ok(input.to_ascii_uppercase())
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Arc::new(SlowUpper {
            runs: AtomicUsize::new(0),
        });
        const THREADS: usize = 16;
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let cache = cache.clone();
            let conv = conv.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                cache.get_or_convert(conv.as_ref(), b"shared_shader").unwrap()
            }));
        }
        let paths: Vec<PathBuf> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for p in &paths {
            assert_eq!(p, &paths[0]);
            assert_eq!(std::fs::read(p).unwrap(), b"SHARED_SHADER");
        }
        assert_eq!(
            conv.runs.load(Ordering::SeqCst),
            1,
            "16 concurrent misses must coalesce into a single conversion"
        );
    }

    #[test]
    fn recreates_shard_dir_if_deleted_externally() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let first = cache.get_or_convert(&conv, b"alpha").unwrap();
        let shard_dir = first.parent().unwrap().to_path_buf();
        std::fs::remove_dir_all(&shard_dir).unwrap();
        assert!(!shard_dir.exists());
        let again = cache.get_or_convert(&conv, b"alpha").unwrap();
        assert_eq!(first, again);
        assert_eq!(std::fs::read(&again).unwrap(), b"ALPHA");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn concurrent_distinct_keys_convert_in_parallel_across_shards() {
        use std::sync::Barrier;

        struct BarrierUpper {
            barrier: Barrier,
        }
        impl Converter for BarrierUpper {
            fn id(&self) -> &'static str {
                "test.barrier_upper"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                // Only passes if all 4 distinct keys enter `convert()` concurrently.
                self.barrier.wait();
                Ok(input.to_ascii_uppercase())
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Arc::new(BarrierUpper {
            barrier: Barrier::new(4),
        });
        let inputs = [b"shader_a".as_slice(), b"shader_b", b"shader_c", b"shader_d"];
        let handles: Vec<_> = inputs
            .iter()
            .map(|&inp| {
                let cache = cache.clone();
                let conv = conv.clone();
                std::thread::spawn(move || cache.get_or_convert(conv.as_ref(), inp).unwrap())
            })
            .collect();
        for (h, inp) in handles.into_iter().zip(inputs) {
            let p = h.join().unwrap();
            assert_eq!(std::fs::read(&p).unwrap(), inp.to_ascii_uppercase());
        }
    }

    #[test]
    fn memory_cache_serves_bytes_without_disk_reread_and_respects_budget_and_invalidate() {
        let tmp = tempfile::tempdir().unwrap();
        // Budget fits two 8-byte entries (16 bytes), rejects a third.
        let cache = Cache::open_with_memory_budget(tmp.path().join("cache"), 16).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let (p1, b1) = cache.get_or_convert_bytes(&conv, b"shader01").unwrap();
        assert_eq!(&*b1, b"SHADER01");
        assert_eq!(cache.memory_bytes(), 8);
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);

        // Delete disk file behind the scenes: RAM hit returns identical Arc without disk I/O.
        std::fs::remove_file(&p1).unwrap();
        let (p1_hit, b1_hit) = cache.get_or_convert_bytes(&conv, b"shader01").unwrap();
        assert_eq!(p1_hit, p1);
        assert!(Arc::ptr_eq(&b1, &b1_hit));
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);

        // `invalidate` clears RAM + disk so the next lookup reconverts.
        let key1 = CacheKey::new(&conv, b"shader01");
        cache.invalidate(&key1);
        assert_eq!(cache.memory_bytes(), 0);
        let (_, b1_rebuilt) = cache.get_or_convert_bytes(&conv, b"shader01").unwrap();
        assert_eq!(&*b1_rebuilt, b"SHADER01");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 2);
        assert_eq!(cache.memory_bytes(), 8);

        // Second entry fills budget (16/16); third still works on disk without exceeding budget.
        let (_, b2) = cache.get_or_convert_bytes(&conv, b"shader02").unwrap();
        assert_eq!(&*b2, b"SHADER02");
        assert_eq!(cache.memory_bytes(), 16);
        let (p3, b3) = cache.get_or_convert_bytes(&conv, b"shader03").unwrap();
        assert_eq!(&*b3, b"SHADER03");
        assert_eq!(std::fs::read(&p3).unwrap(), b"SHADER03");
        assert_eq!(cache.memory_bytes(), 16);
    }

    #[test]
    fn concurrent_bytes_misses_coalesce_and_share_memory_arc() {
        use std::sync::Barrier;
        use std::time::Duration;

        struct SlowUpper {
            runs: AtomicUsize,
        }
        impl Converter for SlowUpper {
            fn id(&self) -> &'static str {
                "test.slow_bytes"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                self.runs.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(20));
                Ok(input.to_ascii_uppercase())
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Arc::new(SlowUpper {
            runs: AtomicUsize::new(0),
        });
        const THREADS: usize = 16;
        let barrier = Arc::new(Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let cache = cache.clone();
                let conv = conv.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    cache
                        .get_or_convert_bytes(conv.as_ref(), b"shared_dxil_blob")
                        .unwrap()
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (p, b) in &results {
            assert_eq!(p, &results[0].0);
            assert!(Arc::ptr_eq(b, &results[0].1));
            assert_eq!(&**b, b"SHARED_DXIL_BLOB");
        }
        assert_eq!(conv.runs.load(Ordering::SeqCst), 1);
        assert_eq!(cache.memory_bytes(), b"SHARED_DXIL_BLOB".len());
    }

    #[test]
    fn salted_key_matches_concat_and_shares_disk_cache_entry() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let salt = [0x5Au8; 32];
        let payload = b"shader_body_bytes";
        let concat = [&salt[..], payload].concat();
        assert_eq!(
            CacheKey::new_with_salt(&conv, &salt, payload),
            CacheKey::new(&conv, &concat)
        );

        let (p_salted, bytes) = cache
            .get_or_convert_bytes_salted(&conv, &salt, payload)
            .unwrap();
        assert_eq!(&*bytes, b"SHADER_BODY_BYTES");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
        // Existing `get_or_convert` with concatenated input hits the exact same file.
        let p_concat = cache.get_or_convert(&conv, &concat).unwrap();
        assert_eq!(p_concat, p_salted);
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
    }
}
