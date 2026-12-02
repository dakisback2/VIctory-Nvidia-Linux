use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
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

const INFLIGHT_SHARDS: usize = 16;

#[derive(Debug)]
struct CacheInner {
    root: PathBuf,
    /// 256-bit set of `00..ff` hex shard directories already confirmed created.
    created_dirs: [AtomicU64; 4],
    /// Sharded single-flight deduplication so concurrent pipeline workers
    /// missing on the same key convert it once while distinct keys don't contend.
    inflight: [Mutex<HashMap<CacheKey, Arc<Inflight>>>; INFLIGHT_SHARDS],
}

impl CacheInner {
    fn shard(&self, key: &CacheKey) -> &Mutex<HashMap<CacheKey, Arc<Inflight>>> {
        &self.inflight[usize::from(key.0.as_bytes()[0]) & (INFLIGHT_SHARDS - 1)]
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
        let root = root.into();
        victory_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache {
            inner: Arc::new(CacheInner {
                root,
                created_dirs: [const { AtomicU64::new(0) }; 4],
                inflight: std::array::from_fn(|_| Mutex::new(HashMap::new())),
            }),
        })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.0.to_hex();
        let s = hex.as_str();
        let mut path = PathBuf::with_capacity(self.inner.root.as_os_str().len() + 66);
        path.push(&self.inner.root);
        path.push(&s[..2]);
        path.push(&s[2..]);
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

    fn convert_and_publish(
        &self,
        converter: &dyn Converter,
        input: &[u8],
        key: CacheKey,
        path: PathBuf,
    ) -> Result<PathBuf> {
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let dir = path.parent().expect("hashed path has a parent");
        let shard = key.0.as_bytes()[0];
        self.ensure_shard_dir(shard, dir)?;
        // Write-then-rename so readers never see partial output.
        let (tmp, mut file) = match tempfile_in(dir) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let word = (shard >> 6) as usize;
                let bit = 1u64 << (shard & 63);
                self.inner.created_dirs[word].fetch_and(!bit, Ordering::Relaxed);
                self.ensure_shard_dir(shard, dir)?;
                tempfile_in(dir)?
            }
            Err(e) => return Err(e.into()),
        };
        let written = file.write_all(&output);
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, &path));
        if let Err(err) = published {
            let _ = std::fs::remove_file(&tmp);
            // Another process may have published the identical content-addressed
            // file concurrently (on Windows rename fails over an existing open
            // target). Never accept a directory (`is_file`).
            if path.is_file() {
                return Ok(path);
            }
            return Err(err.into());
        }
        Ok(path)
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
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
                let mut inflight = self
                    .inner
                    .shard(&key)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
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
                        inner: &'a CacheInner,
                        key: CacheKey,
                        gate: Arc<Inflight>,
                    }
                    impl Drop for Guard<'_> {
                        fn drop(&mut self) {
                            self.inner
                                .shard(&self.key)
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&self.key);
                            *self.gate.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            self.gate.ready.notify_all();
                        }
                    }
                    let _guard = Guard {
                        inner: &self.inner,
                        key,
                        gate,
                    };
                    if path.is_file() {
                        tracing::trace!(
                            converter = converter.id(),
                            key = %key.0.to_hex(),
                            "cache hit"
                        );
                        return Ok(path);
                    }
                    return self.convert_and_publish(converter, input, key, path);
                }
            }
        }
    }
}

fn tempfile_in(dir: &Path) -> io::Result<(PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    create_tempfile_in(dir, &COUNTER)
}

fn create_tempfile_in(dir: &Path, counter: &AtomicU64) -> io::Result<(PathBuf, File)> {
    // An interrupted writer can leave a file behind, and process IDs are
    // reused. Keep it intact and try a new name rather than failing a miss.
    for _ in 0..128 {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".tmp-{}-{n}", std::process::id()));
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
        let counter = AtomicU64::new(0);
        for n in 0..2 {
            std::fs::write(
                dir.path().join(format!(".tmp-{}-{n}", std::process::id())),
                b"stale",
            )
            .unwrap();
        }

        let (path, mut file) = create_tempfile_in(dir.path(), &counter).unwrap();
        file.write_all(b"fresh").unwrap();
        drop(file);
        assert_eq!(
            path.file_name().unwrap(),
            format!(".tmp-{}-2", std::process::id()).as_str()
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"fresh");
        for n in 0..2 {
            assert_eq!(
                std::fs::read(dir.path().join(format!(".tmp-{}-{n}", std::process::id()))).unwrap(),
                b"stale"
            );
        }
        assert_eq!(counter.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn staging_collision_retries_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let counter = AtomicU64::new(0);
        for n in 0..128 {
            std::fs::write(
                dir.path().join(format!(".tmp-{}-{n}", std::process::id())),
                b"stale",
            )
            .unwrap();
        }

        let error = create_tempfile_in(dir.path(), &counter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(counter.load(Ordering::Relaxed), 128);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 128);
    }

    #[test]
    fn staging_does_not_retry_other_io_errors() {
        let dir = tempfile::tempdir().unwrap();
        let counter = AtomicU64::new(0);
        let missing = dir.path().join("missing");

        let error = create_tempfile_in(&missing, &counter).unwrap_err();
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
}
