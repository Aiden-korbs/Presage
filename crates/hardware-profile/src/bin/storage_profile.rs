use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::env;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::process::ExitCode;
use std::ptr::NonNull;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const O_DIRECT: i32 = 0x4000;
const IO_ALIGNMENT: usize = 4096;
const MIB: usize = 1024 * 1024;

struct AlignedBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedBuffer {
    fn new(size: usize) -> Self {
        let layout = Layout::from_size_align(size, IO_ALIGNMENT).expect("valid I/O buffer layout");
        // SAFETY: `layout` is non-zero and valid. Ownership of the returned
        // allocation is kept in this value and released in Drop.
        let ptr =
            NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout));
        Self { ptr, layout }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is valid for `layout.size()` bytes and this
        // buffer is uniquely owned by the calling worker.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

// SAFETY: the allocation is uniquely owned; moving its pointer between threads
// does not create aliases. The buffer is never shared.
unsafe impl Send for AlignedBuffer {}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: this is the pointer and layout returned by `alloc` in new().
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

#[derive(Clone, Copy)]
enum AccessPattern {
    Sequential,
    Random,
}

impl AccessPattern {
    fn name(self) -> &'static str {
        match self {
            Self::Sequential => "sequential",
            Self::Random => "random",
        }
    }
}

struct TrialResult {
    elapsed_seconds: f64,
    p50_milliseconds: f64,
    p95_milliseconds: f64,
    bytes: u64,
}

fn parse_list(value: &str, name: &str) -> Result<Vec<usize>, String> {
    let values = value
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<usize>()
                .map_err(|error| format!("invalid {name} value {part:?}: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() || values.contains(&0) {
        return Err(format!("{name} must contain positive integers"));
    }
    Ok(values)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn read_one(file: &File, buffer: &mut AlignedBuffer, offset: u64) -> io::Result<()> {
    let mut filled = 0;
    while filled < buffer.layout.size() {
        let count = file.read_at(&mut buffer.as_mut_slice()[filled..], offset + filled as u64)?;
        if count == 0 || (count < buffer.layout.size() - filled && count % IO_ALIGNMENT != 0) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("short or unaligned direct read at offset {offset}"),
            ));
        }
        filled += count;
    }
    Ok(())
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * percentile).ceil() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn run_trial(
    file: Arc<File>,
    file_size: u64,
    block_size: usize,
    queue_depth: usize,
    operations: usize,
    pattern: AccessPattern,
    seed: u64,
) -> Result<TrialResult, String> {
    let slots = (file_size - block_size as u64) / block_size as u64 + 1;
    let workers = queue_depth.min(operations);
    let started = Instant::now();
    let joined = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let file = Arc::clone(&file);
            handles.push(scope.spawn(move || -> Result<Vec<f64>, String> {
                let mut buffer = AlignedBuffer::new(block_size);
                let mut latencies = Vec::with_capacity(operations.div_ceil(workers));
                let mut operation = worker;
                while operation < operations {
                    let block = match pattern {
                        AccessPattern::Sequential => operation as u64 % slots,
                        AccessPattern::Random => splitmix64(seed ^ operation as u64) % slots,
                    };
                    let offset = block * block_size as u64;
                    let before = Instant::now();
                    read_one(&file, &mut buffer, offset).map_err(|error| error.to_string())?;
                    latencies.push(before.elapsed().as_secs_f64() * 1000.0);
                    operation += workers;
                }
                Ok(latencies)
            }));
        }

        let mut latencies = Vec::with_capacity(operations);
        for handle in handles {
            match handle.join() {
                Ok(Ok(mut values)) => latencies.append(&mut values),
                Ok(Err(error)) => return Err(error),
                Err(_) => return Err("read worker panicked".to_string()),
            }
        }
        Ok(latencies)
    })?;
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let bytes = block_size as u64 * operations as u64;
    let mut sorted = joined;
    sorted.sort_by(f64::total_cmp);
    Ok(TrialResult {
        elapsed_seconds,
        p50_milliseconds: percentile(&sorted, 0.50),
        p95_milliseconds: percentile(&sorted, 0.95),
        bytes,
    })
}

fn usage(program: &str) -> String {
    format!(
        "usage: {program} --file MODEL_FILE [--block-sizes 65536,1048576,2097152] \
         [--depths 1,4,16] [--ops 64] [--repeats 3]"
    )
}

fn run() -> Result<(), String> {
    let mut args = env::args();
    let program = args
        .next()
        .unwrap_or_else(|| "presage-storage-profile".into());
    let mut file_path = None::<PathBuf>;
    let mut block_sizes = vec![64 * 1024, MIB, 2 * MIB];
    let mut depths = vec![1, 4, 16];
    let mut operations = 64_usize;
    let mut repeats = 3_usize;

    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| usage(&program))?;
        match flag.as_str() {
            "--file" => file_path = Some(PathBuf::from(value)),
            "--block-sizes" => block_sizes = parse_list(&value, "block size")?,
            "--depths" => depths = parse_list(&value, "queue depth")?,
            "--ops" => {
                operations = value
                    .parse()
                    .map_err(|error| format!("invalid --ops value: {error}"))?
            }
            "--repeats" => {
                repeats = value
                    .parse()
                    .map_err(|error| format!("invalid --repeats value: {error}"))?
            }
            _ => return Err(usage(&program)),
        }
    }

    let path = file_path.ok_or_else(|| usage(&program))?;
    if operations == 0 || repeats == 0 {
        return Err("--ops and --repeats must be positive".into());
    }
    for block_size in &block_sizes {
        if block_size % IO_ALIGNMENT != 0 {
            return Err(format!(
                "block size {block_size} must be a multiple of {IO_ALIGNMENT}"
            ));
        }
    }

    let file_size = std::fs::metadata(&path)
        .map_err(|error| format!("cannot stat input file: {error}"))?
        .len();
    let mut options = OpenOptions::new();
    options.read(true).custom_flags(O_DIRECT);
    let direct_file = Arc::new(
        options
            .open(&path)
            .map_err(|error| format!("cannot open input read-only with O_DIRECT: {error}"))?,
    );
    if file_size < *block_sizes.iter().max().expect("non-empty block sizes") as u64 {
        return Err("input file is smaller than the largest requested block".into());
    }

    println!(
        "mode\tblock_bytes\tqueue_depth\trepeat\tbytes\tseconds\tMiB_per_second\tp50_ms\tp95_ms"
    );
    for &block_size in &block_sizes {
        for &depth in &depths {
            for pattern in [AccessPattern::Sequential, AccessPattern::Random] {
                for repeat in 0..repeats {
                    let result = run_trial(
                        Arc::clone(&direct_file),
                        file_size,
                        block_size,
                        depth,
                        operations,
                        pattern,
                        0x5052_4553_4147_4500 ^ repeat as u64,
                    )?;
                    let mib_per_second = result.bytes as f64 / MIB as f64 / result.elapsed_seconds;
                    println!(
                        "{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.2}\t{:.3}\t{:.3}",
                        pattern.name(),
                        block_size,
                        depth,
                        repeat + 1,
                        result.bytes,
                        result.elapsed_seconds,
                        mib_per_second,
                        result.p50_milliseconds,
                        result.p95_milliseconds
                    );
                }
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
