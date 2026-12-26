use presage_trace_format::SpecTraceReader;
use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::BufReader;
use std::process::ExitCode;

fn inspect(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mut rounds = 0_u64;
    let mut accepted_prefixes = 0_u64;
    let mut total_ms = 0.0_f64;
    let mut widths = BTreeMap::<u8, u64>::new();
    let mut probability_fields = 0_u64;

    for round in SpecTraceReader::new(BufReader::new(File::open(path)?)) {
        let round = round?;
        rounds += 1;
        accepted_prefixes += u64::from(round.accepted_prefix);
        total_ms += round.elapsed_ms;
        probability_fields += round.draft_probabilities.len() as u64;
        *widths.entry(round.window_width).or_default() += 1;
    }

    println!("format: direct-generation STRATA_SPEC_TRACE");
    println!("timed rounds: {rounds}");
    println!("accepted-prefix tokens in records: {accepted_prefixes}");
    println!("recorded probability values: {probability_fields}");
    println!(
        "mean recorded round time (ms): {:.3}",
        mean(total_ms, rounds)
    );
    println!("window widths:");
    for (width, count) in widths {
        println!("  width={width}: {count}");
    }
    println!("note: this format has no token IDs or explicit token positions");
    Ok(())
}

fn mean(total: f64, count: u64) -> f64 {
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args.next().unwrap_or_else(|| "presage-spec-inspect".into());
    let Some(path) = args.next() else {
        eprintln!("usage: {program} TRACE.spec");
        return ExitCode::from(2);
    };
    if args.next().is_some() {
        eprintln!("usage: {program} TRACE.spec");
        return ExitCode::from(2);
    }
    match inspect(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("trace inspection failed: {error}");
            ExitCode::FAILURE
        }
    }
}
