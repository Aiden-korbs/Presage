use presage_trace_format::PrefillReader;
use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::process::ExitCode;

fn inspect(path: &str, top_k: usize, hidden_size: usize) -> Result<(), Box<dyn std::error::Error>> {
    let mut batches = 0_u64;
    let mut positions = 0_u64;
    let mut feature_positions = 0_u64;
    let mut next_position = BTreeMap::<u32, u64>::new();

    for batch in PrefillReader::new(File::open(path)?, top_k, hidden_size)? {
        let batch = batch?;
        let expected = next_position.entry(batch.layer).or_default();
        if u64::from(batch.start_position) != *expected {
            return Err(format!(
                "layer {} position discontinuity: expected {}, found {}",
                batch.layer, *expected, batch.start_position
            )
            .into());
        }
        *expected += batch.token_count as u64;
        positions += batch.token_count as u64;
        if batch.router_input_bf16.is_some() {
            feature_positions += batch.token_count as u64;
        }
        batches += 1;
    }

    println!("format: Strata STRATA_DBG_FEAT prefill dump");
    println!("batches: {batches}");
    println!("layers: {}", next_position.len());
    println!("layer-token positions: {positions}");
    println!("positions with router-input features: {feature_positions}");
    println!("top-k: {top_k}");
    println!("hidden size: {hidden_size}");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args
        .next()
        .unwrap_or_else(|| "presage-prefill-inspect".into());
    let (Some(path), Some(top_k), Some(hidden_size)) = (args.next(), args.next(), args.next())
    else {
        eprintln!("usage: {program} TRACE.feat TOP_K HIDDEN_SIZE");
        return ExitCode::from(2);
    };
    if args.next().is_some() {
        eprintln!("usage: {program} TRACE.feat TOP_K HIDDEN_SIZE");
        return ExitCode::from(2);
    }

    let result = top_k
        .parse::<usize>()
        .and_then(|top_k| {
            hidden_size
                .parse::<usize>()
                .map(|hidden_size| (top_k, hidden_size))
        })
        .map_err(|error| error.to_string())
        .and_then(|(top_k, hidden_size)| {
            inspect(&path, top_k, hidden_size).map_err(|error| error.to_string())
        });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("trace inspection failed: {error}");
            ExitCode::FAILURE
        }
    }
}
