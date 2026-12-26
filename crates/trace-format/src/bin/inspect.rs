use presage_trace_format::{RoutingReader, RoutingRecord};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::File;
use std::process::ExitCode;

#[derive(Default)]
struct LayerSummary {
    records: u64,
    experts: BTreeSet<u32>,
    all_zero_weight_records: u64,
}

fn inspect(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let mut records = 0_u64;
    let mut top_k_counts = BTreeMap::<usize, u64>::new();
    let mut layers = BTreeMap::<u32, LayerSummary>::new();

    for record in RoutingReader::new(file) {
        let record: RoutingRecord = record?;
        records += 1;
        *top_k_counts.entry(record.expert_ids.len()).or_default() += 1;
        let layer = layers.entry(record.layer).or_default();
        layer.records += 1;
        layer.experts.extend(record.expert_ids);
        if record.weights.iter().all(|weight| *weight == 0.0) {
            layer.all_zero_weight_records += 1;
        }
    }

    println!("format: Strata --dump-routing legacy binary");
    println!("records: {records}");
    println!("layers: {}", layers.len());
    println!("top-k counts:");
    for (top_k, count) in top_k_counts {
        println!("  k={top_k}: {count}");
    }
    println!("per-layer records and unique experts:");
    for (layer, summary) in layers {
        println!(
            "  layer {layer}: records={}, unique_experts={}, all_zero_weight_records={}",
            summary.records,
            summary.experts.len(),
            summary.all_zero_weight_records
        );
    }
    println!(
        "limits: this format has no explicit token position, prefill/decode phase, timing, router logits, or MTP acceptance labels"
    );
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args
        .next()
        .unwrap_or_else(|| "presage-trace-inspect".into());
    let Some(path) = args.next() else {
        eprintln!("usage: {program} TRACE.bin");
        return ExitCode::from(2);
    };
    if args.next().is_some() {
        eprintln!("usage: {program} TRACE.bin");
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
