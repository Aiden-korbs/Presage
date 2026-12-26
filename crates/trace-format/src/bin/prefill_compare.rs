use presage_trace_format::{PrefillBatch, PrefillReader};
use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{self, Read};
use std::process::ExitCode;

#[derive(Debug, Default)]
struct LayerStats {
    rows: u64,
    ordered_rows: u64,
    same_set_rows: u64,
    slots: u64,
    shared_experts: u64,
    same_slots: u64,
    weight_rows: u64,
    feature_rows: u64,
    identical_feature_rows: u64,
    feature_values: u64,
    identical_feature_values: u64,
}

#[derive(Debug)]
struct Comparison {
    batches: u64,
    top_k: usize,
    feature_coverage_matches: bool,
    layers: BTreeMap<u32, LayerStats>,
}

fn compare<R: Read>(left: R, right: R, top_k: usize, hidden_size: usize) -> io::Result<Comparison> {
    let mut left = PrefillReader::new(left, top_k, hidden_size)?;
    let mut right = PrefillReader::new(right, top_k, hidden_size)?;
    let mut comparison = Comparison {
        batches: 0,
        top_k,
        feature_coverage_matches: true,
        layers: BTreeMap::new(),
    };

    loop {
        match (left.next().transpose()?, right.next().transpose()?) {
            (Some(left_batch), Some(right_batch)) => {
                ensure_aligned(&left_batch, &right_batch, comparison.batches)?;
                compare_batch(&left_batch, &right_batch, &mut comparison);
                comparison.batches += 1;
            }
            (None, None) => break,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "trace batch count differs after {} aligned batches",
                        comparison.batches
                    ),
                ));
            }
        }
    }

    Ok(comparison)
}

fn ensure_aligned(left: &PrefillBatch, right: &PrefillBatch, batch_index: u64) -> io::Result<()> {
    if left.layer != right.layer
        || left.start_position != right.start_position
        || left.token_count != right.token_count
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "batch {batch_index} is not position-aligned: left layer {} position {} rows {}, right layer {} position {} rows {}",
                left.layer,
                left.start_position,
                left.token_count,
                right.layer,
                right.start_position,
                right.token_count
            ),
        ));
    }
    Ok(())
}

fn compare_batch(left: &PrefillBatch, right: &PrefillBatch, comparison: &mut Comparison) {
    let stats = comparison.layers.entry(left.layer).or_default();
    let top_k = comparison.top_k;

    match (&left.router_input_bf16, &right.router_input_bf16) {
        (Some(left_features), Some(right_features)) => {
            for row in 0..left.token_count {
                let start = row * left_features.len() / left.token_count;
                let end = (row + 1) * left_features.len() / left.token_count;
                let left_row = &left_features[start..end];
                let right_row = &right_features[start..end];
                stats.feature_rows += 1;
                stats.feature_values += left_row.len() as u64;
                if left_row == right_row {
                    stats.identical_feature_rows += 1;
                }
                stats.identical_feature_values += left_row
                    .iter()
                    .zip(right_row)
                    .filter(|(left, right)| left == right)
                    .count() as u64;
            }
        }
        (None, None) => {}
        _ => comparison.feature_coverage_matches = false,
    }

    for row in 0..left.token_count {
        let start = row * top_k;
        let end = start + top_k;
        let left_ids = &left.expert_ids[start..end];
        let right_ids = &right.expert_ids[start..end];
        let left_weights = &left.weights_bf16[start..end];
        let right_weights = &right.weights_bf16[start..end];

        stats.rows += 1;
        stats.slots += top_k as u64;
        stats.same_slots += left_ids
            .iter()
            .zip(right_ids)
            .filter(|(left, right)| left == right)
            .count() as u64;
        if left_ids == right_ids {
            stats.ordered_rows += 1;
        }
        if same_expert_set(left_ids, right_ids) {
            stats.same_set_rows += 1;
        }
        stats.shared_experts += shared_expert_count(left_ids, right_ids) as u64;
        if left_weights == right_weights {
            stats.weight_rows += 1;
        }
    }
}

fn same_expert_set(left: &[u16], right: &[u16]) -> bool {
    sorted_unique(left) == sorted_unique(right)
}

fn shared_expert_count(left: &[u16], right: &[u16]) -> usize {
    let left = sorted_unique(left);
    let right = sorted_unique(right);
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    shared
}

fn sorted_unique(values: &[u16]) -> Vec<u16> {
    let mut values = values.to_vec();
    values.sort_unstable();
    values.dedup();
    values
}

fn percent(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 * 100.0 / denominator as f64
    }
}

fn print_summary(comparison: &Comparison) {
    let totals = comparison
        .layers
        .values()
        .fold(LayerStats::default(), |mut totals, layer| {
            totals.rows += layer.rows;
            totals.ordered_rows += layer.ordered_rows;
            totals.same_set_rows += layer.same_set_rows;
            totals.slots += layer.slots;
            totals.shared_experts += layer.shared_experts;
            totals.same_slots += layer.same_slots;
            totals.weight_rows += layer.weight_rows;
            totals.feature_rows += layer.feature_rows;
            totals.identical_feature_rows += layer.identical_feature_rows;
            totals.feature_values += layer.feature_values;
            totals.identical_feature_values += layer.identical_feature_values;
            totals
        });

    println!("format: aligned Strata prefill traces");
    println!("batches: {}", comparison.batches);
    println!("layers: {}", comparison.layers.len());
    println!("layer-token rows: {}", totals.rows);
    println!(
        "ordered expert IDs: {}/{} ({:.2}%)",
        totals.ordered_rows,
        totals.rows,
        percent(totals.ordered_rows, totals.rows)
    );
    println!(
        "same expert set: {}/{} ({:.2}%)",
        totals.same_set_rows,
        totals.rows,
        percent(totals.same_set_rows, totals.rows)
    );
    println!(
        "IDs shared across top-k sets: {}/{} ({:.2}%)",
        totals.shared_experts,
        totals.slots,
        percent(totals.shared_experts, totals.slots)
    );
    println!(
        "same IDs in same slots: {}/{} ({:.2}%)",
        totals.same_slots,
        totals.slots,
        percent(totals.same_slots, totals.slots)
    );
    println!(
        "bit-identical BF16 route-weight rows: {}/{} ({:.2}%)",
        totals.weight_rows,
        totals.rows,
        percent(totals.weight_rows, totals.rows)
    );
    if totals.feature_rows > 0 {
        println!(
            "bit-identical router-input rows: {}/{} ({:.2}%)",
            totals.identical_feature_rows,
            totals.feature_rows,
            percent(totals.identical_feature_rows, totals.feature_rows)
        );
        println!(
            "identical router-input BF16 values: {}/{} ({:.2}%)",
            totals.identical_feature_values,
            totals.feature_values,
            percent(totals.identical_feature_values, totals.feature_values)
        );
    } else if comparison.feature_coverage_matches {
        println!("router-input feature rows: none in both traces");
    } else {
        println!("router-input feature rows: no common feature coverage");
    }
    if !comparison.feature_coverage_matches {
        println!(
            "router-input coverage differs; percentages include only rows captured in both traces"
        );
    }

    println!("per layer:");
    for (layer, stats) in &comparison.layers {
        let features = if stats.feature_rows == 0 {
            "n/a".to_string()
        } else {
            format!(
                "{:.2}% ({}/{})",
                percent(stats.identical_feature_rows, stats.feature_rows),
                stats.identical_feature_rows,
                stats.feature_rows
            )
        };
        println!(
            "  {layer}: rows={} ordered={:.2}% set={:.2}% slots={:.2}% weights={:.2}% features={features}",
            stats.rows,
            percent(stats.ordered_rows, stats.rows),
            percent(stats.same_set_rows, stats.rows),
            percent(stats.same_slots, stats.slots),
            percent(stats.weight_rows, stats.rows)
        );
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args();
    let program = args
        .next()
        .unwrap_or_else(|| "presage-prefill-compare".into());
    let (Some(left_path), Some(right_path), Some(top_k), Some(hidden_size)) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        return Err(format!("usage: {program} TRACE_A.feat TRACE_B.feat TOP_K HIDDEN_SIZE").into());
    };
    if args.next().is_some() {
        return Err(format!("usage: {program} TRACE_A.feat TRACE_B.feat TOP_K HIDDEN_SIZE").into());
    }
    let top_k = top_k.parse::<usize>()?;
    let hidden_size = hidden_size.parse::<usize>()?;
    let comparison = compare(
        File::open(left_path)?,
        File::open(right_path)?,
        top_k,
        hidden_size,
    )?;
    print_summary(&comparison);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("prefill trace comparison failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compare;
    use std::io::Cursor;

    fn batch(
        layer: i32,
        position: i32,
        rows: i32,
        ids: &[u16],
        weights: &[u16],
        features: Option<&[u16]>,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        let flags = i32::from(features.is_some());
        for value in [layer, position, rows, flags] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in ids
            .iter()
            .chain(weights)
            .chain(features.into_iter().flatten())
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn compares_routes_weights_and_features_by_aligned_position() {
        let left = batch(
            3,
            0,
            2,
            &[1, 2, 3, 4],
            &[0x3e80, 0x3f00, 0x3d00, 0x3f40],
            Some(&[10, 11, 12, 13]),
        );
        let right = batch(
            3,
            0,
            2,
            &[1, 2, 4, 3],
            &[0x3e80, 0x3f00, 0x3f40, 0x3d00],
            Some(&[10, 11, 12, 99]),
        );
        let comparison = compare(Cursor::new(left), Cursor::new(right), 2, 2).unwrap();
        let layer = &comparison.layers[&3];
        assert_eq!(layer.rows, 2);
        assert_eq!(layer.ordered_rows, 1);
        assert_eq!(layer.same_set_rows, 2);
        assert_eq!(layer.shared_experts, 4);
        assert_eq!(layer.same_slots, 2);
        assert_eq!(layer.weight_rows, 1);
        assert_eq!(layer.feature_rows, 2);
        assert_eq!(layer.identical_feature_rows, 1);
        assert_eq!(layer.identical_feature_values, 3);
    }

    #[test]
    fn rejects_misaligned_batches() {
        let left = batch(0, 0, 1, &[1], &[0x3f80], None);
        let right = batch(0, 1, 1, &[1], &[0x3f80], None);
        let error = compare(Cursor::new(left), Cursor::new(right), 1, 2).unwrap_err();
        assert!(error.to_string().contains("not position-aligned"));
    }

    #[test]
    fn reports_feature_coverage_mismatch_without_losing_route_comparison() {
        let left = batch(0, 0, 1, &[1], &[0x3f80], None);
        let right = batch(0, 0, 1, &[1], &[0x3f80], Some(&[10, 11]));
        let comparison = compare(Cursor::new(left), Cursor::new(right), 1, 2).unwrap();
        assert!(!comparison.feature_coverage_matches);
        assert_eq!(comparison.layers[&0].ordered_rows, 1);
    }
}
