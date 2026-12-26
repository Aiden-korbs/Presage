use presage_trace_format::{RoutingReader, SpecRound, SpecTraceReader};
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::process::ExitCode;

#[derive(Debug)]
struct WindowPlan {
    id: usize,
    start_position: u64,
    width: usize,
    accepted_prefix: usize,
    accepted_draft_token_ids: Vec<u32>,
    committed_token_ids: Vec<u32>,
    proposal_ids_complete: bool,
    source: String,
    elapsed_ms: Option<f64>,
    draft_probabilities: Vec<f32>,
    input_token_ids: Vec<Option<u32>>,
    token_id_status: Vec<&'static str>,
}

struct JoinConfig<'a> {
    routing_path: &'a str,
    spec_path: &'a str,
    stdout_path: &'a str,
    max_new: usize,
    top_k: usize,
    layer_count: usize,
    expert_count: usize,
    default_source: &'a str,
}

fn parse_ids(value: &str, label: &str) -> io::Result<Vec<u32>> {
    let ids = value
        .split_whitespace()
        .map(|field| {
            field.parse::<u32>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{label} contains an invalid token ID"),
                )
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    if ids.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{label} token-ID list is empty"),
        ));
    }
    Ok(ids)
}

fn read_prompt_and_output<R: BufRead>(reader: R) -> io::Result<(Vec<u32>, Vec<u32>)> {
    let mut prompt = None;
    let mut output = None;
    for line in reader.lines() {
        let line = line?;
        let line = line.trim_start();
        if let Some(rest) = line.strip_prefix("prompt") {
            let rest = rest.trim_start();
            if let Some(ids) = rest.strip_prefix(':') {
                if prompt.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Strata stdout contains more than one prompt token line",
                    ));
                }
                prompt = Some(parse_ids(ids, "prompt")?);
            }
        }
        if let Some(rest) = line.strip_prefix("output") {
            let rest = rest.trim_start();
            if let Some(ids) = rest.strip_prefix(':') {
                if output.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Strata stdout contains more than one output token line",
                    ));
                }
                output = Some(parse_ids(ids, "output")?);
            }
        }
    }
    let prompt = prompt.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Strata stdout has no prompt token line",
        )
    })?;
    let output = output.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Strata stdout has no output token line",
        )
    })?;
    Ok((prompt, output))
}

fn build_windows(
    prompt: &[u32],
    generated: &[u32],
    rounds: &[SpecRound],
    max_new: usize,
    default_source: &str,
) -> io::Result<Vec<WindowPlan>> {
    if prompt.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "prompt must contain at least one token",
        ));
    }
    if max_new == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "max-new must be greater than zero",
        ));
    }
    if generated.len() != max_new {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "generated token count {} does not match --max-new {max_new}; the join requires a complete, non-EOS-terminated direct run",
                generated.len()
            ),
        ));
    }
    if !matches!(default_source, "mtp" | "unknown") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "default draft source must be 'mtp' or 'unknown'",
        ));
    }
    if prompt.len() > u64::MAX as usize || generated.len() > u64::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "prompt or output is too long to represent positions",
        ));
    }
    let prompt_count = prompt.len() as u64;
    let mut windows = vec![WindowPlan {
        id: 0,
        start_position: prompt_count - 1,
        width: 1,
        accepted_prefix: 0,
        accepted_draft_token_ids: Vec::new(),
        committed_token_ids: vec![generated[0]],
        proposal_ids_complete: true,
        source: "initial_singleton".into(),
        elapsed_ms: None,
        draft_probabilities: Vec::new(),
        input_token_ids: vec![prompt.last().copied()],
        token_id_status: vec!["prompt"],
    }];

    // In native-pack direct generation, the untimed first verify window contains
    // the final prompt token and commits generated[0]. Timed spec windows start
    // at the position of that generated token.
    let mut output_offset = 1_usize;
    for (index, round) in rounds.iter().enumerate() {
        let width = usize::from(round.window_width);
        let accepted = usize::from(round.accepted_prefix);
        if accepted >= width {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "round {} accepts {accepted} proposals in a width-{width} window",
                    index + 1
                ),
            ));
        }
        if output_offset >= generated.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "spec trace contains a round after the output limit was reached",
            ));
        }
        let remaining = generated.len() - output_offset;
        let emitted = (accepted + 1).min(remaining);
        let committed_end = output_offset + emitted;
        let accepted_emitted = accepted.min(emitted);
        let start_position = prompt_count
            .checked_add(output_offset as u64)
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "token position overflow"))?;
        let mut input_token_ids = Vec::with_capacity(width);
        let mut token_id_status = Vec::with_capacity(width);
        input_token_ids.push(generated.get(output_offset - 1).copied());
        token_id_status.push("committed_context");
        for proposal_index in 1..width {
            // A proposal that was accepted equals the corresponding committed
            // target token. Rejected and post-mismatch draft IDs are not present
            // in this legacy trace and must remain unknown.
            let accepted_output_index = output_offset + proposal_index - 1;
            if proposal_index <= accepted && accepted_output_index < generated.len() {
                input_token_ids.push(generated.get(accepted_output_index).copied());
                token_id_status.push("accepted_draft");
            } else {
                input_token_ids.push(None);
                token_id_status.push("draft_id_unobserved");
            }
        }
        windows.push(WindowPlan {
            id: index + 1,
            start_position,
            width,
            accepted_prefix: accepted,
            accepted_draft_token_ids: generated[output_offset..output_offset + accepted_emitted]
                .to_vec(),
            committed_token_ids: generated[output_offset..committed_end].to_vec(),
            proposal_ids_complete: accepted == width - 1 && accepted_emitted == width - 1,
            source: if round.suffix_source {
                "suffix_lookup".into()
            } else {
                default_source.into()
            },
            elapsed_ms: Some(round.elapsed_ms),
            draft_probabilities: round.draft_probabilities.clone(),
            input_token_ids,
            token_id_status,
        });
        output_offset += emitted;
    }
    if output_offset != generated.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "spec trace accounts for {} generated tokens after the initial singleton, but {} remain",
                output_offset - 1,
                generated.len() - output_offset
            ),
        ));
    }
    Ok(windows)
}

fn parse_positive(value: Option<&String>, name: &str) -> Result<usize, String> {
    let value = value.ok_or_else(|| format!("missing {name}"))?;
    let parsed = value
        .parse::<usize>()
        .map_err(|_| format!("invalid {name}"))?;
    if parsed == 0 {
        return Err(format!("{name} must be greater than zero"));
    }
    Ok(parsed)
}

fn inspect(config: JoinConfig<'_>) -> Result<(), Box<dyn std::error::Error>> {
    if config.top_k > 64 {
        return Err("top-k must be at most 64".into());
    }
    let (prompt, generated) =
        read_prompt_and_output(BufReader::new(File::open(config.stdout_path)?))?;
    let rounds = SpecTraceReader::new(BufReader::new(File::open(config.spec_path)?))
        .collect::<io::Result<Vec<_>>>()?;
    let windows = build_windows(
        &prompt,
        &generated,
        &rounds,
        config.max_new,
        config.default_source,
    )?;
    let routing = RoutingReader::new(BufReader::new(File::open(config.routing_path)?))
        .collect::<io::Result<Vec<_>>>()?;
    let expected_rows = windows.iter().map(|window| window.width).sum::<usize>();
    let expected_records = expected_rows
        .checked_mul(config.layer_count)
        .ok_or("expected route-record count overflow")?;
    if routing.len() != expected_records {
        return Err(format!(
            "routing trace has {} records; {expected_records} required for {} window rows across {} layers",
            routing.len(),
            expected_rows,
            config.layer_count
        )
        .into());
    }

    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "format\tpresage.direct-execution-join.v1")?;
    writeln!(out, "prompt_token_count\t{}", prompt.len())?;
    writeln!(out, "generated_token_count\t{}", generated.len())?;
    writeln!(out, "initial_singleton_position\t{}", prompt.len() - 1)?;
    writeln!(out, "initial_generated_token_position\t{}", prompt.len())?;
    writeln!(
        out,
        "window_id\tphase\tposition\tlayer\ttoken_id\ttoken_id_status\texpert_ids\tweight_status\tweights\twindow_width\taccepted_prefix\taccepted_draft_token_ids\tproposal_ids_complete\tcommitted_output_token_ids\tdraft_probabilities\tdraft_source\telapsed_ms"
    )?;

    let mut route_index = 0;
    for window in &windows {
        for layer in 0..config.layer_count {
            for row in 0..window.width {
                let record = &routing[route_index];
                route_index += 1;
                if record.layer as usize != layer {
                    return Err(format!(
                        "route record {route_index}: expected layer {layer}, found {}",
                        record.layer
                    )
                    .into());
                }
                if record.expert_ids.len() != config.top_k {
                    return Err(format!(
                        "route record {route_index}: expected top-k {}, found {}",
                        config.top_k,
                        record.expert_ids.len()
                    )
                    .into());
                }
                if record
                    .expert_ids
                    .iter()
                    .any(|&id| id as usize >= config.expert_count)
                {
                    return Err(format!(
                        "route record {route_index}: expert ID is outside 0..{}",
                        config.expert_count
                    )
                    .into());
                }
                let token_id = window.input_token_ids[row]
                    .map(|id| id.to_string())
                    .unwrap_or_else(|| "-".into());
                let expert_ids = record
                    .expert_ids
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let zero_sentinel = record.weights.iter().all(|weight| *weight == 0.0);
                let (weight_status, weights) = if zero_sentinel {
                    ("fused_sentinel_no_weights", "-".into())
                } else {
                    (
                        "recorded_f32",
                        record
                            .weights
                            .iter()
                            .map(|weight| format!("{weight:.8}"))
                            .collect::<Vec<_>>()
                            .join(","),
                    )
                };
                let elapsed = window
                    .elapsed_ms
                    .map(|value| format!("{value:.3}"))
                    .unwrap_or_else(|| "-".into());
                let accepted_drafts = window
                    .accepted_draft_token_ids
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let committed = window
                    .committed_token_ids
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let probabilities = window
                    .draft_probabilities
                    .iter()
                    .map(|value| format!("{value:.6}"))
                    .collect::<Vec<_>>()
                    .join(",");
                writeln!(
                    out,
                    "{}\tverify\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    window.id,
                    window.start_position + row as u64,
                    layer,
                    token_id,
                    window.token_id_status[row],
                    expert_ids,
                    weight_status,
                    weights,
                    window.width,
                    window.accepted_prefix,
                    accepted_drafts,
                    window.proposal_ids_complete,
                    committed,
                    probabilities,
                    window.source,
                    elapsed
                )?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn usage(program: &str) {
    eprintln!(
        "usage: {program} ROUTING.bin TRACE.spec STRATA_STDOUT MAX_NEW TOP_K LAYERS EXPERTS [mtp|unknown]"
    );
}

fn main() -> ExitCode {
    let args = env::args().collect::<Vec<_>>();
    if !(8..=9).contains(&args.len()) {
        usage(
            args.first()
                .map(String::as_str)
                .unwrap_or("presage-execution-join"),
        );
        return ExitCode::from(2);
    }
    let result = (|| {
        let max_new = parse_positive(args.get(4), "MAX_NEW")?;
        let top_k = parse_positive(args.get(5), "TOP_K")?;
        let layers = parse_positive(args.get(6), "LAYERS")?;
        let experts = parse_positive(args.get(7), "EXPERTS")?;
        let source = args.get(8).map(String::as_str).unwrap_or("unknown");
        inspect(JoinConfig {
            routing_path: &args[1],
            spec_path: &args[2],
            stdout_path: &args[3],
            max_new,
            top_k,
            layer_count: layers,
            expert_count: experts,
            default_source: source,
        })
        .map_err(|error| error.to_string())
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("execution join failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{build_windows, read_prompt_and_output};
    use presage_trace_format::{SpecRound, SpecTraceReader};
    use std::io::{self, Cursor};

    #[test]
    fn joins_a_native_initial_window_and_truncated_final_round() {
        let rounds = SpecTraceReader::new(Cursor::new(
            "2 1 0 10.0 0.9\n2 1 0 11.0 0.8\n2 0 0 12.0 0.7\n",
        ))
        .collect::<io::Result<Vec<_>>>()
        .unwrap();
        let windows =
            build_windows(&[1, 2, 3], &[10, 11, 12, 13, 14, 15], &rounds, 6, "mtp").unwrap();
        assert_eq!(windows[0].start_position, 2);
        assert_eq!(windows[0].input_token_ids, [Some(3)]);
        assert_eq!(windows[1].start_position, 3);
        assert_eq!(windows[1].input_token_ids, [Some(10), Some(11)]);
        assert_eq!(windows[2].start_position, 5);
        assert_eq!(windows[2].input_token_ids, [Some(12), Some(13)]);
        assert_eq!(windows[3].start_position, 7);
        assert_eq!(windows[3].input_token_ids, [Some(14), None]);
        assert_eq!(
            windows[3].token_id_status,
            ["committed_context", "draft_id_unobserved"]
        );
        assert_eq!(windows[3].committed_token_ids, [15]);
    }

    #[test]
    fn leaves_rejected_draft_ids_unknown() {
        let round = SpecRound {
            window_width: 3,
            accepted_prefix: 1,
            suffix_source: false,
            elapsed_ms: 4.0,
            draft_probabilities: vec![0.8, 0.4],
        };
        let windows = build_windows(&[1], &[10, 11, 12], &[round], 3, "mtp").unwrap();
        assert_eq!(windows[1].input_token_ids, [Some(10), Some(11), None]);
        assert_eq!(windows[1].token_id_status[2], "draft_id_unobserved");
    }

    #[test]
    fn reads_prompt_and_output_token_ids_from_direct_cli_stdout() {
        let stdout = "prompt  : 2 3 4\noutput  : 8 9\nprefill 3 tokens in 1 chunk\n";
        let (prompt, output) = read_prompt_and_output(Cursor::new(stdout)).unwrap();
        assert_eq!(prompt, [2, 3, 4]);
        assert_eq!(output, [8, 9]);
    }

    #[test]
    fn rejects_uncovered_output_or_wrong_max_new() {
        let rounds = SpecTraceReader::new(Cursor::new("2 0 0 1.0 0.5\n"))
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert!(build_windows(&[1], &[], &[], 0, "mtp").is_err());
        assert!(build_windows(&[1], &[2, 3], &[], 2, "mtp").is_err());
        assert!(build_windows(&[1], &[2, 3, 4], &rounds, 3, "mtp").is_err());
    }
}
