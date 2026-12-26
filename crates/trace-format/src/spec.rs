use std::io::{self, BufRead};

/// A round from the direct-generation `STRATA_SPEC_TRACE` format.
///
/// The source record contains `T a sfx ms p1 ...`: verify-window width,
/// accepted-prefix length, suffix-source flag, elapsed milliseconds, and the
/// draft-probability values recorded for that build/configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecRound {
    pub window_width: u8,
    pub accepted_prefix: u8,
    pub suffix_source: bool,
    pub elapsed_ms: f64,
    pub draft_probabilities: Vec<f32>,
}

/// Streaming reader for the direct-generation form of `STRATA_SPEC_TRACE`.
///
/// This intentionally does not parse the separate service form, whose lines
/// start with `R` and have a different, richer layout.
pub struct SpecTraceReader<R> {
    lines: io::Lines<R>,
    line_number: usize,
    failed: bool,
}

impl<R: BufRead> SpecTraceReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            lines: reader.lines(),
            line_number: 0,
            failed: false,
        }
    }
}

impl<R: BufRead> Iterator for SpecTraceReader<R> {
    type Item = io::Result<SpecRound>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let line = match self.lines.next()? {
            Ok(line) => line,
            Err(error) => {
                self.failed = true;
                return Some(Err(error));
            }
        };
        self.line_number += 1;

        match parse_line(&line, self.line_number) {
            Ok(round) => Some(Ok(round)),
            Err(error) => {
                self.failed = true;
                Some(Err(error))
            }
        }
    }
}

fn invalid_data(line_number: usize, message: impl AsRef<str>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("spec trace line {line_number}: {}", message.as_ref()),
    )
}

fn parse_number<T: std::str::FromStr>(
    value: Option<&str>,
    line_number: usize,
    field: &str,
) -> io::Result<T> {
    value
        .ok_or_else(|| invalid_data(line_number, format!("missing {field}")))?
        .parse()
        .map_err(|_| invalid_data(line_number, format!("invalid {field}")))
}

fn parse_line(line: &str, line_number: usize) -> io::Result<SpecRound> {
    let mut fields = line.split_whitespace();
    let window_width = parse_number::<u8>(fields.next(), line_number, "window width")?;
    let accepted_prefix = parse_number::<u8>(fields.next(), line_number, "accepted-prefix length")?;
    let suffix = parse_number::<u8>(fields.next(), line_number, "suffix-source flag")?;
    let elapsed_ms = parse_number::<f64>(fields.next(), line_number, "elapsed milliseconds")?;
    if !(1..=8).contains(&window_width) {
        return Err(invalid_data(
            line_number,
            format!("window width {window_width} is outside 1..=8"),
        ));
    }
    if accepted_prefix >= window_width {
        return Err(invalid_data(
            line_number,
            format!(
                "accepted-prefix length {accepted_prefix} must be less than window width {window_width}"
            ),
        ));
    }
    if suffix > 1 {
        return Err(invalid_data(
            line_number,
            format!("suffix-source flag {suffix} is not 0 or 1"),
        ));
    }
    if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
        return Err(invalid_data(
            line_number,
            "elapsed milliseconds must be finite and non-negative",
        ));
    }

    let mut draft_probabilities = Vec::new();
    for (index, field) in fields.enumerate() {
        let probability = field.parse::<f32>().map_err(|_| {
            invalid_data(
                line_number,
                format!("invalid draft probability at index {index}"),
            )
        })?;
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(invalid_data(
                line_number,
                format!("draft probability at index {index} is outside 0..=1"),
            ));
        }
        draft_probabilities.push(probability);
    }
    if draft_probabilities.is_empty() {
        return Err(invalid_data(
            line_number,
            "at least one draft probability is required",
        ));
    }

    Ok(SpecRound {
        window_width,
        accepted_prefix,
        suffix_source: suffix == 1,
        elapsed_ms,
        draft_probabilities,
    })
}

#[cfg(test)]
mod tests {
    use super::SpecTraceReader;
    use std::io::{self, Cursor};

    #[test]
    fn reads_direct_generation_rounds() {
        let input = "2 1 0 41.516 0.9308 0.0 0.0\n3 2 1 8.250 0.5 0.75\n";
        let rounds = SpecTraceReader::new(Cursor::new(input))
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(rounds.len(), 2);
        assert_eq!(rounds[0].window_width, 2);
        assert_eq!(rounds[0].accepted_prefix, 1);
        assert!(!rounds[0].suffix_source);
        assert_eq!(rounds[0].draft_probabilities, [0.9308, 0.0, 0.0]);
        assert_eq!(rounds[1].accepted_prefix, 2);
        assert!(rounds[1].suffix_source);
    }

    #[test]
    fn rejects_invalid_or_service_format_lines() {
        for input in [
            "R 20 2 1 0 10.0 0 0 | 0.9 | 12 13 | | 12 13\n",
            "0 0 0 1.0 0.5\n",
            "2 3 0 1.0 0.5\n",
            "2 2 0 1.0 0.5\n",
            "2 0 2 1.0 0.5\n",
            "2 0 0 NaN 0.5\n",
            "2 0 0 1.0 1.5\n",
            "2 0 0 1.0\n",
        ] {
            let error = SpecTraceReader::new(Cursor::new(input))
                .next()
                .unwrap()
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        }
    }
}
