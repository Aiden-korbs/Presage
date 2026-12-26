//! Reader for the legacy Strata `--dump-routing` binary format.
//!
//! A record contains a little-endian `i32` layer, an `i32` top-k count, that
//! many `i32` expert IDs, and that many `f32` weights. The format has no
//! explicit token index, execution phase, timing, router logits, or MTP
//! acceptance information.

use std::io::{self, Read};

const MAX_TOP_K: usize = 64;

mod prefill;
mod spec;

pub use prefill::{PrefillBatch, PrefillReader};
pub use spec::{SpecRound, SpecTraceReader};

#[derive(Debug, Clone, PartialEq)]
pub struct RoutingRecord {
    pub layer: u32,
    pub expert_ids: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Streams Strata routing records without loading an entire trace into memory.
pub struct RoutingReader<R> {
    inner: R,
    record_index: usize,
    failed: bool,
}

impl<R: Read> RoutingReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            record_index: 0,
            failed: false,
        }
    }
}

impl<R: Read> Iterator for RoutingReader<R> {
    type Item = io::Result<RoutingRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }

        match read_record(&mut self.inner, self.record_index) {
            Ok(Some(record)) => {
                self.record_index += 1;
                Some(Ok(record))
            }
            Ok(None) => None,
            Err(error) => {
                self.failed = true;
                Some(Err(error))
            }
        }
    }
}

fn invalid_data(record_index: usize, message: impl AsRef<str>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("record {record_index}: {}", message.as_ref()),
    )
}

fn read_header<R: Read>(
    reader: &mut R,
    header: &mut [u8],
    record_index: usize,
) -> io::Result<bool> {
    let mut filled = 0;
    while filled < header.len() {
        match reader.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => {
                return Err(invalid_data(
                    record_index,
                    format!("truncated {}-byte record header", header.len()),
                ));
            }
            Ok(count) => filled += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

fn read_record<R: Read>(reader: &mut R, record_index: usize) -> io::Result<Option<RoutingRecord>> {
    let mut header = [0_u8; 8];
    if !read_header(reader, &mut header, record_index)? {
        return Ok(None);
    }

    let layer = i32::from_le_bytes(header[0..4].try_into().expect("fixed header slice"));
    let top_k = i32::from_le_bytes(header[4..8].try_into().expect("fixed header slice"));
    if layer < 0 {
        return Err(invalid_data(
            record_index,
            format!("negative layer {layer}"),
        ));
    }
    if !(1..=MAX_TOP_K as i32).contains(&top_k) {
        return Err(invalid_data(
            record_index,
            format!("top-k {top_k} is outside 1..={MAX_TOP_K}"),
        ));
    }

    let count = top_k as usize;
    let mut id_bytes = vec![0_u8; count * 4];
    reader
        .read_exact(&mut id_bytes)
        .map_err(|error| invalid_data(record_index, format!("truncated expert IDs: {error}")))?;
    let mut weight_bytes = vec![0_u8; count * 4];
    reader
        .read_exact(&mut weight_bytes)
        .map_err(|error| invalid_data(record_index, format!("truncated weights: {error}")))?;

    let mut expert_ids = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    for index in 0..count {
        let id_at = index * 4;
        let id = i32::from_le_bytes(
            id_bytes[id_at..id_at + 4]
                .try_into()
                .expect("fixed expert ID slice"),
        );
        if id < 0 {
            return Err(invalid_data(
                record_index,
                format!("negative expert ID {id} at top-k index {index}"),
            ));
        }

        let weight_at = index * 4;
        let weight = f32::from_le_bytes(
            weight_bytes[weight_at..weight_at + 4]
                .try_into()
                .expect("fixed weight slice"),
        );
        if !weight.is_finite() {
            return Err(invalid_data(
                record_index,
                format!("non-finite weight at top-k index {index}"),
            ));
        }
        expert_ids.push(id as u32);
        weights.push(weight);
    }

    Ok(Some(RoutingRecord {
        layer: layer as u32,
        expert_ids,
        weights,
    }))
}

#[cfg(test)]
mod tests {
    use super::RoutingReader;
    use std::io::{self, Cursor};

    fn record(layer: i32, ids: &[i32], weights: &[f32]) -> Vec<u8> {
        assert_eq!(ids.len(), weights.len());
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&layer.to_le_bytes());
        bytes.extend_from_slice(&(ids.len() as i32).to_le_bytes());
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        for weight in weights {
            bytes.extend_from_slice(&weight.to_le_bytes());
        }
        bytes
    }

    fn collect(bytes: Vec<u8>) -> io::Result<Vec<super::RoutingRecord>> {
        RoutingReader::new(Cursor::new(bytes)).collect()
    }

    #[test]
    fn streams_multiple_records_in_order() {
        let mut bytes = record(0, &[3, 9], &[0.25, 0.75]);
        bytes.extend(record(1, &[2], &[0.0]));

        let records = collect(bytes).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].layer, 0);
        assert_eq!(records[0].expert_ids, [3, 9]);
        assert_eq!(records[0].weights, [0.25, 0.75]);
        assert_eq!(records[1].layer, 1);
        assert_eq!(records[1].expert_ids, [2]);
        assert_eq!(records[1].weights, [0.0]);
    }

    #[test]
    fn accepts_an_empty_trace() {
        assert!(collect(Vec::new()).unwrap().is_empty());
    }

    #[test]
    fn rejects_a_partial_header() {
        let error = collect(vec![0, 0, 0]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("truncated 8-byte record header"));
    }

    #[test]
    fn rejects_invalid_layer_and_top_k() {
        assert!(collect(record(-1, &[0], &[1.0])).is_err());
        assert!(collect(record(0, &[], &[])).is_err());
        assert!(collect(record(0, &[0; 65], &[1.0; 65])).is_err());
    }

    #[test]
    fn rejects_truncated_payload_and_invalid_values() {
        let mut truncated = record(0, &[1], &[0.5]);
        truncated.pop();
        assert!(collect(truncated).is_err());

        assert!(collect(record(0, &[-1], &[1.0])).is_err());
        assert!(collect(record(0, &[1], &[f32::NAN])).is_err());
    }
}
