use std::io::{self, Read};

const MAX_TOKENS_PER_BATCH: usize = 131_072;
const MAX_BATCH_BYTES: usize = 64 * 1024 * 1024;

/// One batch from Strata's existing `STRATA_DBG_FEAT` prompt-path hook.
///
/// Weights and optional hidden features remain in their recorded BF16 bit form.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillBatch {
    pub layer: u32,
    pub start_position: u32,
    pub token_count: usize,
    pub expert_ids: Vec<u16>,
    pub weights_bf16: Vec<u16>,
    pub router_input_bf16: Option<Vec<u16>>,
}

/// Streaming reader for the legacy `STRATA_DBG_FEAT` prompt-path dump.
///
/// The dump's header does not include model geometry, so top-k and hidden size
/// are supplied by the caller. Header fields are little-endian i32 values:
/// layer, starting position, token count, and a bit field whose bit 0 indicates
/// that router-input hidden features follow the routing arrays.
pub struct PrefillReader<R> {
    inner: R,
    top_k: usize,
    hidden_size: usize,
    record_index: usize,
    failed: bool,
}

impl<R: Read> PrefillReader<R> {
    pub fn new(inner: R, top_k: usize, hidden_size: usize) -> io::Result<Self> {
        if !(1..=64).contains(&top_k) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "top-k must be between 1 and 64",
            ));
        }
        if !(1..=65_536).contains(&hidden_size) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "hidden size must be between 1 and 65536",
            ));
        }
        Ok(Self {
            inner,
            top_k,
            hidden_size,
            record_index: 0,
            failed: false,
        })
    }
}

impl<R: Read> Iterator for PrefillReader<R> {
    type Item = io::Result<PrefillBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }

        match read_batch(
            &mut self.inner,
            self.record_index,
            self.top_k,
            self.hidden_size,
        ) {
            Ok(Some(batch)) => {
                self.record_index += 1;
                Some(Ok(batch))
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
        format!("prefill batch {record_index}: {}", message.as_ref()),
    )
}

fn read_header<R: Read>(
    reader: &mut R,
    header: &mut [u8; 16],
    record_index: usize,
) -> io::Result<bool> {
    let mut filled = 0;
    while filled < header.len() {
        match reader.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => {
                return Err(invalid_data(record_index, "truncated 16-byte header"));
            }
            Ok(count) => filled += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

fn read_u16_values<R: Read>(
    reader: &mut R,
    count: usize,
    record_index: usize,
    payload_name: &str,
) -> io::Result<Vec<u16>> {
    let byte_count = count
        .checked_mul(2)
        .ok_or_else(|| invalid_data(record_index, format!("{payload_name} size overflow")))?;
    let mut bytes = vec![0_u8; byte_count];
    reader.read_exact(&mut bytes).map_err(|error| {
        invalid_data(record_index, format!("truncated {payload_name}: {error}"))
    })?;

    Ok(bytes
        .chunks(2)
        .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
        .collect())
}

fn read_batch<R: Read>(
    reader: &mut R,
    record_index: usize,
    top_k: usize,
    hidden_size: usize,
) -> io::Result<Option<PrefillBatch>> {
    let mut header = [0_u8; 16];
    if !read_header(reader, &mut header, record_index)? {
        return Ok(None);
    }
    let layer = i32::from_le_bytes(header[0..4].try_into().expect("fixed header slice"));
    let position = i32::from_le_bytes(header[4..8].try_into().expect("fixed header slice"));
    let token_count = i32::from_le_bytes(header[8..12].try_into().expect("fixed header slice"));
    let flags = i32::from_le_bytes(header[12..16].try_into().expect("fixed header slice"));
    if layer < 0 || position < 0 {
        return Err(invalid_data(
            record_index,
            format!("negative layer or starting position ({layer}, {position})"),
        ));
    }
    if token_count <= 0 || token_count as usize > MAX_TOKENS_PER_BATCH {
        return Err(invalid_data(
            record_index,
            format!("token count {token_count} is outside 1..={MAX_TOKENS_PER_BATCH}"),
        ));
    }
    if flags & !1 != 0 {
        return Err(invalid_data(
            record_index,
            format!("unknown feature flags {flags:#x}"),
        ));
    }

    let rows = token_count as usize;
    let route_values = rows
        .checked_mul(top_k)
        .ok_or_else(|| invalid_data(record_index, "route array size overflow"))?;
    let route_bytes = route_values
        .checked_mul(4)
        .ok_or_else(|| invalid_data(record_index, "route payload size overflow"))?;
    let feature_values = if flags & 1 != 0 {
        rows.checked_mul(hidden_size)
            .ok_or_else(|| invalid_data(record_index, "hidden feature size overflow"))?
    } else {
        0
    };
    let feature_bytes = feature_values
        .checked_mul(2)
        .ok_or_else(|| invalid_data(record_index, "hidden feature payload size overflow"))?;
    let payload_bytes = route_bytes
        .checked_add(feature_bytes)
        .ok_or_else(|| invalid_data(record_index, "batch payload size overflow"))?;
    if payload_bytes > MAX_BATCH_BYTES {
        return Err(invalid_data(
            record_index,
            format!("payload is {payload_bytes} bytes; maximum is {MAX_BATCH_BYTES} bytes"),
        ));
    }
    let expert_ids = read_u16_values(reader, route_values, record_index, "expert IDs")?;
    let weights_bf16 = read_u16_values(reader, route_values, record_index, "BF16 weights")?;
    let router_input_bf16 = if flags & 1 != 0 {
        Some(read_u16_values(
            reader,
            feature_values,
            record_index,
            "router-input features",
        )?)
    } else {
        None
    };

    Ok(Some(PrefillBatch {
        layer: layer as u32,
        start_position: position as u32,
        token_count: rows,
        expert_ids,
        weights_bf16,
        router_input_bf16,
    }))
}

#[cfg(test)]
mod tests {
    use super::PrefillReader;
    use std::io::{self, Cursor};

    fn batch(layer: i32, position: i32, rows: i32, flags: i32, values: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in [layer, position, rows, flags] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn reads_routing_and_optional_router_features() {
        // Two rows, top-k 2, hidden size 2: ids, weights, then router inputs.
        let bytes = batch(
            3,
            10,
            2,
            1,
            &[1, 7, 2, 8, 0x3e80, 0x3f00, 0x3d00, 0x3f40, 10, 11, 12, 13],
        );
        let mut reader = PrefillReader::new(Cursor::new(bytes), 2, 2).unwrap();
        let got = reader.next().unwrap().unwrap();
        assert_eq!(got.layer, 3);
        assert_eq!(got.start_position, 10);
        assert_eq!(got.token_count, 2);
        assert_eq!(got.expert_ids, [1, 7, 2, 8]);
        assert_eq!(got.weights_bf16, [0x3e80, 0x3f00, 0x3d00, 0x3f40]);
        assert_eq!(got.router_input_bf16, Some(vec![10, 11, 12, 13]));
        assert!(reader.next().is_none());
    }

    #[test]
    fn reads_batches_without_optional_features() {
        let bytes = batch(0, 0, 1, 0, &[5, 0x3f80]);
        let got = PrefillReader::new(Cursor::new(bytes), 1, 2048)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(got.expert_ids, [5]);
        assert_eq!(got.weights_bf16, [0x3f80]);
        assert_eq!(got.router_input_bf16, None);
    }

    #[test]
    fn rejects_truncated_and_unknown_layouts() {
        let error = PrefillReader::new(Cursor::new(vec![1, 2, 3]), 8, 2048)
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        assert!(
            PrefillReader::new(Cursor::new(batch(0, 0, 1, 2, &[])), 8, 2048)
                .unwrap()
                .next()
                .unwrap()
                .is_err()
        );
        assert!(
            PrefillReader::new(Cursor::new(batch(-1, 0, 1, 0, &[])), 8, 2048)
                .unwrap()
                .next()
                .unwrap()
                .is_err()
        );
    }

    #[test]
    fn rejects_oversized_payload_before_reading_it() {
        let error = PrefillReader::new(Cursor::new(batch(0, 0, 8192, 1, &[])), 8, 4096)
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("maximum is"));
    }
}
