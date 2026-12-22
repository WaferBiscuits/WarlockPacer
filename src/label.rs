// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use arrow_array::{Array, RecordBatch};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use riichi::mjai::Event;
use riichi::state::PlayerState;

use crate::mortal_fast::MortalFast;

const HANCHAN_KYOKU_FIRST: i8 = 0;
const SEATS: usize = 4;
const TOP_K: usize = 8;
const RECORD_BYTES: usize = 32;
const LABEL_MAGIC: &[u8; 8] = b"J4CLBL01";
const PLANES: usize = 1012;
const TILES: usize = 34;
const SLOTS: usize = 46;

struct PendingState {
    planes: Vec<f32>,
    mask: [f32; SLOTS],
    ordinal: u32,
}

#[derive(Default)]
pub struct LabelReport {
    pub shard: String,
    pub hanchan: u64,
    pub decisions: u64,
    pub encoded: u64,
    pub written: u64,
    pub replay_failures: u64,
    pub parse_failures: u64,
    pub encode_seconds: f64,
    pub infer_seconds: f64,
    pub wall_seconds: f64,
    pub states_per_second: f64,
    pub bytes_written: u64,
    pub simd: String,
    pub batches: u64,
    pub avg_legal_kept: f32,
}

impl LabelReport {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"shard\": \"{}\",\n",
                "  \"simd\": \"{}\",\n",
                "  \"hanchan\": {},\n",
                "  \"decisions\": {},\n",
                "  \"encoded\": {},\n",
                "  \"written\": {},\n",
                "  \"replay_failures\": {},\n",
                "  \"parse_failures\": {},\n",
                "  \"batches\": {},\n",
                "  \"bytes_per_record\": {},\n",
                "  \"bytes_written\": {},\n",
                "  \"encode_seconds\": {:.3},\n",
                "  \"infer_seconds\": {:.3},\n",
                "  \"wall_seconds\": {:.3},\n",
                "  \"states_per_second\": {:.2},\n",
                "  \"avg_legal_kept\": {:.3}\n",
                "}}"
            ),
            self.shard,
            self.simd,
            self.hanchan,
            self.decisions,
            self.encoded,
            self.written,
            self.replay_failures,
            self.parse_failures,
            self.batches,
            RECORD_BYTES,
            self.bytes_written,
            self.encode_seconds,
            self.infer_seconds,
            self.wall_seconds,
            self.states_per_second,
            self.avg_legal_kept
        )
    }
}

fn column(batch: &RecordBatch, name: &str) -> Result<usize> {
    batch
        .schema()
        .index_of(name)
        .with_context(|| format!("missing column {name}"))
}

fn string_at(array: &dyn Array, row: usize) -> Result<&str> {
    if let Some(values) = array.as_any().downcast_ref::<arrow_array::StringArray>() {
        return Ok(values.value(row));
    }
    if let Some(values) = array.as_any().downcast_ref::<arrow_array::LargeStringArray>() {
        return Ok(values.value(row));
    }
    if let Some(values) = array.as_any().downcast_ref::<arrow_array::StringViewArray>() {
        return Ok(values.value(row));
    }
    Err(anyhow!("not a string column"))
}

fn int8_at(array: &dyn Array, row: usize) -> Result<i8> {
    array
        .as_any()
        .downcast_ref::<arrow_array::Int8Array>()
        .map(|values| values.value(row))
        .ok_or_else(|| anyhow!("kyoku_first is not int8"))
}

fn to_half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exp <= 0 {
        return sign as u16;
    }
    if exp >= 0x1f {
        return (sign | 0x7c00) as u16;
    }
    let half_mantissa = mantissa >> 13;
    (sign | ((exp as u32) << 10) | half_mantissa) as u16
}

struct GameOutcome {
    records: Vec<u8>,
    decisions: u64,
}

fn label_game(
    events: &[Event],
    teacher: &MortalFast,
    start_ordinal: u32,
    chunk: usize,
    stats: &LabelStats,
) -> Result<GameOutcome> {
    let mut seats: [PlayerState; SEATS] = [
        PlayerState::new(0),
        PlayerState::new(1),
        PlayerState::new(2),
        PlayerState::new(3),
    ];
    let mut pending: Vec<PendingState> = Vec::with_capacity(chunk);
    let mut records: Vec<u8> = Vec::new();
    let mut ordinal = start_ordinal;
    let mut decisions = 0u64;

    let flush = |pending: &mut Vec<PendingState>,
                 records: &mut Vec<u8>,
                 stats: &LabelStats|
     -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let count = pending.len();
        let mut planes = Vec::with_capacity(count * PLANES * TILES);
        let mut masks = Vec::with_capacity(count * SLOTS);
        for item in pending.iter() {
            planes.extend_from_slice(&item.planes);
            masks.extend_from_slice(&item.mask);
        }
        let started = Instant::now();
        let q = teacher.q_values(&planes, &masks, count)?;
        stats.infer_nanos.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stats.batches.fetch_add(1, Ordering::Relaxed);

        for (index, item) in pending.iter().enumerate() {
            let q_row = &q[index * SLOTS..(index + 1) * SLOTS];
            let mut pairs: Vec<(f32, u8)> = Vec::with_capacity(SLOTS);
            for slot in 0..SLOTS {
                if item.mask[slot] > 0.0 {
                    pairs.push((q_row[slot], slot as u8));
                }
            }
            if pairs.is_empty() {
                continue;
            }
            pairs.sort_by(|left, right| {
                right
                    .0
                    .partial_cmp(&left.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(left.1.cmp(&right.1))
            });
            let kept = pairs.len().min(TOP_K);
            stats.record_topk(kept as u64);
            let value = pairs[0].0;

            records.extend_from_slice(&item.ordinal.to_le_bytes());
            for index in 0..TOP_K {
                let slot = if index < kept { pairs[index].1 } else { 0xff };
                records.push(slot);
            }
            for index in 0..TOP_K {
                let logit = if index < kept { pairs[index].0 } else { f32::NEG_INFINITY };
                records.extend_from_slice(&to_half_bits(logit).to_le_bytes());
            }
            records.extend_from_slice(&to_half_bits(value).to_le_bytes());
            records.extend_from_slice(&[0u8, 0u8]);
        }
        stats.encoded.fetch_add(count as u64, Ordering::Relaxed);
        pending.clear();
        Ok(())
    };

    for event in events {
        if let Some(actor) = event.actor() {
            let started = Instant::now();
            let (planes, mask) = seats[actor as usize].encode_obs(4, false);
            stats.encode_nanos.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            ensure!(
                planes.len() == PLANES * TILES,
                "unexpected plane count {}",
                planes.len()
            );
            ensure!(mask.len() == SLOTS, "unexpected mask length {}", mask.len());
            let mut mask_values = [0.0f32; SLOTS];
            for slot in 0..SLOTS {
                mask_values[slot] = if mask[slot] { 1.0 } else { 0.0 };
            }
            let (planes_vec, planes_offset) = planes.into_raw_vec_and_offset();
            ensure!(
                planes_offset.unwrap_or(0) == 0,
                "encoder returned an offset plane buffer"
            );
            pending.push(PendingState {
                planes: planes_vec,
                mask: mask_values,
                ordinal,
            });
            ordinal += 1;
            decisions += 1;
            if pending.len() >= chunk {
                flush(&mut pending, &mut records, stats)?;
            }
        }
        for seat in seats.iter_mut() {
            seat.update_with_keep_cans(event, true)?;
        }
    }
    flush(&mut pending, &mut records, stats)?;
    Ok(GameOutcome { records, decisions })
}

struct LabelStats {
    encode_nanos: AtomicU64,
    infer_nanos: AtomicU64,
    encoded: AtomicU64,
    batches: AtomicU64,
    topk_sum: AtomicU64,
}

impl LabelStats {
    fn new() -> Self {
        Self {
            encode_nanos: AtomicU64::new(0),
            infer_nanos: AtomicU64::new(0),
            encoded: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            topk_sum: AtomicU64::new(0),
        }
    }

    fn record_topk(&self, kept: u64) {
        self.topk_sum.fetch_add(kept, Ordering::Relaxed);
    }
}

pub struct LabelOptions {
    pub chunk: usize,
    pub max_states: u64,
}

impl Default for LabelOptions {
    fn default() -> Self {
        Self {
            chunk: 64,
            max_states: 0,
        }
    }
}

pub fn run_label(
    shard: &Path,
    out: &Path,
    weights: &Path,
    options: &LabelOptions,
) -> Result<LabelReport> {
    let teacher = MortalFast::load(weights)?;
    let mut report = LabelReport {
        shard: shard.display().to_string(),
        simd: teacher.simd_name().to_string(),
        ..LabelReport::default()
    };

    let file = File::open(shard).with_context(|| format!("open {}", shard.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).context("parquet footer")?;
    let batch_rows = builder.metadata().row_group(0).num_rows().clamp(1, 32) as usize;
    let reader = builder
        .with_batch_size(batch_rows)
        .build()
        .context("record batch reader")?;

    let mut writer = BufWriter::new(File::create(out).with_context(|| format!("create {}", out.display()))?);
    writer.write_all(LABEL_MAGIC)?;
    writer.write_all(&(RECORD_BYTES as u32).to_le_bytes())?;
    writer.write_all(&(TOP_K as u32).to_le_bytes())?;
    writer.write_all(&[0u8; 8])?;

    let stats = LabelStats::new();
    let wall = Instant::now();
    let mut ordinal = 0u32;
    let mut stop = false;

    for batch in reader {
        let batch = batch.context("read batch")?;
        let kyoku_index = column(&batch, "kyoku_first")?;
        let events_index = column(&batch, "events")?;
        let kyoku = batch.column(kyoku_index).as_ref();
        let events_column = batch.column(events_index).as_ref();
        if stop {
            break;
        }

        let mut games: Vec<Vec<Event>> = Vec::new();
        let mut parsed_failures = 0u64;
        for row in 0..batch.num_rows() {
            if int8_at(kyoku, row)? != HANCHAN_KYOKU_FIRST {
                continue;
            }
            let payload = string_at(events_column, row)?;
            let mut events = Vec::new();
            let mut bad = false;
            for line in payload.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Event>(trimmed) {
                    Ok(event) => events.push(event),
                    Err(_) => {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                parsed_failures += 1;
                continue;
            }
            games.push(events);
        }
        report.parse_failures += parsed_failures;
        if games.is_empty() {
            continue;
        }

        let mut spans: Vec<u32> = Vec::with_capacity(games.len());
        for game in games.iter() {
            spans.push(ordinal);
            let decisions = game.iter().filter(|e| e.actor().is_some()).count() as u32;
            ordinal = ordinal.saturating_add(decisions);
        }

        let outcomes: Vec<Result<GameOutcome>> = games
            .par_iter()
            .zip(spans.par_iter())
            .map(|(events, start)| label_game(events, &teacher, *start, options.chunk, &stats))
            .collect();

        let mut chunks: Vec<(u32, Vec<u8>)> = Vec::with_capacity(outcomes.len());
        for (index, outcome) in outcomes.into_iter().enumerate() {
            match outcome {
                Ok(value) => {
                    report.hanchan += 1;
                    report.decisions += value.decisions;
                    chunks.push((spans[index], value.records));
                }
                Err(_) => report.replay_failures += 1,
            }
        }
        chunks.sort_by_key(|entry| entry.0);
        for (_, bytes) in chunks {
            if options.max_states != 0 && report.written >= options.max_states {
                stop = true;
                break;
            }
            let records = bytes.len() / RECORD_BYTES;
            let allowed = if options.max_states == 0 {
                records as u64
            } else {
                (options.max_states - report.written).min(records as u64)
            };
            let keep = (allowed as usize) * RECORD_BYTES;
            writer.write_all(&bytes[..keep])?;
            report.written += allowed;
            if allowed < records as u64 {
                stop = true;
                break;
            }
        }
    }

    writer.flush()?;
    drop(writer);
    report.bytes_written = std::fs::metadata(out).map(|meta| meta.len()).unwrap_or(0);
    report.wall_seconds = wall.elapsed().as_secs_f64();
    report.encode_seconds = stats.encode_nanos.load(Ordering::Relaxed) as f64 / 1e9;
    report.infer_seconds = stats.infer_nanos.load(Ordering::Relaxed) as f64 / 1e9;
    report.encoded = stats.encoded.load(Ordering::Relaxed);
    report.batches = stats.batches.load(Ordering::Relaxed);
    report.avg_legal_kept = if report.encoded == 0 {
        0.0
    } else {
        stats.topk_sum.load(Ordering::Relaxed) as f32 / report.encoded as f32
    };
    report.states_per_second = if report.wall_seconds > 0.0 {
        report.written as f64 / report.wall_seconds
    } else {
        0.0
    };
    Ok(report)
}
