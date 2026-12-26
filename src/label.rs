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
use crate::train::{event_slot, map_slot, merge_mask};

const HANCHAN_KYOKU_FIRST: i8 = 0;
const SEATS: usize = 4;
const TOP_K: usize = 8;
const RECORD_BYTES: usize = 32;
const LABEL_MAGIC: &[u8; 8] = b"J4CLBL01";
const PLANES: usize = 1012;
const TILES: usize = 34;
const SLOTS: usize = 46;
const OUR_SLOTS: usize = 43;

#[derive(Default)]
pub struct LabelReport {
    pub shard: String,
    pub hanchan: u64,
    pub decisions: u64,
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
    pub threads: usize,
    pub skipped: u64,
    pub fallback_slots: u64,
    pub empty_records: u64,
}

impl LabelReport {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"shard\": \"{}\",\n",
                "  \"simd\": \"{}\",\n",
                "  \"threads\": {},\n",
                "  \"hanchan\": {},\n",
                "  \"decisions\": {},\n",
                "  \"written\": {},\n",
                "  \"skipped_hanchan\": {},\n",
                "  \"replay_failures\": {},\n",
                "  \"parse_failures\": {},\n",
                "  \"batches\": {},\n",
                "  \"bytes_per_record\": {},\n",
                "  \"bytes_written\": {},\n",
                "  \"encode_seconds\": {:.3},\n",
                "  \"infer_seconds\": {:.3},\n",
                "  \"wall_seconds\": {:.3},\n",
                "  \"states_per_second\": {:.2},\n",
                "  \"avg_legal_kept\": {:.3},\n",
                "  \"fallback_slots\": {},\n",
                "  \"empty_records\": {}\n",
                "}}"
            ),
            self.shard,
            self.simd,
            self.threads,
            self.hanchan,
            self.decisions,
            self.written,
            self.skipped,
            self.replay_failures,
            self.parse_failures,
            self.batches,
            RECORD_BYTES,
            self.bytes_written,
            self.encode_seconds,
            self.infer_seconds,
            self.wall_seconds,
            self.states_per_second,
            self.avg_legal_kept,
            self.fallback_slots,
            self.empty_records
        )
    }
}

struct LabelStats {
    encode_nanos: AtomicU64,
    infer_nanos: AtomicU64,
    encoded: AtomicU64,
    batches: AtomicU64,
    kept_sum: AtomicU64,
    fallback_slots: AtomicU64,
    empty_records: AtomicU64,
}

impl LabelStats {
    fn new() -> Self {
        Self {
            encode_nanos: AtomicU64::new(0),
            infer_nanos: AtomicU64::new(0),
            encoded: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            fallback_slots: AtomicU64::new(0),
            empty_records: AtomicU64::new(0),
            kept_sum: AtomicU64::new(0),
        }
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
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent <= 0 {
        return sign as u16;
    }
    if exponent >= 0x1f {
        return (sign | 0x7c00) as u16;
    }
    (sign | ((exponent as u32) << 10) | (mantissa >> 13)) as u16
}

struct GameOutcome {
    records: Vec<u8>,
    decisions: u64,
    kept: u64,
}

fn label_game(
    events: &[Event],
    teacher: &MortalFast,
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
    let mut records = Vec::new();
    let mut kept_total = 0u64;

    for event in events {
        if let Some(actor) = event.actor() {
            let compact_mask = seats[usize::from(actor)].encode_obs_compact(false).2;
            let merged = merge_mask(compact_mask.as_slice().unwrap_or(&[]));
            if !merged.iter().any(|value| *value > 0.0) {
                for seat in seats.iter_mut() {
                    seat.update_with_keep_cans(event, true)?;
                }
                continue;
            }
            let Some(action_slot) = event_slot(event) else {
                for seat in seats.iter_mut() {
                    seat.update_with_keep_cans(event, true)?;
                }
                continue;
            };
            if merged[action_slot] <= 0.0 {
                for seat in seats.iter_mut() {
                    seat.update_with_keep_cans(event, true)?;
                }
                continue;
            }
            let started = Instant::now();
            let (planes, mask) = seats[usize::from(actor)].encode_obs(4, false);
            stats
                .encode_nanos
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            ensure!(
                planes.len() == PLANES * TILES,
                "unexpected plane count {}",
                planes.len()
            );
            ensure!(mask.len() == SLOTS, "unexpected mask length {}", mask.len());
            let mut mask_values = [0.0f32; SLOTS];
            for (slot, legal) in mask_values.iter_mut().enumerate() {
                *legal = if mask[slot] { 1.0 } else { 0.0 };
            }
            let mut legal: Vec<usize> = Vec::with_capacity(OUR_SLOTS);
            for slot in 0..OUR_SLOTS {
                if merged[slot] > 0.0 {
                    legal.push(slot);
                }
            }
            pending.push(PendingState {
                planes: planes
                    .as_slice()
                    .ok_or_else(|| anyhow!("plane array is not contiguous"))?
                    .to_vec(),
                mask: mask_values,
                legal,
            });
            if pending.len() >= chunk {
                kept_total += flush(&mut pending, &mut records, teacher, stats)?;
            }
        }
        for seat in seats.iter_mut() {
            seat.update_with_keep_cans(event, true)?;
        }
    }
    kept_total += flush(&mut pending, &mut records, teacher, stats)?;
    Ok(GameOutcome {
        records,
        decisions: kept_total,
        kept: kept_total,
    })
}

struct PendingState {
    planes: Vec<f32>,
    mask: [f32; SLOTS],
    legal: Vec<usize>,
}

fn flush(
    pending: &mut Vec<PendingState>,
    records: &mut Vec<u8>,
    teacher: &MortalFast,
    stats: &LabelStats,
) -> Result<u64> {
    if pending.is_empty() {
        return Ok(0);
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
    stats
        .infer_nanos
        .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    stats.batches.fetch_add(1, Ordering::Relaxed);

    let mut kept_count = 0u64;
    for (index, item) in pending.iter().enumerate() {
        let row = &q[index * SLOTS..(index + 1) * SLOTS];
        let mut folded = [f32::NEG_INFINITY; OUR_SLOTS];
        for slot in 0..SLOTS {
            if item.mask[slot] <= 0.0 {
                continue;
            }
            let Some(target) = map_slot(slot) else {
                continue;
            };
            if target >= OUR_SLOTS {
                continue;
            }
            if row[slot].total_cmp(&folded[target]).is_gt() {
                folded[target] = row[slot];
            }
        }
        let best_finite = folded
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let fallback = if best_finite.is_finite() {
            best_finite - 1.0
        } else {
            -128.0
        };
        let mut pairs: Vec<(f32, u8)> = item
            .legal
            .iter()
            .map(|slot| {
                let value = folded[*slot];
                if value.is_finite() {
                    (value, *slot as u8)
                } else {
                    stats.fallback_slots.fetch_add(1, Ordering::Relaxed);
                    (fallback, *slot as u8)
                }
            })
            .collect();
        pairs.sort_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(left.1.cmp(&right.1))
        });
        let kept = pairs.len().min(TOP_K);
        if kept == 0 {
            stats.empty_records.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        stats.kept_sum.fetch_add(kept as u64, Ordering::Relaxed);
        let best = pairs[0].0;
        records.extend_from_slice(&0u32.to_le_bytes());
        for slot_index in 0..TOP_K {
            records.push(if slot_index < kept {
                pairs[slot_index].1
            } else {
                0xff
            });
        }
        for slot_index in 0..TOP_K {
            let logit = if slot_index < kept {
                pairs[slot_index].0
            } else {
                f32::NEG_INFINITY
            };
            records.extend_from_slice(&to_half_bits(logit).to_le_bytes());
        }
        records.extend_from_slice(&to_half_bits(best).to_le_bytes());
        records.extend_from_slice(&[0u8, 0u8]);
        kept_count += 1;
    }
    stats
        .encoded
        .fetch_add(kept_count, Ordering::Relaxed);
    pending.clear();
    Ok(kept_count)
}

pub struct LabelOptions {
    pub chunk: usize,
    pub max_states: u64,
    pub threads: usize,
    pub max_hanchan: u64,
    pub start_hanchan: u64,
    pub ordinal_base: u64,
}

impl Default for LabelOptions {
    fn default() -> Self {
        Self {
            chunk: 64,
            max_states: 0,
            threads: 4,
            max_hanchan: 0,
            start_hanchan: 0,
            ordinal_base: 0,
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
        threads: options.threads,
        ..LabelReport::default()
    };

    let file = File::open(shard).with_context(|| format!("open {}", shard.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).context("parquet footer")?;
    let rows = builder.metadata().row_group(0).num_rows().clamp(1, 32) as usize;
    let reader = builder
        .with_batch_size(rows)
        .build()
        .context("record batch reader")?;

    let mut writer = BufWriter::new(
        File::create(out).with_context(|| format!("create {}", out.display()))?,
    );
    writer.write_all(LABEL_MAGIC)?;
    writer.write_all(&(RECORD_BYTES as u32).to_le_bytes())?;
    writer.write_all(&(TOP_K as u32).to_le_bytes())?;
    writer.write_all(&[0u8; 8])?;

    let stats = LabelStats::new();
    let wall = Instant::now();
    let mut last_progress = Instant::now();
    let mut stop = false;

    for batch in reader {
        if stop {
            break;
        }
        if options.max_hanchan != 0 && report.hanchan >= options.max_hanchan {
            break;
        }
        let batch = batch.context("read batch")?;
        if last_progress.elapsed().as_secs() >= 30 {
            last_progress = Instant::now();
            let elapsed = wall.elapsed().as_secs_f64().max(1e-9);
            eprintln!(
                "progress hanchan={} decisions={} written={} states_per_second={:.1} elapsed={:.0}s",
                report.hanchan,
                report.decisions,
                report.written,
                report.written as f64 / elapsed,
                elapsed
            );
        }
        let kyoku = batch.column(column(&batch, "kyoku_first")?).as_ref();
        let events_column = batch.column(column(&batch, "events")?).as_ref();

        let mut games: Vec<Vec<Event>> = Vec::new();
        for row in 0..batch.num_rows() {
            if int8_at(kyoku, row)? != HANCHAN_KYOKU_FIRST {
                continue;
            }
            if report.skipped < options.start_hanchan {
                report.skipped += 1;
                continue;
            }
            let payload = string_at(events_column, row)?;
            let mut parsed = Vec::new();
            let mut bad = false;
            for line in payload.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Event>(trimmed) {
                    Ok(event) => parsed.push(event),
                    Err(_) => {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                report.parse_failures += 1;
                continue;
            }
            games.push(parsed);
        }
        if games.is_empty() {
            continue;
        }

        let outcomes: Vec<Result<GameOutcome>> = games
            .par_iter()
            .map(|events| label_game(events, &teacher, options.chunk, &stats))
            .collect();

        let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            match outcome {
                Ok(value) => {
                    report.hanchan += 1;
                    chunks.push(value.records);
                }
                Err(_) => report.replay_failures += 1,
            }
        }

        for mut bytes in chunks {
            let records = bytes.len() / RECORD_BYTES;
            if records == 0 {
                continue;
            }
            if options.max_states != 0 && report.written >= options.max_states {
                stop = true;
                break;
            }
            for index in 0..records {
                let base = index * RECORD_BYTES;
                let ordinal = (options.ordinal_base + report.written + index as u64) as u32;
                bytes[base..base + 4].copy_from_slice(&ordinal.to_le_bytes());
            }
            writer.write_all(&bytes)?;
            report.written += records as u64;
        }
        if options.max_hanchan != 0 && report.hanchan >= options.max_hanchan {
            stop = true;
        }
    }

    writer.flush()?;
    drop(writer);
    report.bytes_written = std::fs::metadata(out).map(|meta| meta.len()).unwrap_or(0);
    report.decisions = stats.encoded.load(Ordering::Relaxed);
    report.wall_seconds = wall.elapsed().as_secs_f64();
    report.encode_seconds = stats.encode_nanos.load(Ordering::Relaxed) as f64 / 1e9;
    report.infer_seconds = stats.infer_nanos.load(Ordering::Relaxed) as f64 / 1e9;
    report.batches = stats.batches.load(Ordering::Relaxed);
    report.fallback_slots = stats.fallback_slots.load(Ordering::Relaxed);
    report.empty_records = stats.empty_records.load(Ordering::Relaxed);
    report.avg_legal_kept = if report.written == 0 {
        0.0
    } else {
        stats.kept_sum.load(Ordering::Relaxed) as f32 / report.written as f32
    };
    report.states_per_second = if report.wall_seconds > 0.0 {
        report.written as f64 / report.wall_seconds
    } else {
        0.0
    };
    Ok(report)
}
