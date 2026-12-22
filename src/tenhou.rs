// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use arrow_array::{Array, RecordBatch};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use riichi::mjai::Event;
use riichi::state::PlayerState;

const HANCHAN_KYOKU_FIRST: i8 = 0;
const SEATS: usize = 4;

#[derive(Default)]
pub struct ShardReport {
    pub path: String,
    pub row_groups: usize,
    pub rows_examined: u64,
    pub hanchan: u64,
    pub east_only_skipped: u64,
    pub hantei_states: u64,
    pub events_total: u64,
    pub replay_failures: u64,
    pub parse_failures: u64,
    pub missing_actor_events: u64,
    pub sources: BTreeMap<String, u64>,
    pub source_hanchan: BTreeMap<String, u64>,
    pub scanned_seconds: f64,
    pub replay_seconds: f64,
}

impl ShardReport {
    pub fn to_json(&self) -> String {
        let sources = self
            .sources
            .iter()
            .map(|(k, v)| format!("\"{k}\": {v}"))
            .collect::<Vec<_>>()
            .join(", ");
        let source_hanchan = self
            .source_hanchan
            .iter()
            .map(|(k, v)| format!("\"{k}\": {v}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            concat!(
                "{{\n",
                "  \"path\": \"{}\",\n",
                "  \"row_groups\": {},\n",
                "  \"rows_examined\": {},\n",
                "  \"hanchan\": {},\n",
                "  \"east_only_skipped\": {},\n",
                "  \"hantei_states\": {},\n",
                "  \"states_per_hanchan\": {:.2},\n",
                "  \"events_total\": {},\n",
                "  \"replay_failures\": {},\n",
                "  \"parse_failures\": {},\n",
                "  \"missing_actor_events\": {},\n",
                "  \"replay_rate\": {:.4},\n",
                "  \"sources\": {{{}}},\n",
                "  \"source_hanchan\": {{{}}},\n",
                "  \"scanned_seconds\": {:.3},\n",
                "  \"replay_seconds\": {:.3}\n",
                "}}"
            ),
            self.path,
            self.row_groups,
            self.rows_examined,
            self.hanchan,
            self.east_only_skipped,
            self.hantei_states,
            if self.hanchan == 0 {
                0.0
            } else {
                self.hantei_states as f64 / self.hanchan as f64
            },
            self.events_total,
            self.replay_failures,
            self.parse_failures,
            self.missing_actor_events,
            if self.hanchan == 0 {
                0.0
            } else {
                1.0 - self.replay_failures as f64 / self.hanchan as f64
            },
            sources,
            source_hanchan,
            self.scanned_seconds,
            self.replay_seconds
        )
    }
}

fn column_by_name<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    let index = batch
        .schema()
        .index_of(name)
        .with_context(|| format!("missing column {name}"))?;
    Ok(batch.column(index).as_ref())
}

fn string_value(array: &dyn Array, row: usize) -> Result<&str> {
    if let Some(values) = array.as_any().downcast_ref::<arrow_array::StringArray>() {
        ensure!(!values.is_null(row), "null string at row {row}");
        return Ok(values.value(row));
    }
    if let Some(values) = array.as_any().downcast_ref::<arrow_array::LargeStringArray>() {
        ensure!(!values.is_null(row), "null string at row {row}");
        return Ok(values.value(row));
    }
    if let Some(values) = array.as_any().downcast_ref::<arrow_array::StringViewArray>() {
        ensure!(!values.is_null(row), "null string at row {row}");
        return Ok(values.value(row));
    }
    Err(anyhow!("column is not a string array"))
}

fn int8_value(array: &dyn Array, row: usize) -> Result<i8> {
    let values = array
        .as_any()
        .downcast_ref::<arrow_array::Int8Array>()
        .ok_or_else(|| anyhow!("kyoku_first is not int8"))?;
    Ok(values.value(row))
}

fn int32_value(array: &dyn Array, row: usize) -> Result<i32> {
    let values = array
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .ok_or_else(|| anyhow!("n_events is not int32"))?;
    Ok(values.value(row))
}

fn replay_hanchan(events: &[Event]) -> Result<u64> {
    ensure!(!events.is_empty(), "empty event list");
    ensure!(
        matches!(events.first(), Some(Event::StartGame { .. })),
        "first event is not start_game"
    );
    ensure!(
        matches!(events.last(), Some(Event::EndGame)),
        "last event is not end_game"
    );
    let mut seats: [PlayerState; SEATS] = [
        PlayerState::new(0),
        PlayerState::new(1),
        PlayerState::new(2),
        PlayerState::new(3),
    ];
    let mut decisions = 0u64;
    for event in events {
        if event.actor().is_some() {
            decisions += 1;
        }
        for seat in seats.iter_mut() {
            seat.update_with_keep_cans(event, true)?;
        }
    }
    Ok(decisions)
}

fn parse_events(payload: &str) -> Result<Vec<Event>> {
    let mut events = Vec::with_capacity(payload.lines().count());
    for line in payload.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let event: Event = serde_json::from_str(trimmed)
            .with_context(|| format!("bad event line: {}", &trimmed[..trimmed.len().min(120)]))?;
        events.push(event);
    }
    Ok(events)
}

pub struct ScanOptions {
    pub limit_hanchan: usize,
    pub replay: bool,
    pub index_out: Option<std::path::PathBuf>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            limit_hanchan: 0,
            replay: true,
            index_out: None,
        }
    }
}

pub fn scan_shard(path: &Path, options: &ScanOptions) -> Result<ShardReport> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("read footer {}", path.display()))?;
    let row_groups = builder.metadata().num_row_groups();
    let batch_size = builder.metadata().row_group(0).num_rows().clamp(1, 64) as usize;
    let reader = builder
        .with_batch_size(batch_size)
        .build()
        .context("build record batch reader")?;

    let mut report = ShardReport {
        path: path.display().to_string(),
        row_groups,
        ..ShardReport::default()
    };

    let mut index_writer = match &options.index_out {
        Some(target) => Some(BufWriter::new(File::create(target).with_context(|| {
            format!("create index {}", target.display())
        })?)),
        None => None,
    };

    let scan_started = Instant::now();
    let mut replay_nanos = 0u64;

    for batch in reader {
        let batch = batch.context("read record batch")?;
        let kyoku = column_by_name(&batch, "kyoku_first")?;
        let source = column_by_name(&batch, "source")?;
        let game_id = column_by_name(&batch, "game_id")?;
        let n_events = column_by_name(&batch, "n_events")?;
        let events_column = column_by_name(&batch, "events")?;

        for row in 0..batch.num_rows() {
            report.rows_examined += 1;
            let source_name = string_value(source, row)?.to_string();
            *report.sources.entry(source_name.clone()).or_insert(0) += 1;

            if int8_value(kyoku, row)? != HANCHAN_KYOKU_FIRST {
                report.east_only_skipped += 1;
                continue;
            }
            if options.limit_hanchan != 0 && report.hanchan >= options.limit_hanchan as u64 {
                break;
            }

            let declared_events = int32_value(n_events, row)?;
            let payload = string_value(events_column, row)?;
            let events = match parse_events(payload) {
                Ok(values) => values,
                Err(_) => {
                    report.parse_failures += 1;
                    continue;
                }
            };
            ensure!(
                events.len() == declared_events as usize,
                "event count mismatch: declared {} parsed {}",
                declared_events,
                events.len()
            );

            report.events_total += events.len() as u64;
            report.missing_actor_events += events.iter().filter(|e| e.actor().is_none()).count() as u64;

            let decisions = if options.replay {
                let started = Instant::now();
                let outcome = replay_hanchan(&events);
                replay_nanos += started.elapsed().as_nanos() as u64;
                match outcome {
                    Ok(count) => count,
                    Err(_) => {
                        report.replay_failures += 1;
                        continue;
                    }
                }
            } else {
                events.iter().filter(|e| e.actor().is_some()).count() as u64
            };

            report.hanchan += 1;
            report.hantei_states += decisions;
            *report.source_hanchan.entry(source_name).or_insert(0) += 1;

            if let Some(writer) = index_writer.as_mut() {
                writeln!(writer, "{}", string_value(game_id, row)?)?;
            }
        }

        if options.limit_hanchan != 0 && report.hanchan >= options.limit_hanchan as u64 {
            break;
        }
    }

    if let Some(mut writer) = index_writer {
        writer.flush()?;
    }

    report.scanned_seconds = scan_started.elapsed().as_secs_f64();
    report.replay_seconds = replay_nanos as f64 / 1e9;
    Ok(report)
}

pub fn count_trainable(shard: &Path, stride: u64, max_hanchan: u64) -> Result<String> {
    let file = File::open(shard).with_context(|| format!("open {}", shard.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).context("parquet footer")?;
    let rows = builder.metadata().row_group(0).num_rows().clamp(1, 32) as usize;
    let reader = builder
        .with_batch_size(rows)
        .build()
        .context("record batch reader")?;

    let mut seats: [riichi::state::PlayerState; 4] = [
        riichi::state::PlayerState::new(0),
        riichi::state::PlayerState::new(1),
        riichi::state::PlayerState::new(2),
        riichi::state::PlayerState::new(3),
    ];
    let mut ordinal = 0u64;
    let mut hanchan = 0u64;
    let mut marks: Vec<(u64, u64)> = Vec::new();
    let mut failures = 0u64;

    for batch in reader {
        let batch = batch.context("read batch")?;
        let kyoku = column_by_name(&batch, "kyoku_first")?;
        let events_column = column_by_name(&batch, "events")?;
        for row in 0..batch.num_rows() {
            if int8_value(kyoku, row)? != HANCHAN_KYOKU_FIRST {
                continue;
            }
            if max_hanchan != 0 && hanchan >= max_hanchan {
                break;
            }
            let payload = string_value(events_column, row)?;
            let events = match parse_events(payload) {
                Ok(values) => values,
                Err(_) => {
                    failures += 1;
                    continue;
                }
            };
            let mut ok = true;
            for event in events.iter() {
                if let Some(actor) = event.actor() {
                    let mask = seats[usize::from(actor)].encode_obs_compact(false).2;
                    let merged = crate::train::merge_mask(mask.as_slice().unwrap_or(&[]));
                    if merged.iter().any(|value| *value > 0.0) {
                        if let Some(slot) = crate::train::event_slot(event) {
                            if merged[slot] > 0.0 {
                                ordinal += 1;
                            }
                        }
                    }
                }
                for seat in seats.iter_mut() {
                    if seat.update_with_keep_cans(event, true).is_err() {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                failures += 1;
                seats = [
                    riichi::state::PlayerState::new(0),
                    riichi::state::PlayerState::new(1),
                    riichi::state::PlayerState::new(2),
                    riichi::state::PlayerState::new(3),
                ];
                continue;
            }
            hanchan += 1;
            seats = [
                riichi::state::PlayerState::new(0),
                riichi::state::PlayerState::new(1),
                riichi::state::PlayerState::new(2),
                riichi::state::PlayerState::new(3),
            ];
            if stride != 0 && hanchan % stride == 0 {
                marks.push((hanchan, ordinal));
            }
        }
        if max_hanchan != 0 && hanchan >= max_hanchan {
            break;
        }
    }

    let points = marks
        .iter()
        .map(|(h, o)| format!("    {{\"hanchan_start\": {h}, \"ordinal_base\": {o}}}"))
        .collect::<Vec<_>>()
        .join(",\n");
    Ok(format!(
        "{{\n  \"shard\": \"{}\",\n  \"stride\": {},\n  \"hanchan\": {},\n  \"trainable_states\": {},\n  \"failures\": {},\n  \"checkpoints\": [\n{}\n  ]\n}}",
        shard.display(),
        stride,
        hanchan,
        ordinal,
        failures,
        points
    ))
}
