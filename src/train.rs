// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, ensure};
use arrow_array::Array;
use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::ops::log_softmax;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use riichi::chi_type::ChiType;
use riichi::mjai::Event;
use riichi::state::PlayerState;

use crate::train_bench::{ConvFormer, ModelShape, shape_by_name, shape_s_2m};

pub const OUR_SLOTS: usize = 43;
pub const PLANES: usize = 56;
pub const SCALARS: usize = 29;
pub const TILES: usize = 34;
const HANCHAN_KYOKU_FIRST: i8 = 0;
const SEATS: usize = 4;
const LABEL_MAGIC: &[u8; 8] = b"J4CLBL01";
const LABEL_RECORD_BYTES: usize = 32;
const LABEL_TOP_K: usize = 8;
const CKPT_MAGIC: &str = "J4C-TRAIN-v1";

pub fn map_slot(slot: usize) -> Option<usize> {
    match slot {
        0..=33 => Some(slot),
        34 => Some(4),
        35 => Some(13),
        36 => Some(22),
        37..=45 => Some(slot - 3),
        _ => None,
    }
}

pub fn merge_mask(mask: &[bool]) -> [f32; OUR_SLOTS] {
    let mut merged = [0.0f32; OUR_SLOTS];
    for (slot, legal) in mask.iter().enumerate() {
        if !*legal {
            continue;
        }
        if let Some(target) = map_slot(slot) {
            if target < OUR_SLOTS {
                merged[target] = 1.0;
            }
        }
    }
    merged
}

pub fn event_slot(event: &Event) -> Option<usize> {
    match event {
        Event::Dahai { pai, .. } => Some(pai.deaka().as_usize()),
        Event::Reach { .. } => Some(34),
        Event::Chi { pai, consumed, .. } => Some(match ChiType::new(*consumed, *pai) {
            ChiType::Low => 35,
            ChiType::Mid => 36,
            ChiType::High => 37,
        }),
        Event::Pon { .. } => Some(38),
        Event::Daiminkan { .. } | Event::Ankan { .. } | Event::Kakan { .. } => Some(39),
        Event::Hora { .. } => Some(40),
        Event::Ryukyoku { .. } => Some(41),
        _ => None,
    }
}

pub struct TeacherLabel {
    pub slots: [u8; LABEL_TOP_K],
    pub logits: [f32; LABEL_TOP_K],
}

pub struct LabelCursor {
    files: Vec<PathBuf>,
    file_index: usize,
    data: Vec<u8>,
    index: usize,
    total_records: usize,
}

impl LabelCursor {
    pub fn open_many(paths: Vec<PathBuf>) -> Result<Self> {
        ensure!(!paths.is_empty(), "no label files provided");
        let mut total_records = 0usize;
        for path in &paths {
            let meta = std::fs::metadata(path)
                .with_context(|| format!("stat {}", path.display()))?;
            let len = meta.len() as usize;
            ensure!(len >= 24, "label file header is truncated: {}", path.display());
            ensure!(
                (len - 24) % LABEL_RECORD_BYTES == 0,
                "label file body is not a multiple of the record size: {}",
                path.display()
            );
            total_records += (len - 24) / LABEL_RECORD_BYTES;
        }
        let mut cursor = Self {
            files: paths,
            file_index: 0,
            data: Vec::new(),
            index: 24,
            total_records,
        };
        cursor.load_current()?;
        Ok(cursor)
    }

    fn load_current(&mut self) -> Result<()> {
        if self.file_index >= self.files.len() {
            self.data.clear();
            self.index = 24;
            return Ok(());
        }
        let path = &self.files[self.file_index];
        let mut bytes = Vec::new();
        File::open(path)
            .with_context(|| format!("open {}", path.display()))?
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() >= 24, "label file header is truncated");
        ensure!(&bytes[..8] == LABEL_MAGIC, "label magic mismatch");
        let record_bytes = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
        ensure!(
            record_bytes == LABEL_RECORD_BYTES,
            "unexpected label record size {record_bytes}"
        );
        ensure!(
            (bytes.len() - 24) % LABEL_RECORD_BYTES == 0,
            "label file body is not a multiple of the record size"
        );
        self.data = bytes;
        self.index = 24;
        Ok(())
    }

    fn advance_file_if_needed(&mut self) -> Result<()> {
        while self.index + LABEL_RECORD_BYTES > self.data.len()
            && self.file_index + 1 < self.files.len()
        {
            self.file_index += 1;
            self.load_current()?;
        }
        Ok(())
    }

    pub fn records(&self) -> usize {
        self.total_records
    }

    fn rewind(&mut self) -> Result<()> {
        self.file_index = 0;
        self.load_current()
    }

    fn peek_ordinal(&mut self) -> Result<Option<u32>> {
        self.advance_file_if_needed()?;
        if self.index + LABEL_RECORD_BYTES > self.data.len() {
            return Ok(None);
        }
        Ok(Some(u32::from_le_bytes(
            self.data[self.index..self.index + 4].try_into()?,
        )))
    }

    fn skip(&mut self) {
        if self.index + LABEL_RECORD_BYTES <= self.data.len() {
            self.index += LABEL_RECORD_BYTES;
        }
    }

    fn take(&mut self) -> Option<TeacherLabel> {
        if self.index + LABEL_RECORD_BYTES > self.data.len() {
            return None;
        }
        let base = self.index;
        let mut slots = [0u8; LABEL_TOP_K];
        slots.copy_from_slice(&self.data[base + 4..base + 12]);
        let mut logits = [0.0f32; LABEL_TOP_K];
        for (offset, logit) in logits.iter_mut().enumerate() {
            let raw = u16::from_le_bytes(
                self.data[base + 12 + offset * 2..base + 14 + offset * 2]
                    .try_into()
                    .ok()?,
            );
            *logit = half_to_f32(raw);
        }
        self.index += LABEL_RECORD_BYTES;
        Some(TeacherLabel { slots, logits })
    }
}

fn half_to_f32(raw: u16) -> f32 {
    let sign = u32::from(raw & 0x8000) << 16;
    let exponent = u32::from((raw >> 10) & 0x1f);
    let mantissa = u32::from(raw & 0x03ff);
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        let mut value = mantissa;
        let mut shift = 0u32;
        while value & 0x0400 == 0 {
            value <<= 1;
            shift += 1;
        }
        let exponent = 127u32.saturating_sub(15 + shift);
        return f32::from_bits(sign | (exponent << 23) | ((value & 0x03ff) << 13));
    }
    if exponent == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13));
    }
    let exponent = exponent + (127 - 15);
    f32::from_bits(sign | (exponent << 23) | (mantissa << 13))
}

#[derive(Default)]
pub struct Batch {
    pub planes: Vec<f32>,
    pub scalars: Vec<f32>,
    pub masks: Vec<f32>,
    pub actions: Vec<u32>,
    pub teacher: Vec<Option<TeacherLabel>>,
    pub count: usize,
}

impl Batch {
    fn clear(&mut self) {
        self.planes.clear();
        self.scalars.clear();
        self.masks.clear();
        self.actions.clear();
        self.teacher.clear();
        self.count = 0;
    }
}

pub struct PromotedSample {
    pub planes: Vec<f32>,
    pub scalars: Vec<f32>,
    pub mask: [f32; OUR_SLOTS],
    pub action: usize,
    pub ordinal: u32,
}

pub struct SampleStream {
    reader: Option<ParquetRecordBatchReader>,
    games: Vec<Vec<Event>>,
    game_index: usize,
    event_index: usize,
    seats: [PlayerState; SEATS],
    labels: Option<LabelCursor>,
    ordinal: u32,
    next_ordinal: u32,
    last_label_ordinal: Option<u32>,
    label_skipped_duplicates: u64,
    ordinal_drift_min: i64,
    ordinal_drift_max: i64,
    ordinal_drift_last: i64,
}

impl SampleStream {
    pub fn open(shard: &Path, labels: Vec<PathBuf>) -> Result<Self> {
        let labels = if labels.is_empty() {
            None
        } else {
            Some(LabelCursor::open_many(labels)?)
        };
        let mut stream = Self {
            reader: None,
            games: Vec::new(),
            game_index: 0,
            event_index: 0,
            seats: fresh_seats(),
            labels,
            ordinal: 0,
            next_ordinal: 0,
            last_label_ordinal: None,
            label_skipped_duplicates: 0,
            ordinal_drift_min: i64::MAX,
            ordinal_drift_max: i64::MIN,
            ordinal_drift_last: 0,
        };
        stream.open_shard(shard)?;
        Ok(stream)
    }

    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    pub fn records(&self) -> Option<usize> {
        self.labels.as_ref().map(|labels| labels.records())
    }

    pub fn drift_bounds(&self) -> (i64, i64, i64, u64) {
        let low = if self.ordinal_drift_min == i64::MAX {
            0
        } else {
            self.ordinal_drift_min
        };
        let high = if self.ordinal_drift_max == i64::MIN {
            0
        } else {
            self.ordinal_drift_max
        };
        (
            low,
            high,
            self.ordinal_drift_last,
            self.label_skipped_duplicates,
        )
    }

    fn open_shard(&mut self, shard: &Path) -> Result<()> {
        let file = File::open(shard).with_context(|| format!("open {}", shard.display()))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).context("parquet footer")?;
        let rows = builder.metadata().row_group(0).num_rows().clamp(1, 32) as usize;
        self.reader = Some(
            builder
                .with_batch_size(rows)
                .build()
                .context("record batch reader")?,
        );
        Ok(())
    }

    pub fn rewind(&mut self, shard: &Path) -> Result<()> {
        self.games.clear();
        self.game_index = 0;
        self.event_index = 0;
        self.seats = fresh_seats();
        self.ordinal = 0;
        self.next_ordinal = 0;
        if let Some(labels) = self.labels.as_mut() {
            labels.rewind()?;
        }
        self.last_label_ordinal = None;
        self.label_skipped_duplicates = 0;
        self.ordinal_drift_min = i64::MAX;
        self.ordinal_drift_max = i64::MIN;
        self.ordinal_drift_last = 0;
        self.open_shard(shard)
    }

    fn load_games(&mut self) -> Result<bool> {
        let Some(reader) = self.reader.as_mut() else {
            return Ok(false);
        };
        let mut games = Vec::new();
        while games.is_empty() {
            let next = match reader.next() {
                Some(item) => item.context("read batch")?,
                None => return Ok(false),
            };
            let kyoku_index = next
                .schema()
                .index_of("kyoku_first")
                .context("missing kyoku_first")?;
            let events_index = next.schema().index_of("events").context("missing events")?;
            let kyoku = next.column(kyoku_index).as_ref();
            let events = next.column(events_index).as_ref();
            let kyoku_array = kyoku
                .as_any()
                .downcast_ref::<arrow_array::Int8Array>()
                .ok_or_else(|| anyhow!("kyoku_first is not int8"))?;
            for row in 0..next.num_rows() {
                if kyoku_array.value(row) != HANCHAN_KYOKU_FIRST {
                    continue;
                }
                let payload = string_at(events, row)?;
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
                    continue;
                }
                games.push(parsed);
            }
        }
        self.games = games;
        self.game_index = 0;
        self.event_index = 0;
        Ok(true)
    }

    fn promote(&mut self, actor: u8, event: &Event) -> Result<Option<PromotedSample>> {
        let (planes, scalars, mask) = self.seats[usize::from(actor)].encode_obs_compact(false);
        let merged = merge_mask(mask.as_slice().unwrap_or(&[]));
        if !merged.iter().any(|value| *value > 0.0) {
            return Ok(None);
        }
        let Some(action) = event_slot(event) else {
            return Ok(None);
        };
        if merged[action] <= 0.0 {
            return Ok(None);
        }
        Ok(Some(PromotedSample {
            planes: planes
                .as_slice()
                .ok_or_else(|| anyhow!("plane array is not contiguous"))?
                .to_vec(),
            scalars: scalars
                .as_slice()
                .ok_or_else(|| anyhow!("scalar array is not contiguous"))?
                .to_vec(),
            mask: merged,
            action,
            ordinal: self.next_ordinal,
        }))
    }

    fn advance(&mut self) -> Result<Option<(PromotedSample, Option<TeacherLabel>)>> {
        loop {
            if self.game_index >= self.games.len() && !self.load_games()? {
                return Ok(None);
            }
            if self.game_index >= self.games.len() {
                return Ok(None);
            }
            let game = &self.games[self.game_index];
            if self.event_index >= game.len() {
                self.game_index += 1;
                self.event_index = 0;
                self.seats = fresh_seats();
                continue;
            }
            let event = game[self.event_index].clone();
            self.event_index += 1;
            let promoted = match event.actor() {
                Some(actor) => self.promote(actor, &event)?,
                None => None,
            };
            for seat in self.seats.iter_mut() {
                seat.update_with_keep_cans(&event, true)?;
            }
            if let Some(sample) = promoted {
                let teacher = self.take_teacher(sample.ordinal)?;
                self.next_ordinal = self.next_ordinal.wrapping_add(1);
                self.ordinal = self.next_ordinal;
                return Ok(Some((sample, teacher)));
            }
        }
    }

    fn take_teacher(&mut self, expected: u32) -> Result<Option<TeacherLabel>> {
        let Some(labels) = self.labels.as_mut() else {
            return Ok(None);
        };
        loop {
            let Some(ordinal) = labels.peek_ordinal()? else {
                return Ok(None);
            };
            if let Some(last) = self.last_label_ordinal {
                if ordinal <= last {
                    labels.skip();
                    self.label_skipped_duplicates += 1;
                    continue;
                }
            }
            let Some(record) = labels.take() else {
                return Ok(None);
            };
            self.last_label_ordinal = Some(ordinal);
            let drift = i64::from(ordinal) - i64::from(expected);
            self.ordinal_drift_min = self.ordinal_drift_min.min(drift);
            self.ordinal_drift_max = self.ordinal_drift_max.max(drift);
            self.ordinal_drift_last = drift;
            return Ok(Some(record));
        }
    }

    pub fn fill(
        &mut self,
        batch: &mut Batch,
        max_states: usize,
        store_teacher: bool,
    ) -> Result<bool> {
        batch.clear();
        while batch.count < max_states {
            let Some((sample, teacher)) = self.advance()? else {
                return Ok(batch.count > 0);
            };
            batch.planes.extend_from_slice(&sample.planes);
            batch.scalars.extend_from_slice(&sample.scalars);
            batch.masks.extend_from_slice(&sample.mask);
            batch.actions.push(sample.action as u32);
            batch.teacher.push(if store_teacher { teacher } else { None });
            batch.count += 1;
        }
        Ok(true)
    }

    pub fn skip_to_ordinal(&mut self, target: u32) -> Result<()> {
        let mut scratch = Batch::default();
        while self.next_ordinal < target {
            let remaining = (target - self.next_ordinal) as usize;
            if !self.fill(&mut scratch, remaining.min(4096), false)? {
                break;
            }
        }
        Ok(())
    }
}

fn fresh_seats() -> [PlayerState; SEATS] {
    [
        PlayerState::new(0),
        PlayerState::new(1),
        PlayerState::new(2),
        PlayerState::new(3),
    ]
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
    Err(anyhow!("events column is not a string array"))
}

pub struct AdamW {
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    step_count: u32,
    moments: HashMap<String, (Tensor, Tensor)>,
}

impl AdamW {
    fn new(beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Self {
        Self {
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            moments: HashMap::new(),
        }
    }

    fn update(
        &mut self,
        vars: &[Var],
        grads: &candle_core::backprop::GradStore,
        lr: f64,
    ) -> Result<()> {
        self.step_count += 1;
        let bias1 = 1.0 - self.beta1.powi(self.step_count as i32);
        let bias2 = 1.0 - self.beta2.powi(self.step_count as i32);
        for (index, var) in vars.iter().enumerate() {
            let Some(grad) = grads.get(var.as_tensor()) else {
                continue;
            };
            let key = format!("p{index}");
            let (moment, velocity) = match self.moments.get(&key) {
                Some((moment, velocity)) => (
                    ((moment * self.beta1)? + (grad * (1.0 - self.beta1))?)?,
                    ((velocity * self.beta2)? + (grad.sqr()? * (1.0 - self.beta2))?)?,
                ),
                None => (
                    (grad * (1.0 - self.beta1))?,
                    (grad.sqr()? * (1.0 - self.beta2))?,
                ),
            };
            let corrected_moment = (moment.clone() / bias1)?;
            let corrected_velocity = (velocity.clone() / bias2)?;
            let denominator = (corrected_velocity.sqrt()? + self.eps)?;
            let adaptive = (corrected_moment / denominator)?;
            let weight = var.as_tensor();
            let decayed = (weight * (1.0 - lr * self.weight_decay))?;
            let next = (decayed - (adaptive * lr)?)?;
            var.set(&next)?;
            self.moments.insert(key, (moment, velocity));
        }
        Ok(())
    }
}

pub struct Schedule {
    warmup: u32,
    stable_end: u32,
    total: u32,
    peak: f64,
    minimum_ratio: f64,
}

impl Schedule {
    fn new(total: u32, peak: f64) -> Self {
        Self {
            warmup: (f64::from(total) * 0.03).max(1.0) as u32,
            stable_end: (f64::from(total) * 0.80) as u32,
            total,
            peak,
            minimum_ratio: 0.05,
        }
    }

    fn lr(&self, step: u32) -> f64 {
        if step < self.warmup {
            self.peak * (f64::from(step) + 1.0) / f64::from(self.warmup)
        } else if step <= self.stable_end {
            self.peak
        } else {
            let span = f64::from(self.total.saturating_sub(self.stable_end).max(1));
            let progress = (f64::from(step - self.stable_end) / span).min(1.0);
            self.peak * (1.0 - progress * (1.0 - self.minimum_ratio))
        }
    }
}

pub struct SegmentAnneal {
    steps: u32,
    peak: f64,
    minimum_ratio: f64,
}

impl SegmentAnneal {
    fn new(steps: u32, peak: f64) -> Self {
        Self {
            steps: steps.max(1),
            peak,
            minimum_ratio: 0.05,
        }
    }

    fn lr(&self, step: u32) -> f64 {
        let progress = (f64::from(step) / f64::from(self.steps)).min(1.0);
        self.peak * (1.0 - progress * (1.0 - self.minimum_ratio))
    }
}

pub struct TrainOptions {
    pub shard: PathBuf,
    pub labels: Vec<PathBuf>,
    pub out_dir: PathBuf,
    pub batch: usize,
    pub steps: usize,
    pub learning_rate: f64,
    pub distill_weight: f64,
    pub temperature: f64,
    pub resume: Option<PathBuf>,
    pub wall_seconds: u64,
    pub shape: String,
    pub anneal_steps: u32,
}

pub struct TrainReport {
    pub steps: usize,
    pub states: u64,
    pub final_loss: f64,
    pub mean_loss: f64,
    pub learning_rate: f64,
    pub wall_seconds: f64,
    pub states_per_second: f64,
    pub param_count: usize,
    pub checkpoint: String,
    pub first_loss: f64,
    pub last_ce: f64,
    pub last_kl: f64,
    pub mean_ce: f64,
    pub mean_kl: f64,
    pub teacher_rows: u64,
    pub teacher_present: u64,
    pub teacher_slot_rejected: u64,
    pub teacher_drift_min: i64,
    pub teacher_drift_max: i64,
    pub teacher_drift_last: i64,
    pub label_skipped_duplicates: u64,
    pub reached_end: bool,
    pub wall_budget_hit: bool,
    pub ordinal: u32,
    pub label_records: usize,
    pub shard_tag: String,
    pub resume_ordinal_reset: bool,
}

impl TrainReport {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"steps\": {},\n",
                "  \"states\": {},\n",
                "  \"first_loss\": {:.4},\n",
                "  \"final_loss\": {:.4},\n",
                "  \"mean_loss\": {:.4},\n",
                "  \"last_ce\": {:.4},\n",
                "  \"last_kl\": {:.4},\n",
                "  \"mean_ce\": {:.4},\n",
                "  \"mean_kl\": {:.4},\n",
                "  \"teacher_rows\": {},\n",
                "  \"teacher_present\": {},\n",
                "  \"teacher_slot_rejected\": {},\n",
                "  \"teacher_drift_min\": {},\n",
                "  \"teacher_drift_max\": {},\n",
                "  \"teacher_drift_last\": {},\n",
                "  \"label_skipped_duplicates\": {},\n",
                "  \"learning_rate\": {:.6},\n",
                "  \"wall_seconds\": {:.3},\n",
                "  \"states_per_second\": {:.2},\n",
                "  \"param_count\": {},\n",
                "  \"ordinal\": {},\n",
                "  \"label_records\": {},\n",
                "  \"checkpoint\": \"{}\",\n",
                "  \"reached_end\": {},\n",
                "  \"wall_budget_hit\": {},\n",
                "  \"shard_tag\": \"{}\",\n",
                "  \"resume_ordinal_reset\": {}\n",
                "}}"
            ),
            self.steps,
            self.states,
            self.first_loss,
            self.final_loss,
            self.mean_loss,
            self.last_ce,
            self.last_kl,
            self.mean_ce,
            self.mean_kl,
            self.teacher_rows,
            self.teacher_present,
            self.teacher_slot_rejected,
            self.teacher_drift_min,
            self.teacher_drift_max,
            self.teacher_drift_last,
            self.label_skipped_duplicates,
            self.learning_rate,
            self.wall_seconds,
            self.states_per_second,
            self.param_count,
            self.ordinal,
            self.label_records,
            self.checkpoint,
            self.reached_end,
            self.wall_budget_hit,
            self.shard_tag,
            self.resume_ordinal_reset
        )
    }
}

fn masked_cross_entropy(logits: &Tensor, mask: &Tensor, actions: &Tensor) -> Result<Tensor> {
    let penalty = mask.affine(-1.0, 1.0)?.affine(-1e9, 0.0)?;
    let masked = logits.broadcast_add(&penalty)?;
    let log_probs = log_softmax(&masked, D::Minus1)?;
    let batch = log_probs.dim(0)?;
    let slots = log_probs.dim(1)?;
    let arange = Tensor::arange(0u32, slots as u32, logits.device())?.reshape((1, slots))?;
    let target = actions.reshape((batch, 1))?.broadcast_eq(&arange)?;
    let one_hot = target.to_dtype(DType::F32)?;
    let picked = (log_probs * one_hot)?.sum_all()?;
    Ok(picked.affine(-1.0 / batch as f64, 0.0)?)
}

fn distillation_loss(
    logits: &Tensor,
    mask: &Tensor,
    teacher: &Tensor,
    teacher_mask: &Tensor,
    row_valid: &Tensor,
    valid_count: f64,
    temperature: f64,
) -> Result<Tensor> {
    let penalty = mask.affine(-1.0, 1.0)?.affine(-1e9, 0.0)?;
    let student_log_probs = log_softmax(
        &(logits.broadcast_add(&penalty)? / temperature)?,
        D::Minus1,
    )?;
    let teacher_penalty = teacher_mask.affine(-1.0, 1.0)?.affine(-1e9, 0.0)?;
    let teacher_log_probs = log_softmax(
        &(teacher.broadcast_add(&teacher_penalty)? / temperature)?,
        D::Minus1,
    )?;
    let teacher_probs = (teacher_log_probs.exp()? * teacher_mask)?.broadcast_mul(row_valid)?;
    let safe_student_log_probs = (student_log_probs * teacher_mask)?;
    let product = (teacher_probs * safe_student_log_probs)?;
    Ok(product.sum_all()?.affine(-1.0 / valid_count.max(1.0), 0.0)?)
}

pub fn run_train(options: &TrainOptions) -> Result<TrainReport> {
    let device = Device::Cpu;
    let shape: ModelShape = shape_by_name(&options.shape, PLANES, SCALARS)
        .ok_or_else(|| anyhow!("unknown model shape {}", options.shape))?;
    let model = ConvFormer::new(shape, &device)?;
    let vars: Vec<Var> = model.all_vars().into_iter().cloned().collect();
    let mut optimizer = AdamW::new(0.9, 0.95, 1e-8, 0.01);
    let mut start_step = 0usize;
    let shard_tag = shard_identity(&options.shard);
    let mut resume_ordinal_reset = false;
    let mut stream = SampleStream::open(&options.shard, options.labels.clone())?;
    let label_records = stream.records().unwrap_or(0);

    if let Some(resume) = &options.resume {
        let (weights, meta) = load_checkpoint(resume, &device)?;
        if let Some(name) = decode_shape_name(&weights) {
            if name.to_lowercase() != shape.name.to_lowercase() {
                anyhow::bail!(
                    "checkpoint shape {} does not match requested shape {}",
                    name,
                    shape.name
                );
            }
        }
        for (index, var) in vars.iter().enumerate() {
            let name = format!("w{index}");
            let tensor = weights
                .get(&name)
                .ok_or_else(|| anyhow!("checkpoint is missing {name}"))?;
            var.set(tensor)?;
        }
        start_step = meta.step;
        if decode_text(&weights, SHARD_TENSOR).as_deref() == Some(shard_tag.as_str()) {
            stream.skip_to_ordinal(meta.ordinal)?;
        } else {
            resume_ordinal_reset = true;
        }
    }

    std::fs::create_dir_all(&options.out_dir)
        .with_context(|| format!("create {}", options.out_dir.display()))?;
    let total_steps = (start_step + options.steps) as u32;
    let schedule = Schedule::new(total_steps, options.learning_rate);
    let anneal = (options.anneal_steps > 0)
        .then(|| SegmentAnneal::new(options.anneal_steps, options.learning_rate));
    let mut batch = Batch::default();
    let mut report = TrainReport {
        steps: 0,
        states: 0,
        final_loss: 0.0,
        mean_loss: 0.0,
        learning_rate: options.learning_rate,
        wall_seconds: 0.0,
        states_per_second: 0.0,
        param_count: model.param_count_value(),
        checkpoint: String::new(),
        first_loss: 0.0,
        last_ce: 0.0,
        last_kl: 0.0,
        mean_ce: 0.0,
        mean_kl: 0.0,
        teacher_rows: 0,
        teacher_present: 0,
        teacher_slot_rejected: 0,
        teacher_drift_min: 0,
        teacher_drift_max: 0,
        teacher_drift_last: 0,
        label_skipped_duplicates: 0,
        reached_end: false,
        wall_budget_hit: false,
        ordinal: 0,
        label_records,
        shard_tag: shard_tag.clone(),
        resume_ordinal_reset,
    };
    let started = Instant::now();
    let mut loss_sum = 0.0f64;
    let mut loss_tail = 0.0f64;
    let mut ce_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut last_ce = 0.0f64;
    let mut last_kl = 0.0f64;
    let mut teacher_rows = 0u64;
    let mut teacher_present = 0u64;
    let mut teacher_slot_rejected = 0u64;
    let mut checkpoint_path = String::new();
    let use_teacher = options.distill_weight > 0.0 && !options.labels.is_empty();
    let deadline = if options.wall_seconds == 0 {
        None
    } else {
        Some(started + std::time::Duration::from_secs(options.wall_seconds))
    };

    for step_index in 0..options.steps {
        if let Some(limit) = deadline {
            if Instant::now() >= limit {
                report.wall_budget_hit = true;
                break;
            }
        }
        let global_step = (start_step + step_index) as u32;
        let filled = stream.fill(&mut batch, options.batch, use_teacher)?;
        if !filled {
            report.reached_end = true;
            break;
        }
        let count = batch.count;
        if count < 2 {
            report.reached_end = true;
            break;
        }
        let planes = Tensor::from_vec(batch.planes.clone(), (count, PLANES, TILES), &device)?
            .transpose(1, 2)?
            .contiguous()?;
        let scalars = Tensor::from_vec(batch.scalars.clone(), (count, SCALARS), &device)?;
        let masks = Tensor::from_vec(batch.masks.clone(), (count, OUR_SLOTS), &device)?;
        let actions = Tensor::from_vec(batch.actions.clone(), count, &device)?;
        let logits = model.forward(&planes, &scalars, &device)?;
        let ce = masked_cross_entropy(&logits, &masks, &actions)?;
        let ce_value = ce.to_scalar::<f32>()? as f64;
        let (loss, kl_value, valid_rows, present_rows) = if use_teacher {
            let outcome =
                build_distillation_loss(&logits, &masks, &batch, count, options, &device, &ce)?;
            (outcome.0, outcome.1, outcome.2, outcome.3)
        } else {
            (ce, 0.0, 0, 0)
        };
        teacher_rows += valid_rows as u64;
        teacher_present += present_rows as u64;
        teacher_slot_rejected += present_rows.saturating_sub(valid_rows) as u64;
        ce_sum += ce_value;
        kl_sum += kl_value;
        last_ce = ce_value;
        last_kl = kl_value;

        let lr = match &anneal {
            Some(anneal) => anneal.lr(step_index as u32),
            None => schedule.lr(global_step),
        };
        let gradient_store = loss.backward()?;
        optimizer.update(&vars, &gradient_store, lr)?;
        drop(gradient_store);

        let value = loss.to_scalar::<f32>()? as f64;
        if step_index == 0 {
            report.first_loss = value;
        }
        loss_sum += value;
        loss_tail = value;
        report.steps += 1;
        report.states += count as u64;
        report.learning_rate = lr;
        report.ordinal = stream.ordinal();

        if step_index % 50 == 49 {
            let elapsed = started.elapsed().as_secs_f64().max(1e-9);
            eprintln!(
                "progress step={} ordinal={} loss={:.4} ce={:.4} kl={:.4} teacher_rows={} states_per_second={:.1} elapsed={:.0}s",
                start_step + step_index + 1,
                stream.ordinal(),
                value,
                ce_value,
                kl_value,
                teacher_rows,
                report.states as f64 / elapsed,
                elapsed
            );
            let path = options.out_dir.join("ckpt.safetensors");
            save_checkpoint(
                &path,
                &vars,
                start_step + step_index + 1,
                stream.ordinal(),
                &shape,
                &shard_tag,
            )?;
            checkpoint_path = path.display().to_string();
        }
    }

    let path = options.out_dir.join("ckpt.safetensors");
    save_checkpoint(
        &path,
        &vars,
        start_step + report.steps,
        stream.ordinal(),
        &shape,
        &shard_tag,
    )?;
    checkpoint_path = path.display().to_string();

    report.checkpoint = checkpoint_path;
    report.wall_seconds = started.elapsed().as_secs_f64();
    report.states_per_second = report.states as f64 / report.wall_seconds.max(1e-9);
    report.mean_loss = if report.steps == 0 {
        0.0
    } else {
        loss_sum / report.steps as f64
    };
    report.mean_ce = if report.steps == 0 {
        0.0
    } else {
        ce_sum / report.steps as f64
    };
    report.mean_kl = if report.steps == 0 {
        0.0
    } else {
        kl_sum / report.steps as f64
    };
    report.last_ce = last_ce;
    report.last_kl = last_kl;
    report.teacher_rows = teacher_rows;
    report.teacher_present = teacher_present;
    report.teacher_slot_rejected = teacher_slot_rejected;
    let (drift_min, drift_max, drift_last, skipped_duplicates) = stream.drift_bounds();
    report.teacher_drift_min = drift_min;
    report.teacher_drift_max = drift_max;
    report.teacher_drift_last = drift_last;
    report.label_skipped_duplicates = skipped_duplicates;
    report.final_loss = loss_tail;
    Ok(report)
}

fn build_distillation_loss(
    logits: &Tensor,
    masks: &Tensor,
    batch: &Batch,
    count: usize,
    options: &TrainOptions,
    device: &Device,
    ce: &Tensor,
) -> Result<(Tensor, f64, usize, usize)> {
    let mut teacher_values = vec![0.0f32; count * OUR_SLOTS];
    let mut teacher_mask = vec![0.0f32; count * OUR_SLOTS];
    let mut row_valid = vec![0.0f32; count];
    let mut valid_count = 0usize;
    let mut present_count = 0usize;
    for (row, record) in batch.teacher.iter().enumerate() {
        let Some(record) = record else {
            continue;
        };
        present_count += 1;
        let mut row_has_slot = false;
        for index in 0..LABEL_TOP_K {
            if record.slots[index] == u8::MAX {
                continue;
            }
            let slot = record.slots[index] as usize;
            if slot >= OUR_SLOTS {
                continue;
            }
            if !record.logits[index].is_finite() {
                continue;
            }
            if batch.masks[row * OUR_SLOTS + slot] <= 0.0 {
                continue;
            }
            teacher_values[row * OUR_SLOTS + slot] = record.logits[index];
            teacher_mask[row * OUR_SLOTS + slot] = 1.0;
            row_has_slot = true;
        }
        if row_has_slot {
            row_valid[row] = 1.0;
            valid_count += 1;
        }
    }
    if valid_count == 0 {
        return Ok((ce.clone(), 0.0, 0, present_count));
    }
    let teacher = Tensor::from_vec(teacher_values, (count, OUR_SLOTS), device)?;
    let teacher_mask = Tensor::from_vec(teacher_mask, (count, OUR_SLOTS), device)?;
    let row_valid = Tensor::from_vec(row_valid, (count, 1), device)?;
    let kl = distillation_loss(
        logits,
        masks,
        &teacher,
        &teacher_mask,
        &row_valid,
        valid_count as f64,
        options.temperature,
    )?;
    let kl_value = kl.to_scalar::<f32>()? as f64;
    if !kl_value.is_finite() {
        return Ok((ce.clone(), 0.0, 0, present_count));
    }
    let weight = options.distill_weight;
    let combined = (ce.affine(1.0 - weight, 0.0)?
        + kl.affine(weight * options.temperature * options.temperature, 0.0)?)?;
    Ok((combined, kl_value, valid_count, present_count))
}

pub struct LabelAudit {
    pub files: usize,
    pub records: usize,
    pub first_ordinal: u32,
    pub last_ordinal: u32,
    pub non_monotonic: u64,
    pub duplicates: u64,
}

impl LabelAudit {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"files\": {},\n",
                "  \"records\": {},\n",
                "  \"first_ordinal\": {},\n",
                "  \"last_ordinal\": {},\n",
                "  \"contiguous_span\": {},\n",
                "  \"non_monotonic\": {},\n",
                "  \"duplicates\": {}\n",
                "}}"
            ),
            self.files,
            self.records,
            self.first_ordinal,
            self.last_ordinal,
            self.last_ordinal as u64 - self.first_ordinal as u64 + 1,
            self.non_monotonic,
            self.duplicates
        )
    }

    pub fn is_contiguous(&self) -> bool {
        self.non_monotonic == 0 && self.duplicates == 0
    }
}

pub fn audit_labels(paths: Vec<PathBuf>) -> Result<LabelAudit> {
    let files = paths.len();
    let mut cursor = LabelCursor::open_many(paths)?;
    let records = cursor.records();
    let mut first_ordinal = 0u32;
    let mut last_ordinal = 0u32;
    let mut non_monotonic = 0u64;
    let mut duplicates = 0u64;
    let mut seen = 0usize;
    let mut previous: Option<u32> = None;
    while let Some(ordinal) = cursor.peek_ordinal()? {
        if let Some(prev) = previous {
            if ordinal == prev {
                duplicates += 1;
            } else if ordinal < prev {
                non_monotonic += 1;
            }
        }
        if seen == 0 {
            first_ordinal = ordinal;
        }
        previous = Some(ordinal);
        seen += 1;
        cursor.skip();
    }
    last_ordinal = previous.unwrap_or(0);
    Ok(LabelAudit {
        files,
        records,
        first_ordinal,
        last_ordinal,
        non_monotonic,
        duplicates,
    })
}

pub fn load_student(path: &Path) -> Result<ConvFormer> {
    let device = Device::Cpu;
    let (tensors, _) = load_checkpoint(path, &device)?;
    let shape_name = decode_shape_name(&tensors).unwrap_or_else(|| "S-2M".to_string());
    let shape = shape_by_name(&shape_name.to_lowercase(), PLANES, SCALARS)
        .unwrap_or_else(|| shape_s_2m(PLANES, SCALARS));
    let model = ConvFormer::new(shape, &device)?;
    for (index, var) in model.all_vars().iter().enumerate() {
        let key = format!("w{index}");
        let tensor = tensors
            .get(&key)
            .ok_or_else(|| anyhow!("student checkpoint is missing {key}"))?;
        var.set(tensor)?;
    }
    Ok(model)
}

pub fn slot43_to_slot46(slot: usize) -> usize {
    match slot {
        0..=33 => slot,
        34 => 37,
        35 => 38,
        36 => 39,
        37 => 40,
        38 => 41,
        39 => 42,
        40 => 43,
        41 => 44,
        42 => 45,
        _ => 45,
    }
}

struct CheckpointMeta {
    step: usize,
    ordinal: u32,
}

const SHAPE_TENSOR: &str = "shape_name";
const SHARD_TENSOR: &str = "shard_tag";

fn encode_text(value: &str) -> Tensor {
    let mut codes = vec![0.0f32; 16];
    for (index, byte) in value.bytes().enumerate().take(16) {
        codes[index] = f32::from(byte);
    }
    Tensor::from_vec(codes, 16, &Device::Cpu).expect("text tensor")
}

fn decode_text(tensors: &HashMap<String, Tensor>, key: &str) -> Option<String> {
    let tensor = tensors.get(key)?;
    let codes = tensor.to_vec1::<f32>().ok()?;
    let bytes: Vec<u8> = codes
        .iter()
        .map(|value| *value as u8)
        .take_while(|byte| *byte != 0)
        .collect();
    String::from_utf8(bytes).ok()
}

fn encode_shape_name(shape: &ModelShape) -> Tensor {
    encode_text(shape.name)
}

fn decode_shape_name(tensors: &HashMap<String, Tensor>) -> Option<String> {
    decode_text(tensors, SHAPE_TENSOR)
}

fn shard_identity(path: &Path) -> String {
    match crate::sha256::sha256_file(path) {
        Ok((_, hex)) => hex.chars().take(16).collect(),
        Err(_) => "unreadable-shard".to_string(),
    }
}

fn save_checkpoint(
    path: &Path,
    vars: &[Var],
    step: usize,
    ordinal: u32,
    shape: &ModelShape,
    shard_tag: &str,
) -> Result<()> {
    let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(vars.len() + 9);
    for (index, var) in vars.iter().enumerate() {
        tensors.insert(format!("w{index}"), var.as_tensor().clone());
    }
    tensors.insert(
        "step".to_string(),
        Tensor::from_vec(vec![step as f32], 1, &Device::Cpu)?,
    );
    tensors.insert(
        "ordinal".to_string(),
        Tensor::from_vec(vec![ordinal as f32], 1, &Device::Cpu)?,
    );
    tensors.insert(SHAPE_TENSOR.to_string(), encode_shape_name(shape));
    tensors.insert(SHARD_TENSOR.to_string(), encode_text(shard_tag));
    let tmp = path.with_extension("tmp");
    candle_core::safetensors::save(&tensors, &tmp)?;
    std::fs::rename(&tmp, path)?;

    let sidecar = serde_json::json!({
        "magic": CKPT_MAGIC,
        "step": step,
        "ordinal": ordinal,
        "written_unix": SystemTime::now().duration_since(UNIX_EPOCH).map(|v| v.as_secs()).unwrap_or(0),
        "model": shape.name,
        "shard": shard_tag,
        "planes": PLANES,
        "scalars": SCALARS,
        "slots": OUR_SLOTS,
        "weights": vars.len()
    });
    let side_path = path.with_extension("json");
    let mut writer = BufWriter::new(File::create(&side_path)?);
    writer.write_all(serde_json::to_string_pretty(&sidecar)?.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn load_checkpoint(
    path: &Path,
    device: &Device,
) -> Result<(HashMap<String, Tensor>, CheckpointMeta)> {
    let tensors = candle_core::safetensors::load(path, device)
        .with_context(|| format!("load {}", path.display()))?;
    let step = tensors
        .get("step")
        .ok_or_else(|| anyhow!("checkpoint has no step tensor"))?
        .to_vec1::<f32>()?[0] as usize;
    let ordinal = tensors
        .get("ordinal")
        .ok_or_else(|| anyhow!("checkpoint has no ordinal tensor"))?
        .to_vec1::<f32>()?[0] as u32;
    Ok((tensors, CheckpointMeta { step, ordinal }))
}
