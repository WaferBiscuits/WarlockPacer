// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use candle_core::{Device, Tensor};
use riichi::agent::{BatchAgent, InvisibleState};
use riichi::mjai::EventExt;
use riichi::state::PlayerState;

use crate::mortal_fast::MortalFast;
use crate::play::{
    emit_action, legal_fallback, ranks_from_results, slot_is_engine_safe, ArenaReport, FastBatchAgent,
    IllegalMoves, ProgressHeartbeat,
};
use crate::train::{load_student, merge_mask, slot43_to_slot46, OUR_SLOTS, PLANES, SCALARS, TILES};

struct StudentScene {
    planes: Vec<f32>,
    scalars: Vec<f32>,
}

pub struct StudentBatchAgent {
    model: crate::train_bench::ConvFormer,
    device: Device,
    player_ids: Vec<u8>,
    pending: Vec<Option<StudentScene>>,
    masks: Vec<[f32; OUR_SLOTS]>,
    logits: Vec<[f32; OUR_SLOTS]>,
    illegal: IllegalMoves,
    name: String,
}

impl StudentBatchAgent {
    pub fn new(checkpoint: &Path, player_ids: &[u8], illegal: IllegalMoves) -> Result<Self> {
        ensure!(player_ids.iter().all(|&id| matches!(id, 0..=3)));
        let model = load_student(checkpoint)?;
        let size = player_ids.len();
        Ok(Self {
            model,
            device: Device::Cpu,
            player_ids: player_ids.to_vec(),
            pending: std::iter::repeat_with(|| None).take(size).collect(),
            masks: vec![[0.0f32; OUR_SLOTS]; size],
            logits: vec![[f32::NEG_INFINITY; OUR_SLOTS]; size],
            illegal,
            name: "jong4c-student".to_string(),
        })
    }

    fn evaluate(&mut self) -> Result<()> {
        let indices: Vec<usize> = self
            .pending
            .iter()
            .enumerate()
            .filter(|(_, scene)| scene.is_some())
            .map(|(index, _)| index)
            .collect();
        if indices.is_empty() {
            return Ok(());
        }
        let count = indices.len();
        let mut planes = Vec::with_capacity(count * PLANES * TILES);
        let mut scalars = Vec::with_capacity(count * SCALARS);
        for index in indices.iter() {
            let scene = self.pending[*index]
                .as_ref()
                .ok_or_else(|| anyhow!("missing scene"))?;
            planes.extend_from_slice(&scene.planes);
            scalars.extend_from_slice(&scene.scalars);
        }
        let tiles_tensor = Tensor::from_vec(planes, (count, PLANES, TILES), &self.device)?
            .transpose(1, 2)?
            .contiguous()?;
        let scalars_tensor = Tensor::from_vec(scalars, (count, SCALARS), &self.device)?;
        let logits = self.model.forward(&tiles_tensor, &scalars_tensor, &self.device)?;
        let values = logits.to_vec2::<f32>()?;
        for (row, index) in indices.iter().enumerate() {
            self.logits[*index].copy_from_slice(&values[row]);
            self.pending[*index] = None;
        }
        Ok(())
    }

    fn best_action(&self, index: usize) -> usize {
        let mask = self.masks[index];
        let mut best = usize::MAX;
        let mut best_value = f32::NEG_INFINITY;
        for slot in 0..OUR_SLOTS {
            if mask[slot] <= 0.0 {
                continue;
            }
            let value = self.logits[index][slot];
            if value.total_cmp(&best_value).is_gt() {
                best_value = value;
                best = slot;
            }
        }
        best
    }
}

impl BatchAgent for StudentBatchAgent {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn set_scene(
        &mut self,
        index: usize,
        _log: &[EventExt],
        state: &PlayerState,
        _invisible: Option<InvisibleState>,
    ) -> Result<()> {
        let (planes, scalars, mask) = state.encode_obs_compact(false);
        let merged = merge_mask(mask.as_slice().unwrap_or(&[]));
        self.masks[index] = merged;
        self.logits[index] = [f32::NEG_INFINITY; OUR_SLOTS];
        if !merged.iter().any(|value| *value > 0.0) {
            return Ok(());
        }
        self.pending[index] = Some(StudentScene {
            planes: planes
                .as_slice()
                .ok_or_else(|| anyhow!("plane array is not contiguous"))?
                .to_vec(),
            scalars: scalars
                .as_slice()
                .ok_or_else(|| anyhow!("scalar array is not contiguous"))?
                .to_vec(),
        });
        Ok(())
    }

    fn get_reaction(
        &mut self,
        index: usize,
        _log: &[EventExt],
        state: &PlayerState,
        _invisible: Option<InvisibleState>,
    ) -> Result<EventExt> {
        if self.pending[index].is_some() {
            self.evaluate()?;
        }
        let chosen = self.best_action(index);
        let slot = if chosen == usize::MAX {
            legal_fallback(state)
        } else {
            let candidate = slot43_to_slot46(chosen);
            if slot_is_engine_safe(state, candidate) {
                candidate
            } else {
                legal_fallback(state)
            }
        };
        let actor = self.player_ids[index];
        let event = emit_action(state, slot, actor, &self.illegal)?;
        Ok(EventExt::no_meta(event))
    }
}

pub fn run_mixed_arena(
    student: &Path,
    mortal: &Path,
    sets: u64,
    seed: u64,
    key: u64,
) -> Result<ArenaReport> {
    let champion_teacher = Arc::new(MortalFast::load(mortal)?);
    let student_path = student.to_path_buf();
    let arena = riichi::arena::OneVsThree::new(true, None);
    let started = Instant::now();
    let champion_handle = Arc::clone(&champion_teacher);
    let illegal = IllegalMoves::default();
    let student_illegal = illegal.clone();
    let champion_illegal = illegal.clone();
    let installed = ProgressHeartbeat::start("arena-student");
    let results = arena.run_batch(
        move |ids| {
            Ok(Box::new(StudentBatchAgent::new(
                &student_path,
                ids,
                student_illegal.clone(),
            )?) as Box<dyn BatchAgent>)
        },
        move |ids| {
            Ok(Box::new(FastBatchAgent::new(
                Arc::clone(&champion_handle),
                ids,
                champion_illegal.clone(),
            )?) as Box<dyn BatchAgent>)
        },
        (seed, key),
        sets,
    )?;
    let (counts, challenger_avg, champion_avg) = ranks_from_results(&results);
    drop(installed);
    let games = results.len() as u64;
    Ok(ArenaReport {
        challenger: "jong4c-student".to_string(),
        champion: "mortal-582500".to_string(),
        sets,
        games,
        challenger_avg_rank: challenger_avg,
        challenger_rank_counts: counts,
        champion_avg_rank: champion_avg,
        wall_seconds: started.elapsed().as_secs_f64(),
        games_per_second: games as f64 / started.elapsed().as_secs_f64().max(1e-9),
        illegal_moves: illegal.count(),
    })
}
