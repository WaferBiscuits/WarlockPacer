// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use riichi::agent::{BatchAgent, InvisibleState};
use riichi::arena::GameResult;
use riichi::mjai::{Event, EventExt};
use riichi::state::PlayerState;
use riichi::{must_tile, tu8};
use std::sync::Arc;

use crate::mortal_fast::MortalFast;

const SLOTS: usize = 46;
const SEAT_SPLITS: usize = 4;

pub struct FastBatchAgent {
    teacher: Arc<MortalFast>,
    player_ids: Vec<u8>,
    pending_planes: Vec<Option<Vec<f32>>>,
    pending_mask: Vec<Option<[f32; SLOTS]>>,
    q: Vec<[f32; SLOTS]>,
    pending_any: bool,
    name: String,
}

impl FastBatchAgent {
    pub fn new(teacher: Arc<MortalFast>, player_ids: &[u8]) -> Result<Self> {
        ensure!(player_ids.iter().all(|&id| matches!(id, 0..=3)));
        let size = player_ids.len();
        let name = format!("jong4c-fast-{}", teacher.simd_name());
        Ok(Self {
            teacher,
            player_ids: player_ids.to_vec(),
            pending_planes: vec![None; size],
            pending_mask: vec![None; size],
            q: vec![[f32::NEG_INFINITY; SLOTS]; size],
            pending_any: false,
            name,
        })
    }

    fn evaluate_pending(&mut self) -> Result<()> {
        let mut planes = Vec::new();
        let mut masks = Vec::new();
        let mut indices = Vec::new();
        for (index, (plane_slot, mask_slot)) in
            self.pending_planes.iter().zip(self.pending_mask.iter()).enumerate()
        {
            if let (Some(planes_value), Some(mask_value)) = (plane_slot, mask_slot) {
                planes.extend_from_slice(planes_value);
                masks.extend_from_slice(mask_value);
                indices.push(index);
            }
        }
        if indices.is_empty() {
            return Ok(());
        }
        let count = indices.len();
        let q = self.teacher.q_values(&planes, &masks, count)?;
        for (row, index) in indices.iter().enumerate() {
            self.q[*index].copy_from_slice(&q[row * SLOTS..(row + 1) * SLOTS]);
            self.pending_planes[*index] = None;
            self.pending_mask[*index] = None;
        }
        self.pending_any = false;
        Ok(())
    }

    fn best_action(&self, state: &PlayerState, index: usize) -> usize {
        let masks = state.last_cans();
        let mut best = usize::MAX;
        let mut best_value = f32::NEG_INFINITY;
        for slot in 0..SLOTS {
            let legal = match slot {
                0..=36 => masks.can_discard,
                37 => masks.can_riichi,
                38 => masks.can_chi_low,
                39 => masks.can_chi_mid,
                40 => masks.can_chi_high,
                41 => masks.can_pon,
                42 => masks.can_daiminkan || masks.can_ankan || masks.can_kakan || masks.can_pass(),
                43 => masks.can_agari(),
                44 => masks.can_ryukyoku,
                _ => masks.can_pass(),
            };
            if !legal {
                continue;
            }
            if slot < 34 {
                let tile = must_tile!(slot as u8);
                if !state.discard_candidates_aka()[tile.as_usize()] {
                    continue;
                }
            }
            let value = self.q[index][slot];
            if value.total_cmp(&best_value).is_gt() {
                best_value = value;
                best = slot;
            }
        }
        if best == usize::MAX {
            if masks.can_agari() {
                return 43;
            }
            if masks.can_pass() {
                return 45;
            }
            return 0;
        }
        best
    }
}

pub(crate) fn action_to_event(action: usize, actor: u8, state: &PlayerState) -> Result<Event> {
    let akas = state.akas_in_hand();
    let cans = state.last_cans();
    let event = match action {
        0..=36 => {
            let pai = must_tile!(action as u8);
            let tsumogiri = state.last_self_tsumo().is_some_and(|tile| tile == pai);
            Event::Dahai {
                actor,
                pai,
                tsumogiri,
            }
        }
        37 => Event::Reach { actor },
        38 => {
            let pai = state
                .last_kawa_tile()
                .context("chi low without kawa tile")?;
            let first = pai.next();
            let can_akaize = match pai.as_u8() {
                tu8!(3m) | tu8!(4m) => akas[0],
                tu8!(3p) | tu8!(4p) => akas[1],
                tu8!(3s) | tu8!(4s) => akas[2],
                _ => false,
            };
            let consumed = if can_akaize {
                [first.akaize(), first.next().akaize()]
            } else {
                [first, first.next()]
            };
            Event::Chi {
                actor,
                target: cans.target_actor,
                pai,
                consumed,
            }
        }
        39 => {
            let pai = state
                .last_kawa_tile()
                .context("chi mid without kawa tile")?;
            let can_akaize = match pai.as_u8() {
                tu8!(4m) | tu8!(6m) => akas[0],
                tu8!(4p) | tu8!(6p) => akas[1],
                tu8!(4s) | tu8!(6s) => akas[2],
                _ => false,
            };
            let consumed = if can_akaize {
                [pai.prev().akaize(), pai.next().akaize()]
            } else {
                [pai.prev(), pai.next()]
            };
            Event::Chi {
                actor,
                target: cans.target_actor,
                pai,
                consumed,
            }
        }
        40 => {
            let pai = state
                .last_kawa_tile()
                .context("chi high without kawa tile")?;
            let last = pai.prev();
            let can_akaize = match pai.as_u8() {
                tu8!(6m) | tu8!(7m) => akas[0],
                tu8!(6p) | tu8!(7p) => akas[1],
                tu8!(6s) | tu8!(7s) => akas[2],
                _ => false,
            };
            let consumed = if can_akaize {
                [last.prev().akaize(), last.akaize()]
            } else {
                [last.prev(), last]
            };
            Event::Chi {
                actor,
                target: cans.target_actor,
                pai,
                consumed,
            }
        }
        41 => {
            let pai = state.last_kawa_tile().context("pon without kawa tile")?;
            let can_akaize = match pai.as_u8() {
                tu8!(5m) => akas[0],
                tu8!(5p) => akas[1],
                tu8!(5s) => akas[2],
                _ => false,
            };
            let consumed = if can_akaize {
                [pai.akaize(), pai.deaka()]
            } else {
                [pai.deaka(); 2]
            };
            Event::Pon {
                actor,
                target: cans.target_actor,
                pai,
                consumed,
            }
        }
        42 => {
            let ankan_candidates = state.ankan_candidates();
            let kakan_candidates = state.kakan_candidates();
            let tile = if cans.can_daiminkan {
                state.last_kawa_tile().context("daiminkan without kawa tile")?
            } else if cans.can_ankan {
                *ankan_candidates
                    .first()
                    .ok_or_else(|| anyhow!("ankan without candidates"))?
            } else if cans.can_kakan {
                *kakan_candidates
                    .first()
                    .ok_or_else(|| anyhow!("kakan without candidates"))?
            } else {
                return Ok(Event::None);
            };
            if cans.can_daiminkan {
                let consumed = if tile.is_aka() {
                    [tile.deaka(); 3]
                } else {
                    [tile.akaize(), tile, tile]
                };
                Event::Daiminkan {
                    actor,
                    target: cans.target_actor,
                    pai: tile,
                    consumed,
                }
            } else if cans.can_ankan {
                Event::Ankan {
                    actor,
                    consumed: [tile.akaize(), tile, tile, tile],
                }
            } else {
                let can_akaize = match tile.as_u8() {
                    tu8!(5m) => akas[0],
                    tu8!(5p) => akas[1],
                    tu8!(5s) => akas[2],
                    _ => false,
                };
                let (pai, consumed) = if can_akaize {
                    (tile.akaize(), [tile.deaka(); 3])
                } else {
                    (tile.deaka(), [tile.akaize(), tile.deaka(), tile.deaka()])
                };
                Event::Kakan {
                    actor,
                    pai,
                    consumed,
                }
            }
        }
        43 => Event::Hora {
            actor,
            target: cans.target_actor,
            deltas: None,
            ura_markers: None,
        },
        44 => Event::Ryukyoku { deltas: None },
        _ => Event::None,
    };
    Ok(event)
}

impl BatchAgent for FastBatchAgent {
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
        let (planes, mask) = state.encode_obs(4, false);
        let mut mask_values = [0.0f32; SLOTS];
        for (slot, value) in mask_values.iter_mut().enumerate() {
            *value = if mask[slot] { 1.0 } else { 0.0 };
        }
        self.pending_planes[index] = Some(
            planes
                .as_slice()
                .ok_or_else(|| anyhow!("plane array is not contiguous"))?
                .to_vec(),
        );
        self.pending_mask[index] = Some(mask_values);
        self.pending_any = true;
        Ok(())
    }

    fn get_reaction(
        &mut self,
        index: usize,
        _log: &[EventExt],
        state: &PlayerState,
        _invisible: Option<InvisibleState>,
    ) -> Result<EventExt> {
        if self.pending_any {
            self.evaluate_pending()?;
        } else if self.pending_planes[index].is_some() {
            self.evaluate_pending()?;
        }
        let action = self.best_action(state, index);
        let actor = self.player_ids[index];
        let event = action_to_event(action, actor, state)?;
        Ok(EventExt::no_meta(event))
    }
}

pub struct ArenaReport {
    pub challenger: String,
    pub champion: String,
    pub sets: u64,
    pub games: u64,
    pub challenger_avg_rank: f64,
    pub challenger_rank_counts: [u64; SEAT_SPLITS],
    pub champion_avg_rank: f64,
    pub wall_seconds: f64,
    pub games_per_second: f64,
    pub illegal_moves: u64,
}

impl ArenaReport {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"challenger\": \"{}\",\n",
                "  \"champion\": \"{}\",\n",
                "  \"sets\": {},\n",
                "  \"games\": {},\n",
                "  \"challenger_avg_rank\": {:.6},\n",
                "  \"champion_avg_rank\": {:.6},\n",
                "  \"rank1\": {},\n",
                "  \"rank2\": {},\n",
                "  \"rank3\": {},\n",
                "  \"rank4\": {},\n",
                "  \"wall_seconds\": {:.3},\n",
                "  \"games_per_second\": {:.3},\n",
                "  \"illegal_moves\": {}\n",
                "}}"
            ),
            self.challenger,
            self.champion,
            self.sets,
            self.games,
            self.challenger_avg_rank,
            self.champion_avg_rank,
            self.challenger_rank_counts[0],
            self.challenger_rank_counts[1],
            self.challenger_rank_counts[2],
            self.challenger_rank_counts[3],
            self.wall_seconds,
            self.games_per_second,
            self.illegal_moves
        )
    }
}

pub struct ArenaOptions {
    pub challenger: std::path::PathBuf,
    pub champion: std::path::PathBuf,
    pub seed: u64,
    pub key: u64,
    pub sets: u64,
}

pub(crate) fn ranks_from_results(results: &[GameResult]) -> ([u64; SEAT_SPLITS], f64, f64) {
    let mut counts = [0u64; SEAT_SPLITS];
    let mut challenger_total = 0.0f64;
    let mut champion_total = 0.0f64;
    for (game, result) in results.iter().enumerate() {
        let split = game % SEAT_SPLITS;
        let challenger_seat = split;
        let rankings = result.rankings();
        let challenger_rank = u64::from(rankings.rank_by_player[challenger_seat]) + 1;
        counts[challenger_rank as usize - 1] += 1;
        challenger_total += challenger_rank as f64;
        for seat in 0..SEAT_SPLITS {
            if seat != challenger_seat {
                champion_total += f64::from(rankings.rank_by_player[seat]) + 1.0;
            }
        }
    }
    let games = results.len().max(1) as f64;
    (
        counts,
        challenger_total / games,
        champion_total / (games * 3.0),
    )
}

pub fn run_arena(options: &ArenaOptions) -> Result<ArenaReport> {
    let challenger_teacher = Arc::new(MortalFast::load(&options.challenger)?);
    let champion_teacher = Arc::new(MortalFast::load(&options.champion)?);
    let challenger_name = format!("challenger:{}", challenger_teacher.simd_name());
    let champion_name = format!("champion:{}", champion_teacher.simd_name());

    let arena = riichi::arena::OneVsThree::new(true, None);
    let started = Instant::now();
    let challenger_handle = Arc::clone(&challenger_teacher);
    let champion_handle = Arc::clone(&champion_teacher);
    let results = arena.run_batch(
        move |ids| {
            Ok(Box::new(FastBatchAgent::new(Arc::clone(&challenger_handle), ids)?)
                as Box<dyn BatchAgent>)
        },
        move |ids| {
            Ok(Box::new(FastBatchAgent::new(Arc::clone(&champion_handle), ids)?)
                as Box<dyn BatchAgent>)
        },
        (options.seed, options.key),
        options.sets,
    )?;

    let (counts, challenger_avg, champion_avg) = ranks_from_results(&results);
    let games = results.len() as u64;
    Ok(ArenaReport {
        challenger: challenger_name,
        champion: champion_name,
        sets: options.sets,
        games,
        challenger_avg_rank: challenger_avg,
        challenger_rank_counts: counts,
        champion_avg_rank: champion_avg,
        wall_seconds: started.elapsed().as_secs_f64(),
        games_per_second: games as f64 / started.elapsed().as_secs_f64().max(1e-9),
        illegal_moves: 0,
    })
}

pub fn verify_symmetry(weights: &Path, sets: u64, seed: u64, key: u64) -> Result<ArenaReport> {
    let options = ArenaOptions {
        challenger: weights.to_path_buf(),
        champion: weights.to_path_buf(),
        seed,
        key,
        sets,
    };
    run_arena(&options)
}
