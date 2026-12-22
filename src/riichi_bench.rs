use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use anyhow::Result;
use riichi::agent::{Agent, BatchAgent, BatchifiedAgent, Tsumogiri};
use riichi::arena::{BatchGame, Index};
use riichi::mjai::EventExt;
use riichi::state::PlayerState;

pub const DEFAULT_KEY: u64 = 0xd5dfaa4cef265cd7;

struct ProbeStats {
    samples: AtomicU64,
    obs_v4_nanos: AtomicU64,
    obs_v3_nanos: AtomicU64,
    compact_nanos: AtomicU64,
    legal_options: AtomicU64,
    mask_mismatches: AtomicU64,
}

impl ProbeStats {
    fn new() -> Self {
        Self {
            samples: AtomicU64::new(0),
            obs_v4_nanos: AtomicU64::new(0),
            obs_v3_nanos: AtomicU64::new(0),
            compact_nanos: AtomicU64::new(0),
            legal_options: AtomicU64::new(0),
            mask_mismatches: AtomicU64::new(0),
        }
    }
}

struct TimedTsumogiri {
    seat: Tsumogiri,
    sample_every: u64,
    seen: u64,
    stats: Arc<ProbeStats>,
}

impl Agent for TimedTsumogiri {
    fn name(&self) -> String {
        self.seat.name()
    }

    fn react(
        &mut self,
        log: &[EventExt],
        state: &PlayerState,
        invisible_state: Option<ndarray::Array2<f32>>,
    ) -> Result<EventExt> {
        self.seen += 1;
        if self.sample_every > 0 && self.seen.is_multiple_of(self.sample_every) {
            let t4 = Instant::now();
            let (_obs4, _mask4) = state.encode_obs(4, false);
            let d4 = t4.elapsed().as_nanos() as u64;
            let t3 = Instant::now();
            let (_obs3, mask3) = state.encode_obs(3, false);
            let d3 = t3.elapsed().as_nanos() as u64;
            let tc = Instant::now();
            let (_planes, _scalars, mask_compact) = state.encode_obs_compact(false);
            let dc = tc.elapsed().as_nanos() as u64;
            let legal = mask3.iter().filter(|v| **v).count() as u64;
            let mismatched = mask3
                .iter()
                .zip(mask_compact.iter())
                .filter(|(left, right)| left != right)
                .count() as u64;
            self.stats.samples.fetch_add(1, Ordering::Relaxed);
            self.stats.obs_v4_nanos.fetch_add(d4, Ordering::Relaxed);
            self.stats.obs_v3_nanos.fetch_add(d3, Ordering::Relaxed);
            self.stats.compact_nanos.fetch_add(dc, Ordering::Relaxed);
            self.stats.legal_options.fetch_add(legal, Ordering::Relaxed);
            self.stats.mask_mismatches.fetch_add(mismatched, Ordering::Relaxed);
        }
        self.seat.react(log, state, invisible_state)
    }
}

struct BatchOutcome {
    hanchans: u64,
    rank_counts: [u64; 4],
    scores_total: i64,
}

fn build_slots(game_count: u64) -> Vec<u8> {
    let mut slots = Vec::with_capacity((game_count * 4) as usize);
    for slot in 0..game_count * 4 {
        slots.push((slot % 4) as u8);
    }
    slots
}

fn run_batch(
    set_start: u64,
    set_count: u64,
    key: u64,
    sample_every: u64,
    stats: Arc<ProbeStats>,
) -> Result<BatchOutcome> {
    let game_count = set_count * 4;
    let mut seeds: Vec<(u64, u64)> = Vec::with_capacity(game_count as usize);
    let mut indexes: Vec<[Index; 4]> = Vec::with_capacity(game_count as usize);
    let mut game_slot = 0usize;
    for offset in 0..set_count {
        for _split in 0..4u64 {
            seeds.push((set_start + offset, key));
            let base = game_slot * 4;
            indexes.push([
                Index { agent_idx: 0, player_id_idx: base },
                Index { agent_idx: 0, player_id_idx: base + 1 },
                Index { agent_idx: 0, player_id_idx: base + 2 },
                Index { agent_idx: 0, player_id_idx: base + 3 },
            ]);
            game_slot += 1;
        }
    }

    let slots = build_slots(game_count);
    let agent = BatchifiedAgent::new(
        |id| {
            Ok(TimedTsumogiri {
                seat: Tsumogiri(id),
                sample_every,
                seen: 0,
                stats: Arc::clone(&stats),
            })
        },
        &slots,
    )?;
    let agents: &mut [Box<dyn BatchAgent>] = &mut [Box::new(agent)];

    let game = BatchGame::tenhou_hanchan(true);
    let results = game.run(agents, &indexes, &seeds)?;

    let mut rank_counts = [0u64; 4];
    let mut scores_total = 0i64;
    for result in &results {
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|left, right| {
            result.scores[*right]
                .cmp(&result.scores[*left])
                .then(left.cmp(right))
        });
        for (rank_slot, player) in order.into_iter().enumerate() {
            rank_counts[rank_slot] += 1;
            scores_total += result.scores[player] as i64;
        }
    }

    Ok(BatchOutcome {
        hanchans: results.len() as u64,
        rank_counts,
        scores_total,
    })
}

pub struct RiichiBenchReport {
    pub sets: u64,
    pub threads: u64,
    pub key: u64,
    pub sample_every: u64,
    pub wall_ms: f64,
    pub hanchans: u64,
    pub hanchan_per_second: f64,
    pub hanchan_per_hour: f64,
    pub decisions_per_second: f64,
    pub rank_counts: [u64; 4],
    pub average_rank: f64,
    pub encode_samples: u64,
    pub obs_v4_ms: f64,
    pub obs_v3_ms: f64,
    pub obs_compact_ms: f64,
    pub mask_mismatches: u64,
    pub average_legal_options: f64,
    pub scores_total: i64,
}

pub fn run_riichi_bench(
    sets: u64,
    threads: u64,
    key: u64,
    sample_every: u64,
) -> Result<RiichiBenchReport> {
    riichi::algo::shanten::ensure_init();
    riichi::algo::agari::ensure_init();

    let active_threads = threads.max(1).min(sets.max(1));
    let sets_per_thread = sets.div_ceil(active_threads);
    let stats = Arc::new(ProbeStats::new());

    let start = Instant::now();
    let outcomes = thread::scope(|scope| {
        let mut handles = Vec::new();
        for slot in 0..active_threads {
            let set_start = 1 + slot * sets_per_thread;
            let remaining = sets.saturating_sub(slot * sets_per_thread);
            let set_count = sets_per_thread.min(remaining);
            if set_count == 0 {
                continue;
            }
            let shared = Arc::clone(&stats);
            handles.push(scope.spawn(move || {
                run_batch(set_start, set_count, key, sample_every, shared)
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("bench thread panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;

    let mut hanchans = 0u64;
    let mut rank_counts = [0u64; 4];
    let mut scores_total = 0i64;
    for outcome in outcomes {
        hanchans += outcome.hanchans;
        scores_total += outcome.scores_total;
        for slot in 0..4 {
            rank_counts[slot] += outcome.rank_counts[slot];
        }
    }

    let seats = (hanchans * 4).max(1) as f64;
    let average_rank = (1..=4)
        .map(|rank| rank as f64 * rank_counts[(rank - 1) as usize] as f64)
        .sum::<f64>()
        / seats;
    let hanchan_per_second = hanchans as f64 / (wall_ms / 1000.0).max(1e-9);
    let hanchan_per_hour = hanchan_per_second * 3600.0;
    let decisions_per_second = hanchan_per_second * 640.0;

    let samples = stats.samples.load(Ordering::Relaxed);
    let obs_v4_ms = if samples > 0 {
        stats.obs_v4_nanos.load(Ordering::Relaxed) as f64 / samples as f64 / 1_000_000.0
    } else {
        0.0
    };
    let obs_v3_ms = if samples > 0 {
        stats.obs_v3_nanos.load(Ordering::Relaxed) as f64 / samples as f64 / 1_000_000.0
    } else {
        0.0
    };
    let obs_compact_ms = if samples > 0 {
        stats.compact_nanos.load(Ordering::Relaxed) as f64 / samples as f64 / 1_000_000.0
    } else {
        0.0
    };
    let mask_mismatches = stats.mask_mismatches.load(Ordering::Relaxed);
    let average_legal_options = if samples > 0 {
        stats.legal_options.load(Ordering::Relaxed) as f64 / samples as f64
    } else {
        0.0
    };

    Ok(RiichiBenchReport {
        sets,
        threads: active_threads,
        key,
        sample_every,
        wall_ms,
        hanchans,
        hanchan_per_second,
        hanchan_per_hour,
        decisions_per_second,
        rank_counts,
        average_rank,
        encode_samples: samples,
        obs_v4_ms,
        obs_v3_ms,
        obs_compact_ms,
        mask_mismatches,
        average_legal_options,
        scores_total,
    })
}

pub fn report_to_json(report: &RiichiBenchReport) -> String {
    format!(
        "{{\n  \"sets\": {},\n  \"threads\": {},\n  \"seed_key\": \"{:#x}\",\n  \"sample_every\": {},\n  \"wall_ms\": {:.1},\n  \"hanchans\": {},\n  \"hanchan_per_second\": {:.4},\n  \"hanchan_per_hour\": {:.1},\n  \"decisions_per_second_estimate\": {:.1},\n  \"rank_counts\": [{}, {}, {}, {}],\n  \"average_rank\": {:.4},\n  \"encode_samples\": {},\n  \"obs_v4_ms_per_decision\": {:.4},\n  \"obs_v3_ms_per_decision\": {:.4},\n  \"obs_compact_ms_per_decision\": {:.4},\n  \"mask_mismatches\": {},\n  \"average_legal_options\": {:.3},\n  \"scores_total\": {}\n}}",
        report.sets,
        report.threads,
        report.key,
        report.sample_every,
        report.wall_ms,
        report.hanchans,
        report.hanchan_per_second,
        report.hanchan_per_hour,
        report.decisions_per_second,
        report.rank_counts[0],
        report.rank_counts[1],
        report.rank_counts[2],
        report.rank_counts[3],
        report.average_rank,
        report.encode_samples,
        report.obs_v4_ms,
        report.obs_v3_ms,
        report.obs_compact_ms,
        report.mask_mismatches,
        report.average_legal_options,
        report.scores_total
    )
}
