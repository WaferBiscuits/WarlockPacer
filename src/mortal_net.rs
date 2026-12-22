// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow};
use candle_core::safetensors;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::sigmoid;

pub const MORTAL_CHANNELS: usize = 192;
pub const MORTAL_BLOCKS: usize = 40;
pub const MORTAL_PLANES: usize = 1012;
pub const MORTAL_TILES: usize = 34;
pub const MORTAL_SLOTS: usize = 46;

const TAIL_CHANNELS: usize = 32;
const BATCH_NORM_EPS: f64 = 1e-3;
const ILLEGAL_LOGIT: f64 = -1e30;
const STATE_MAGIC: &[u8; 8] = b"J4CSTAT1";

struct Affine {
    scale: Tensor,
    shift: Tensor,
}

impl Affine {
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let channels = self.scale.dim(0)?;
        Ok(x.broadcast_mul(&self.scale.reshape((1, channels, 1))?)?
            .broadcast_add(&self.shift.reshape((1, channels, 1))?)?)
    }
}

struct BlockWeights {
    norm_a: Affine,
    conv_a: Tensor,
    conv_a_bias: Tensor,
    conv_b: Tensor,
    attention_w0: Tensor,
    attention_b0: Tensor,
    attention_w1: Tensor,
    attention_b1: Tensor,
}

pub struct MortalNet {
    stem: Tensor,
    blocks: Vec<BlockWeights>,
    norm_tail: Affine,
    conv_tail: Tensor,
    conv_tail_bias: Tensor,
    linear_tail: Tensor,
    linear_tail_bias: Tensor,
    dqn: Tensor,
    dqn_bias: Tensor,
    param_count: usize,
}

fn lookup<'a>(map: &'a HashMap<String, Tensor>, key: &str) -> Result<&'a Tensor> {
    map.get(key).ok_or_else(|| anyhow!("missing tensor {key}"))
}

fn batch_norm(map: &HashMap<String, Tensor>, prefix: &str) -> Result<Affine> {
    let gamma = lookup(map, &format!("{prefix}.weight"))?;
    let beta = lookup(map, &format!("{prefix}.bias"))?;
    let mean = lookup(map, &format!("{prefix}.running_mean"))?;
    let var = lookup(map, &format!("{prefix}.running_var"))?;
    let scale = gamma.broadcast_div(&var.affine(1.0, BATCH_NORM_EPS)?.sqrt()?)?;
    let shift = beta.broadcast_sub(&mean.broadcast_mul(&scale)?)?;
    Ok(Affine { scale, shift })
}

fn conv_kernel(weight: &Tensor) -> Result<Tensor> {
    let (out_channels, in_channels, kernel) = weight.dims3()?;
    let merged = weight
        .transpose(1, 2)?
        .contiguous()?
        .reshape((out_channels, kernel * in_channels))?;
    Ok(merged.transpose(0, 1)?.contiguous()?)
}

fn linear_kernel(weight: &Tensor) -> Result<Tensor> {
    Ok(weight.transpose(0, 1)?.contiguous()?)
}

fn conv1d(x: &Tensor, kernel: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (batch, channels, length) = x.dims3()?;
    let pad = Tensor::zeros((batch, channels, 1), DType::F32, x.device())?;
    let padded = Tensor::cat(&[&pad, x, &pad], 2)?;
    let left = padded.narrow(2, 0, length)?;
    let center = padded.narrow(2, 1, length)?;
    let right = padded.narrow(2, 2, length)?;
    let columns = Tensor::cat(&[&left, &center, &right], 1)?.transpose(1, 2)?;
    let rows = columns.reshape((batch * length, 3 * channels))?;
    let out_channels = kernel.dim(1)?;
    let projected = rows.matmul(kernel)?;
    let out = projected
        .reshape((batch, length, out_channels))?
        .transpose(1, 2)?
        .contiguous()?;
    match bias {
        Some(values) => Ok(out.broadcast_add(&values.reshape((1, out_channels, 1))?)?),
        None => Ok(out),
    }
}

fn mish(x: &Tensor) -> Result<Tensor> {
    let inner = x.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    let softplus = x.relu()?.add(&inner)?;
    Ok(x.mul(&softplus.tanh()?)?)
}

fn elementwise_max(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let diff = left.broadcast_sub(right)?.abs()?;
    let sum = left.broadcast_add(right)?;
    Ok(sum.add(&diff)?.affine(0.5, 0.0)?)
}

fn amax_over_time(x: &Tensor) -> Result<Tensor> {
    let (batch, channels, length) = x.dims3()?;
    let mut acc = x.narrow(2, 0, 1)?.contiguous()?;
    for index in 1..length {
        acc = elementwise_max(&acc, &x.narrow(2, index, 1)?)?;
    }
    Ok(acc.reshape((batch, channels))?)
}

fn reduce_mean_over_time(x: &Tensor) -> Result<Tensor> {
    let (batch, channels, length) = x.dims3()?;
    Ok(x.sum_keepdim(2)?
        .affine(1.0 / length as f64, 0.0)?
        .reshape((batch, channels))?)
}

fn attention_gate(x: &Tensor, weights: &BlockWeights) -> Result<Tensor> {
    let mean = reduce_mean_over_time(x)?;
    let peak = amax_over_time(x)?;
    let mean = mish(&mean
        .matmul(&weights.attention_w0)?
        .broadcast_add(&weights.attention_b0)?)?
        .matmul(&weights.attention_w1)?
        .broadcast_add(&weights.attention_b1)?;
    let peak = mish(&peak
        .matmul(&weights.attention_w0)?
        .broadcast_add(&weights.attention_b0)?)?
        .matmul(&weights.attention_w1)?
        .broadcast_add(&weights.attention_b1)?;
    Ok(sigmoid(&(&mean + &peak)?)?)
}

fn channel_attention(x: &Tensor, weights: &BlockWeights) -> Result<Tensor> {
    let gate = attention_gate(x, weights)?;
    let (batch, channels, _length) = x.dims3()?;
    Ok(x.broadcast_mul(&gate.reshape((batch, channels, 1))?)?)
}

impl MortalNet {
    pub fn load(path: &Path) -> Result<Self> {
        let dev = Device::Cpu;
        let raw = safetensors::load(path, &dev)?;
        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(raw.len());
        for (key, tensor) in raw {
            if let Some(stripped) = key.strip_prefix("mortal.") {
                map.insert(stripped.to_string(), tensor);
            } else if let Some(stripped) = key.strip_prefix("dqn.") {
                map.insert(format!("dqn.{stripped}"), tensor);
            }
        }

        let stem = conv_kernel(lookup(&map, "encoder.net.0.weight")?)?;
        let mut blocks = Vec::with_capacity(MORTAL_BLOCKS);
        for index in 1..=MORTAL_BLOCKS {
            let prefix = format!("encoder.net.{index}");
            let norm_a = batch_norm(&map, &format!("{prefix}.res_unit.0"))?;
            let norm_b = batch_norm(&map, &format!("{prefix}.res_unit.3"))?;
            let conv_a_raw = lookup(&map, &format!("{prefix}.res_unit.2.weight"))?;
            let conv_a = conv_kernel(conv_a_raw)?;
            let folded = conv_a.broadcast_mul(&norm_b.scale.reshape((1, MORTAL_CHANNELS))?)?;
            let conv_a_bias = norm_b.shift.clone();
            let conv_b = conv_kernel(lookup(&map, &format!("{prefix}.res_unit.5.weight"))?)?;
            let attention_w0 = linear_kernel(lookup(&map, &format!("{prefix}.ca.shared_mlp.0.weight"))?)?;
            let attention_b0 = lookup(&map, &format!("{prefix}.ca.shared_mlp.0.bias"))?.clone();
            let attention_w1 = linear_kernel(lookup(&map, &format!("{prefix}.ca.shared_mlp.2.weight"))?)?;
            let attention_b1 = lookup(&map, &format!("{prefix}.ca.shared_mlp.2.bias"))?.clone();
            blocks.push(BlockWeights {
                norm_a,
                conv_a: folded,
                conv_a_bias,
                conv_b,
                attention_w0,
                attention_b0,
                attention_w1,
                attention_b1,
            });
        }

        let norm_tail = batch_norm(&map, "encoder.net.41")?;
        let conv_tail = conv_kernel(lookup(&map, "encoder.net.43.weight")?)?;
        let conv_tail_bias = lookup(&map, "encoder.net.43.bias")?.clone();
        let linear_tail = linear_kernel(lookup(&map, "encoder.net.46.weight")?)?;
        let linear_tail_bias = lookup(&map, "encoder.net.46.bias")?.clone();
        let dqn = linear_kernel(lookup(&map, "dqn.net.weight")?)?;
        let dqn_bias = lookup(&map, "dqn.net.bias")?.clone();

        let param_count = map
            .iter()
            .filter(|(key, _)| {
                !key.ends_with("running_mean")
                    && !key.ends_with("running_var")
                    && !key.ends_with("num_batches_tracked")
            })
            .map(|(_, tensor)| tensor.elem_count())
            .sum();

        Ok(Self {
            stem,
            blocks,
            norm_tail,
            conv_tail,
            conv_tail_bias,
            linear_tail,
            linear_tail_bias,
            dqn,
            dqn_bias,
            param_count,
        })
    }

    pub fn param_count(&self) -> usize {
        self.param_count
    }

    pub fn encode_stages(&self, obs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let mut hidden = conv1d(obs, &self.stem, None)?;
        let stem_out = hidden.clone();
        let mut first_block = hidden.clone();
        for (index, block) in self.blocks.iter().enumerate() {
            let branch = block.norm_a.apply(&hidden)?;
            let branch = mish(&branch)?;
            let branch = conv1d(&branch, &block.conv_a, Some(&block.conv_a_bias))?;
            let branch = mish(&branch)?;
            let branch = conv1d(&branch, &block.conv_b, None)?;
            let branch = channel_attention(&branch, block)?;
            hidden = (&hidden + &branch)?;
            if index == 0 {
                first_block = hidden.clone();
            }
        }
        let hidden = self.norm_tail.apply(&hidden)?;
        let hidden = mish(&hidden)?;
        let hidden = conv1d(&hidden, &self.conv_tail, Some(&self.conv_tail_bias))?;
        let hidden = mish(&hidden)?;
        let batch = hidden.dim(0)?;
        let flat = hidden.reshape((batch, TAIL_CHANNELS * MORTAL_TILES))?;
        let projected = flat
            .matmul(&self.linear_tail)?
            .broadcast_add(&self.linear_tail_bias)?;
        let phi = mish(&projected)?;
        Ok((stem_out, first_block, phi))
    }

    pub fn encode(&self, obs: &Tensor) -> Result<Tensor> {
        let (_, _, phi) = self.encode_stages(obs)?;
        Ok(phi)
    }

    pub fn block1_stats(&self, obs: &Tensor) -> Result<(Tensor, Tensor)> {
        let hidden = conv1d(obs, &self.stem, None)?;
        let block = self
            .blocks
            .first()
            .ok_or_else(|| anyhow!("model has no blocks"))?;
        let branch = block.norm_a.apply(&hidden)?;
        let branch = mish(&branch)?;
        let branch = conv1d(&branch, &block.conv_a, Some(&block.conv_a_bias))?;
        let branch = mish(&branch)?;
        let branch = conv1d(&branch, &block.conv_b, None)?;
        Ok((reduce_mean_over_time(&branch)?, amax_over_time(&branch)?))
    }

    pub fn block1_stages(&self, obs: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let hidden = conv1d(obs, &self.stem, None)?;
        let block = self
            .blocks
            .first()
            .ok_or_else(|| anyhow!("model has no blocks"))?;
        let branch = block.norm_a.apply(&hidden)?;
        let branch = mish(&branch)?;
        let branch = conv1d(&branch, &block.conv_a, Some(&block.conv_a_bias))?;
        let branch = mish(&branch)?;
        let branch = conv1d(&branch, &block.conv_b, None)?;
        let gate = attention_gate(&branch, block)?;
        let (batch, channels, _length) = branch.dims3()?;
        let gated = branch.broadcast_mul(&gate.reshape((batch, channels, 1))?)?;
        let merged = (&hidden + &gated)?;
        Ok((branch, gate, gated, merged))
    }

    pub fn q_values(&self, obs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let phi = self.encode(obs)?;
        let out = phi.matmul(&self.dqn)?.broadcast_add(&self.dqn_bias)?;
        let value = out.narrow(1, 0, 1)?;
        let advantage = out.narrow(1, 1, MORTAL_SLOTS)?;
        let legal_sum = advantage.broadcast_mul(mask)?.sum_keepdim(1)?;
        let legal_count = mask.sum_keepdim(1)?;
        let legal_mean = legal_sum.broadcast_div(&legal_count)?;
        let q = value.broadcast_add(&advantage)?.broadcast_sub(&legal_mean)?;
        let penalty = mask.affine(-1.0, 1.0)?.affine(ILLEGAL_LOGIT, 0.0)?;
        Ok(q.broadcast_add(&penalty)?)
    }
}

pub struct StateSet {
    pub count: usize,
    pub planes: Vec<f32>,
    pub masks: Vec<f32>,
}

impl StateSet {
    pub fn obs_tensor(&self, dev: &Device) -> Result<Tensor> {
        Ok(Tensor::from_vec(
            self.planes.clone(),
            (self.count, MORTAL_PLANES, MORTAL_TILES),
            dev,
        )?)
    }

    pub fn mask_tensor(&self, dev: &Device) -> Result<Tensor> {
        Ok(Tensor::from_vec(
            self.masks.clone(),
            (self.count, MORTAL_SLOTS),
            dev,
        )?)
    }

    pub fn write(&self, path: &Path) -> Result<u64> {
        let mut buffer = Vec::with_capacity(32 + self.planes.len() * 4 + self.masks.len() * 4);
        buffer.extend_from_slice(STATE_MAGIC);
        buffer.extend_from_slice(&(self.count as u32).to_le_bytes());
        buffer.extend_from_slice(&(MORTAL_PLANES as u32).to_le_bytes());
        buffer.extend_from_slice(&(MORTAL_TILES as u32).to_le_bytes());
        buffer.extend_from_slice(&(MORTAL_SLOTS as u32).to_le_bytes());
        for value in &self.planes {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.masks {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
        let mut file = File::create(path)?;
        file.write_all(&buffer)?;
        file.sync_all()?;
        Ok(buffer.len() as u64)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer)?;
        anyhow::ensure!(buffer.len() > 24, "state file truncated");
        anyhow::ensure!(&buffer[..8] == STATE_MAGIC, "state file magic mismatch");
        let count = u32::from_le_bytes(buffer[8..12].try_into().unwrap()) as usize;
        let planes = u32::from_le_bytes(buffer[12..16].try_into().unwrap()) as usize;
        let tiles = u32::from_le_bytes(buffer[16..20].try_into().unwrap()) as usize;
        let slots = u32::from_le_bytes(buffer[20..24].try_into().unwrap()) as usize;
        anyhow::ensure!(
            planes == MORTAL_PLANES && tiles == MORTAL_TILES && slots == MORTAL_SLOTS,
            "state file shape mismatch"
        );
        let plane_values = count * planes * tiles;
        let mask_values = count * slots;
        let expected = 24 + (plane_values + mask_values) * 4;
        anyhow::ensure!(buffer.len() == expected, "state file length mismatch");
        let mut offset = 24;
        let mut plane_vec = Vec::with_capacity(plane_values);
        for _ in 0..plane_values {
            plane_vec.push(f32::from_le_bytes(buffer[offset..offset + 4].try_into().unwrap()));
            offset += 4;
        }
        let mut mask_vec = Vec::with_capacity(mask_values);
        for _ in 0..mask_values {
            mask_vec.push(f32::from_le_bytes(buffer[offset..offset + 4].try_into().unwrap()));
            offset += 4;
        }
        Ok(Self {
            count,
            planes: plane_vec,
            masks: mask_vec,
        })
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = (*state)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

pub fn synthetic_states(count: usize, seed: u64) -> StateSet {
    let mut rng = seed;
    let plane_values = count * MORTAL_PLANES * MORTAL_TILES;
    let mut planes = Vec::with_capacity(plane_values);
    for _ in 0..plane_values {
        planes.push(if next_u64(&mut rng) % 9 < 3 { 1.0f32 } else { 0.0f32 });
    }
    let mask_values = count * MORTAL_SLOTS;
    let mut masks = Vec::with_capacity(mask_values);
    for _ in 0..count {
        let legal = 3 + (next_u64(&mut rng) % 10) as usize;
        let base = masks.len();
        for slot in 0..MORTAL_SLOTS {
            masks.push(if slot < legal { 1.0f32 } else { 0.0f32 });
        }
        for _ in 0..legal {
            let pick = (next_u64(&mut rng) % MORTAL_SLOTS as u64) as usize;
            masks[base + pick] = 1.0;
        }
    }
    StateSet {
        count,
        planes,
        masks,
    }
}

pub struct CheckReport {
    pub param_count: usize,
    pub states: usize,
    pub threads: usize,
    pub simd: String,
    pub reference_present: bool,
    pub legal_slot_max_abs_diff: f64,
    pub argmax_agreement: f64,
    pub stem_max_abs_diff: f64,
    pub resunit1_max_abs_diff: f64,
    pub mean1_max_abs_diff: f64,
    pub peak1_max_abs_diff: f64,
    pub gate1_max_abs_diff: f64,
    pub ca1_max_abs_diff: f64,
    pub block1_max_abs_diff: f64,
    pub phi_max_abs_diff: f64,
    pub conv_only_ms_per_state: f64,
    pub batch1_p50_ms: f64,
    pub batch1_p95_ms: f64,
    pub throughput_states_per_second: f64,
    pub encode_ms_per_state: f64,
}

fn load_flat_reference(path: &Path, expected: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    anyhow::ensure!(bytes.len() == expected * 4, "reference shape mismatch at {}", path.display());
    let mut values = Vec::with_capacity(expected);
    let mut offset = 0usize;
    for _ in 0..expected {
        values.push(f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()));
        offset += 4;
    }
    Ok(values)
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f64 {
    let mut worst = 0.0f64;
    for (a, b) in left.iter().zip(right.iter()) {
        let diff = (f64::from(*a) - f64::from(*b)).abs();
        if diff.is_finite() && diff > worst {
            worst = diff;
        }
    }
    worst
}

fn compare_q_values(q_values: &[f32], states: &StateSet, dir: &Path) -> Result<(f64, f64)> {
    let reference = load_flat_reference(&dir.join("torch_q.f32"), states.count * MORTAL_SLOTS)?;
    let mut legal_max = 0.0f64;
    let mut agreed = 0usize;
    for index in 0..states.count {
        let base = index * MORTAL_SLOTS;
        let ours = &q_values[base..base + MORTAL_SLOTS];
        for slot in 0..MORTAL_SLOTS {
            if states.masks[base + slot] <= 0.0 {
                continue;
            }
            let diff = (f64::from(reference[base + slot]) - f64::from(ours[slot])).abs();
            if diff.is_finite() && diff > legal_max {
                legal_max = diff;
            }
        }
        if argmax_legal(&reference, index, &states.masks) == argmax_legal_ours(ours, index, &states.masks)
        {
            agreed += 1;
        }
    }
    Ok((legal_max, agreed as f64 / states.count.max(1) as f64))
}

pub fn run_check_fast(
    states: &StateSet,
    weights: &Path,
    reference_dir: Option<&Path>,
    latency_samples: usize,
) -> Result<CheckReport> {
    let net = crate::mortal_fast::MortalFast::load(weights)?;
    let started = Instant::now();
    let (probe, q) = net.forward(&states.planes, &states.masks, states.count, true)?;
    let elapsed = started.elapsed().as_secs_f64();

    let mut legal_slot_max = 0.0f64;
    let mut agreement = 0.0f64;
    let mut reference_present = false;
    let mut stem_diff = 0.0f64;
    let mut resunit1_diff = 0.0f64;
    let mut gate1_diff = 0.0f64;
    let mut ca1_diff = 0.0f64;
    let mut block1_diff = 0.0f64;
    let mut phi_diff = 0.0f64;
    if let Some(dir) = reference_dir {
        let (legal, agree) = compare_q_values(&q, states, dir)?;
        legal_slot_max = legal;
        agreement = agree;
        let block_shape = states.count * MORTAL_CHANNELS * MORTAL_TILES;
        let stem_path = dir.join("torch_stem.f32");
        if stem_path.exists() {
            let reference_values = load_flat_reference(&stem_path, block_shape)?;
            let values = net.to_channel_major(&probe.stem, states.count, MORTAL_CHANNELS);
            stem_diff = max_abs_diff(&values, &reference_values);
        }
        let resunit_path = dir.join("torch_resunit1.f32");
        if resunit_path.exists() {
            let reference_values = load_flat_reference(&resunit_path, block_shape)?;
            let values = net.to_channel_major(&probe.resunit1, states.count, MORTAL_CHANNELS);
            resunit1_diff = max_abs_diff(&values, &reference_values);
        }
        let gate_path = dir.join("torch_gate1.f32");
        if gate_path.exists() {
            let reference_values = load_flat_reference(&gate_path, states.count * MORTAL_CHANNELS)?;
            gate1_diff = max_abs_diff(&probe.gate1, &reference_values);
        }
        let ca_path = dir.join("torch_ca1.f32");
        if ca_path.exists() {
            let reference_values = load_flat_reference(&ca_path, block_shape)?;
            let values = net.to_channel_major(&probe.ca1, states.count, MORTAL_CHANNELS);
            ca1_diff = max_abs_diff(&values, &reference_values);
        }
        let block_path = dir.join("torch_block1.f32");
        if block_path.exists() {
            let reference_values = load_flat_reference(&block_path, block_shape)?;
            let values = net.to_channel_major(&probe.block1, states.count, MORTAL_CHANNELS);
            block1_diff = max_abs_diff(&values, &reference_values);
        }
        let phi_path = dir.join("torch_phi.f32");
        if phi_path.exists() {
            let reference_values = load_flat_reference(&phi_path, states.count * 1024)?;
            phi_diff = max_abs_diff(&probe.phi, &reference_values);
        }
        reference_present = true;
    }

    let single_planes = &states.planes[..MORTAL_PLANES * MORTAL_TILES];
    let single_masks = &states.masks[..MORTAL_SLOTS];
    let mut latencies = Vec::with_capacity(latency_samples);
    for _ in 0..latency_samples.max(1) {
        let started = Instant::now();
        let _ = net.q_values(single_planes, single_masks, 1)?;
        latencies.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    latencies.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1)
        });

    Ok(CheckReport {
        param_count: 0,
        states: states.count,
        threads,
        simd: net.simd_name().to_string(),
        reference_present,
        legal_slot_max_abs_diff: legal_slot_max,
        argmax_agreement: agreement,
        stem_max_abs_diff: stem_diff,
        resunit1_max_abs_diff: resunit1_diff,
        mean1_max_abs_diff: 0.0,
        peak1_max_abs_diff: 0.0,
        gate1_max_abs_diff: gate1_diff,
        ca1_max_abs_diff: ca1_diff,
        block1_max_abs_diff: block1_diff,
        phi_max_abs_diff: phi_diff,
        conv_only_ms_per_state: net.time_convolutions(
            states.count * MORTAL_TILES,
            MORTAL_BLOCKS * 2,
        ) * 1000.0
            / states.count.max(1) as f64,
        batch1_p50_ms: percentile(&latencies, 0.5),
        batch1_p95_ms: percentile(&latencies, 0.95),
        throughput_states_per_second: states.count as f64 / elapsed.max(1e-9),
        encode_ms_per_state: elapsed * 1000.0 / states.count.max(1) as f64,
    })
}

fn argmax_legal(row: &[f32], index: usize, masks: &[f32]) -> usize {
    let mut best: Option<usize> = None;
    for slot in 0..MORTAL_SLOTS {
        if masks[index * MORTAL_SLOTS + slot] <= 0.0 {
            continue;
        }
        let value = row[index * MORTAL_SLOTS + slot];
        match best {
            None => best = Some(slot),
            Some(current) => {
                if value > row[index * MORTAL_SLOTS + current] {
                    best = Some(slot);
                }
            }
        }
    }
    best.unwrap_or(0)
}

fn argmax_legal_ours(row: &[f32], index: usize, masks: &[f32]) -> usize {
    let mut best: Option<usize> = None;
    for slot in 0..MORTAL_SLOTS {
        if masks[index * MORTAL_SLOTS + slot] <= 0.0 {
            continue;
        }
        match best {
            None => best = Some(slot),
            Some(current) => {
                if row[slot] > row[current] {
                    best = Some(slot);
                }
            }
        }
    }
    best.unwrap_or(0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

pub fn run_check(
    states: &StateSet,
    weights: &Path,
    reference_dir: Option<&Path>,
    latency_samples: usize,
) -> Result<CheckReport> {
    let dev = Device::Cpu;
    let net = MortalNet::load(weights)?;
    let obs = states.obs_tensor(&dev)?;
    let mask = states.mask_tensor(&dev)?;
    let q = net.q_values(&obs, &mask)?;
    let q_values = q.flatten_all()?.to_vec1::<f32>()?;

    let mut legal_slot_max = 0.0f64;
    let mut agreement = 0.0f64;
    let mut reference_present = false;
    let mut stem_diff = 0.0f64;
    let mut resunit1_diff = 0.0f64;
    let mut mean1_diff = 0.0f64;
    let mut peak1_diff = 0.0f64;
    let mut gate1_diff = 0.0f64;
    let mut ca1_diff = 0.0f64;
    let mut block1_diff = 0.0f64;
    let mut phi_diff = 0.0f64;

    if let Some(dir) = reference_dir {
        let (legal, agree) = compare_q_values(&q_values, states, dir)?;
        legal_slot_max = legal;
        agreement = agree;

        let (stem_out, first_block, phi) = net.encode_stages(&obs)?;
        let stem_values = stem_out.flatten_all()?.to_vec1::<f32>()?;
        let block_values = first_block.flatten_all()?.to_vec1::<f32>()?;
        let phi_values = phi.flatten_all()?.to_vec1::<f32>()?;

        let (mean1, peak1) = net.block1_stats(&obs)?;
        let mean1_values = mean1.flatten_all()?.to_vec1::<f32>()?;
        let peak1_values = peak1.flatten_all()?.to_vec1::<f32>()?;
        let (branch, gate, gated, merged) = net.block1_stages(&obs)?;
        let branch_values = branch.flatten_all()?.to_vec1::<f32>()?;
        let gate_values = gate.flatten_all()?.to_vec1::<f32>()?;
        let gated_values = gated.flatten_all()?.to_vec1::<f32>()?;
        let merged_values = merged.flatten_all()?.to_vec1::<f32>()?;

        let stem_path = dir.join("torch_stem.f32");
        if stem_path.exists() {
            let reference_values = load_flat_reference(&stem_path, states.count * MORTAL_CHANNELS * MORTAL_TILES)?;
            stem_diff = max_abs_diff(&stem_values, &reference_values);
        }
        let resunit_path = dir.join("torch_resunit1.f32");
        if resunit_path.exists() {
            let reference_values = load_flat_reference(&resunit_path, states.count * MORTAL_CHANNELS * MORTAL_TILES)?;
            resunit1_diff = max_abs_diff(&branch_values, &reference_values);
        }
        let mean_path = dir.join("torch_mean1.f32");
        if mean_path.exists() {
            let reference_values = load_flat_reference(&mean_path, states.count * MORTAL_CHANNELS)?;
            mean1_diff = max_abs_diff(&mean1_values, &reference_values);
        }
        let peak_path = dir.join("torch_max1.f32");
        if peak_path.exists() {
            let reference_values = load_flat_reference(&peak_path, states.count * MORTAL_CHANNELS)?;
            peak1_diff = max_abs_diff(&peak1_values, &reference_values);
        }
        let gate_path = dir.join("torch_gate1.f32");
        if gate_path.exists() {
            let reference_values = load_flat_reference(&gate_path, states.count * MORTAL_CHANNELS)?;
            gate1_diff = max_abs_diff(&gate_values, &reference_values);
        }
        let ca_path = dir.join("torch_ca1.f32");
        if ca_path.exists() {
            let reference_values = load_flat_reference(&ca_path, states.count * MORTAL_CHANNELS * MORTAL_TILES)?;
            ca1_diff = max_abs_diff(&gated_values, &reference_values);
        }
        let block_path = dir.join("torch_block1.f32");
        if block_path.exists() {
            let reference_values = load_flat_reference(&block_path, states.count * MORTAL_CHANNELS * MORTAL_TILES)?;
            block1_diff = max_abs_diff(&merged_values, &reference_values);
        }
        let phi_path = dir.join("torch_phi.f32");
        if phi_path.exists() {
            let reference_values = load_flat_reference(&phi_path, states.count * 1024)?;
            phi_diff = max_abs_diff(&phi_values, &reference_values);
        }
        reference_present = true;
    }

    let single_obs = obs.narrow(0, 0, 1)?;
    let single_mask = mask.narrow(0, 0, 1)?;
    let mut latencies = Vec::with_capacity(latency_samples);
    for _ in 0..latency_samples.max(1) {
        let started = Instant::now();
        let _ = net.q_values(&single_obs, &single_mask)?;
        latencies.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    latencies.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let started = Instant::now();
    let _ = net.encode(&obs)?;
    let encode_ms = started.elapsed().as_secs_f64() * 1000.0 / states.count.max(1) as f64;

    let started = Instant::now();
    let _ = net.q_values(&obs, &mask)?;
    let elapsed = started.elapsed().as_secs_f64();

    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1)
        });

    Ok(CheckReport {
        param_count: net.param_count(),
        states: states.count,
        threads,
        simd: "candle".to_string(),
        reference_present,
        legal_slot_max_abs_diff: legal_slot_max,
        argmax_agreement: agreement,
        stem_max_abs_diff: stem_diff,
        resunit1_max_abs_diff: resunit1_diff,
        mean1_max_abs_diff: mean1_diff,
        peak1_max_abs_diff: peak1_diff,
        gate1_max_abs_diff: gate1_diff,
        ca1_max_abs_diff: ca1_diff,
        block1_max_abs_diff: block1_diff,
        phi_max_abs_diff: phi_diff,
        conv_only_ms_per_state: 0.0,
        batch1_p50_ms: percentile(&latencies, 0.5),
        batch1_p95_ms: percentile(&latencies, 0.95),
        throughput_states_per_second: states.count as f64 / elapsed.max(1e-9),
        encode_ms_per_state: encode_ms,
    })
}

pub fn check_report_to_json(report: &CheckReport) -> String {
    format!(
        "{{\n  \"param_count\": {},\n  \"states\": {},\n  \"threads\": {},\n  \"simd\": \"{}\",\n  \"reference_present\": {},\n  \"legal_slot_max_abs_diff\": {:.6},\n  \"argmax_agreement\": {:.4},\n  \"stem_max_abs_diff\": {:.6},\n  \"resunit1_max_abs_diff\": {:.6},\n  \"mean1_max_abs_diff\": {:.6},\n  \"peak1_max_abs_diff\": {:.6},\n  \"gate1_max_abs_diff\": {:.6},\n  \"ca1_max_abs_diff\": {:.6},\n  \"block1_max_abs_diff\": {:.6},\n  \"phi_max_abs_diff\": {:.6},\n  \"conv_only_ms_per_state\": {:.3},\n  \"batch1_p50_ms\": {:.3},\n  \"batch1_p95_ms\": {:.3},\n  \"throughput_states_per_second\": {:.2},\n  \"encode_ms_per_state\": {:.3}\n}}",
        report.param_count,
        report.states,
        report.threads,
        report.simd,
        report.reference_present,
        report.legal_slot_max_abs_diff,
        report.argmax_agreement,
        report.stem_max_abs_diff,
        report.resunit1_max_abs_diff,
        report.mean1_max_abs_diff,
        report.peak1_max_abs_diff,
        report.gate1_max_abs_diff,
        report.ca1_max_abs_diff,
        report.block1_max_abs_diff,
        report.phi_max_abs_diff,
        report.conv_only_ms_per_state,
        report.batch1_p50_ms,
        report.batch1_p95_ms,
        report.throughput_states_per_second,
        report.encode_ms_per_state
    )
}

pub fn write_states(path: &Path, count: usize, seed: u64) -> Result<u64> {
    let states = synthetic_states(count, seed);
    states.write(path)
}

pub fn describe_states(path: &Path) -> Result<String> {
    let states = StateSet::read(path)?;
    let legal_total: f32 = states.masks.iter().sum();
    Ok(format!(
        "{{\"states\": {}, \"planes\": {}, \"tiles\": {}, \"slots\": {}, \"legal_slots_total\": {:.0}}}",
        states.count, MORTAL_PLANES, MORTAL_TILES, MORTAL_SLOTS, legal_total
    ))
}
