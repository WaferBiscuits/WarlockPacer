// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow};
use candle_core::{safetensors, Device, Tensor};
use rayon::prelude::*;

const CHANNELS: usize = 192;
const BLOCKS: usize = 40;
const PLANES: usize = 1012;
const TILES: usize = 34;
const PADDED_TILES: usize = TILES + 2;
const SLOTS: usize = 46;
const TAIL: usize = 32;
const HIDDEN_DIM: usize = 1024;
const ATTN_HIDDEN: usize = CHANNELS / 16;
const BATCH_NORM_EPS: f32 = 1e-3;
const PACK_N: usize = 32;
const PARALLEL_SAMPLE_THRESHOLD: usize = 4;

struct Affine {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct PackedConv {
    weights: Vec<f32>,
    in_channels: usize,
    out_channels: usize,
}

struct FastBlock {
    norm_a: Affine,
    conv_a: PackedConv,
    conv_a_bias: Vec<f32>,
    conv_b: PackedConv,
    attention_w0: Vec<f32>,
    attention_b0: Vec<f32>,
    attention_w1: Vec<f32>,
    attention_b1: Vec<f32>,
}

#[derive(Default)]
pub struct FastProbe {
    pub stem: Vec<f32>,
    pub resunit1: Vec<f32>,
    pub gate1: Vec<f32>,
    pub ca1: Vec<f32>,
    pub block1: Vec<f32>,
    pub phi: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Epilogue<'a> {
    None,
    BiasMish(&'a [f32]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Avx2,
    Avx512,
}

impl SimdLevel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    pub fn highest_available() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self::Avx512;
            }
            if supports_avx2() {
                return Self::Avx2;
            }
        }
        Self::Scalar
    }

    pub fn selected() -> Self {
        match std::env::var("JONG4C_SIMD").ok().as_deref() {
            Some("scalar") => Self::Scalar,
            Some("avx2") => Self::Avx2,
            Some("avx512") => Self::Avx512,
            _ => Self::highest_available(),
        }
    }

    fn resolve(self) -> Self {
        let highest = Self::highest_available();
        match self {
            Self::Scalar => Self::Scalar,
            Self::Avx512 if highest == Self::Avx512 => Self::Avx512,
            Self::Avx2 if highest != Self::Scalar => Self::Avx2,
            _ => highest,
        }
    }
}

fn supports_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub struct MortalFast {
    simd: SimdLevel,
    stem: PackedConv,
    blocks: Vec<FastBlock>,
    tail_norm: Affine,
    tail_conv: PackedConv,
    tail_conv_bias: Vec<f32>,
    tail_linear: Vec<f32>,
    tail_linear_bias: Vec<f32>,
    dqn: Vec<f32>,
    dqn_bias: Vec<f32>,
}

fn flat(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.flatten_all()?.to_vec1::<f32>()?)
}

fn gather(map: &HashMap<String, Tensor>, key: &str) -> Result<Vec<f32>> {
    flat(map.get(key).ok_or_else(|| anyhow!("missing {key}"))?)
}

fn pack_conv(raw: &[f32], out_channels: usize, in_channels: usize, scale: Option<&[f32]>) -> PackedConv {
    debug_assert_eq!(out_channels % PACK_N, 0);
    let n_tiles = out_channels / PACK_N;
    let k_total = 3 * in_channels;
    let mut weights = vec![0.0f32; n_tiles * k_total * PACK_N];
    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let tile_dst = &mut weights[n_tile * k_total * PACK_N..(n_tile + 1) * k_total * PACK_N];
        for tap in 0..3 {
            for in_ch in 0..in_channels {
                let k_idx = tap * in_channels + in_ch;
                let dst = &mut tile_dst[k_idx * PACK_N..(k_idx + 1) * PACK_N];
                for lane in 0..PACK_N {
                    let out_ch = out_base + lane;
                    let src = (out_ch * in_channels + in_ch) * 3 + tap;
                    let factor = match scale {
                        Some(values) => values[out_ch],
                        None => 1.0,
                    };
                    dst[lane] = raw[src] * factor;
                }
            }
        }
    }
    PackedConv {
        weights,
        in_channels,
        out_channels,
    }
}

fn reorder_linear_col_packed(raw: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    if out_dim % PACK_N == 0 {
        let n_tiles = out_dim / PACK_N;
        let mut out = vec![0.0f32; n_tiles * in_dim * PACK_N];
        for n_tile in 0..n_tiles {
            let out_base = n_tile * PACK_N;
            let dst_tile = &mut out[n_tile * in_dim * PACK_N..(n_tile + 1) * in_dim * PACK_N];
            for in_idx in 0..in_dim {
                let dst = &mut dst_tile[in_idx * PACK_N..(in_idx + 1) * PACK_N];
                for lane in 0..PACK_N {
                    dst[lane] = raw[(out_base + lane) * in_dim + in_idx];
                }
            }
        }
        return out;
    }
    let mut out = vec![0.0f32; out_dim * in_dim];
    for out_idx in 0..out_dim {
        for in_idx in 0..in_dim {
            out[in_idx * out_dim + out_idx] = raw[out_idx * in_dim + in_idx];
        }
    }
    out
}

fn pack_tail_linear(raw: &[f32]) -> Vec<f32> {
    let flat_dim = TAIL * TILES;
    let n_tiles = HIDDEN_DIM / PACK_N;
    let mut out = vec![0.0f32; n_tiles * flat_dim * PACK_N];
    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let dst_tile = &mut out[n_tile * flat_dim * PACK_N..(n_tile + 1) * flat_dim * PACK_N];
        for tile in 0..TILES {
            for ch in 0..TAIL {
                let k_idx = tile * TAIL + ch;
                let src_k = ch * TILES + tile;
                let dst = &mut dst_tile[k_idx * PACK_N..(k_idx + 1) * PACK_N];
                for lane in 0..PACK_N {
                    dst[lane] = raw[(out_base + lane) * flat_dim + src_k];
                }
            }
        }
    }
    out
}

fn reorder_linear_out_major(raw: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    raw[..out_dim * in_dim].to_vec()
}

fn affine_from(map: &HashMap<String, Tensor>, prefix: &str) -> Result<Affine> {
    let gamma = flat(map.get(&format!("{prefix}.weight")).ok_or_else(|| anyhow!("missing {prefix}.weight"))?)?;
    let beta = flat(map.get(&format!("{prefix}.bias")).ok_or_else(|| anyhow!("missing {prefix}.bias"))?)?;
    let mean = flat(map.get(&format!("{prefix}.running_mean")).ok_or_else(|| anyhow!("missing {prefix}.running_mean"))?)?;
    let var = flat(map.get(&format!("{prefix}.running_var")).ok_or_else(|| anyhow!("missing {prefix}.running_var"))?)?;
    let mut scale = Vec::with_capacity(gamma.len());
    let mut shift = Vec::with_capacity(gamma.len());
    for index in 0..gamma.len() {
        let factor = gamma[index] / (var[index] + BATCH_NORM_EPS).sqrt();
        scale.push(factor);
        shift.push(beta[index] - mean[index] * factor);
    }
    Ok(Affine { scale, shift })
}

struct SampleScratch {
    pad_a: Vec<f32>,
    pad_b: Vec<f32>,
    branch: Vec<f32>,
    tapered: Vec<f32>,
    phi: Vec<f32>,
    gate: [f32; CHANNELS],
    mean: [f32; CHANNELS],
    peak: [f32; CHANNELS],
    dqn_out: [f32; SLOTS + 1],
}

impl SampleScratch {
    fn new() -> Self {
        Self {
            pad_a: vec![0.0f32; PADDED_TILES * CHANNELS],
            pad_b: vec![0.0f32; PADDED_TILES * CHANNELS],
            branch: vec![0.0f32; TILES * CHANNELS],
            tapered: vec![0.0f32; TILES * TAIL],
            phi: vec![0.0f32; HIDDEN_DIM],
            gate: [0.0f32; CHANNELS],
            mean: [0.0f32; CHANNELS],
            peak: [0.0f32; CHANNELS],
            dqn_out: [0.0f32; SLOTS + 1],
        }
    }
}

impl MortalFast {
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_simd(path, SimdLevel::selected())
    }

    pub fn load_with_simd(path: &Path, level: SimdLevel) -> Result<Self> {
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

        let stem = pack_conv(&gather(&map, "encoder.net.0.weight")?, CHANNELS, PLANES, None);

        let mut blocks = Vec::with_capacity(BLOCKS);
        for index in 1..=BLOCKS {
            let prefix = format!("encoder.net.{index}");
            let norm_a = affine_from(&map, &format!("{prefix}.res_unit.0"))?;
            let norm_b = affine_from(&map, &format!("{prefix}.res_unit.3"))?;
            let conv_a = pack_conv(
                &gather(&map, &format!("{prefix}.res_unit.2.weight"))?,
                CHANNELS,
                CHANNELS,
                Some(&norm_b.scale),
            );
            let conv_a_bias = norm_b.shift;
            let conv_b = pack_conv(
                &gather(&map, &format!("{prefix}.res_unit.5.weight"))?,
                CHANNELS,
                CHANNELS,
                None,
            );
            let attention_w0 = reorder_linear_out_major(
                &gather(&map, &format!("{prefix}.ca.shared_mlp.0.weight"))?,
                ATTN_HIDDEN,
                CHANNELS,
            );
            let attention_b0 = gather(&map, &format!("{prefix}.ca.shared_mlp.0.bias"))?;
            let attention_w1 = reorder_linear_col_packed(
                &gather(&map, &format!("{prefix}.ca.shared_mlp.2.weight"))?,
                CHANNELS,
                ATTN_HIDDEN,
            );
            let attention_b1 = gather(&map, &format!("{prefix}.ca.shared_mlp.2.bias"))?;
            blocks.push(FastBlock {
                norm_a,
                conv_a,
                conv_a_bias,
                conv_b,
                attention_w0,
                attention_b0,
                attention_w1,
                attention_b1,
            });
        }

        let tail_norm = affine_from(&map, "encoder.net.41")?;
        let tail_conv = pack_conv(&gather(&map, "encoder.net.43.weight")?, TAIL, CHANNELS, None);
        let tail_conv_bias = gather(&map, "encoder.net.43.bias")?;
        let tail_linear = pack_tail_linear(&gather(&map, "encoder.net.46.weight")?);
        let tail_linear_bias = gather(&map, "encoder.net.46.bias")?;
        let dqn = reorder_linear_out_major(&gather(&map, "dqn.net.weight")?, SLOTS + 1, HIDDEN_DIM);
        let dqn_bias = gather(&map, "dqn.net.bias")?;

        Ok(Self {
            simd: level.resolve(),
            stem,
            blocks,
            tail_norm,
            tail_conv,
            tail_conv_bias,
            tail_linear,
            tail_linear_bias,
            dqn,
            dqn_bias,
        })
    }

    pub fn simd_name(&self) -> &'static str {
        self.simd.name()
    }

    fn transpose_sample(&self, obs_sample: &[f32], padded_out: &mut [f32]) {
        padded_out[..PLANES].fill(0.0);
        padded_out[(TILES + 1) * PLANES..PADDED_TILES * PLANES].fill(0.0);
        for tile in 0..TILES {
            let dst = &mut padded_out[(tile + 1) * PLANES..(tile + 2) * PLANES];
            for plane in 0..PLANES {
                dst[plane] = obs_sample[plane * TILES + tile];
            }
        }
    }

    fn norm_mish_to_padded(&self, src: &[f32], dst: &mut [f32], affine: &Affine) {
        dst[..CHANNELS].fill(0.0);
        dst[(TILES + 1) * CHANNELS..PADDED_TILES * CHANNELS].fill(0.0);
        let body = &mut dst[CHANNELS..(TILES + 1) * CHANNELS];
        match self.simd {
            SimdLevel::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    norm_mish_avx512(src, body, &affine.scale, &affine.shift, CHANNELS);
                }
            }
            SimdLevel::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    norm_mish_avx2(src, body, &affine.scale, &affine.shift, CHANNELS);
                }
            }
            SimdLevel::Scalar => norm_mish_scalar(src, body, &affine.scale, &affine.shift, CHANNELS),
        }
    }

    fn conv1d_direct(&self, padded_in: &[f32], conv: &PackedConv, out: &mut [f32], epilogue: Epilogue<'_>) {
        match self.simd {
            SimdLevel::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    conv1d_direct_avx512(padded_in, conv, out, epilogue);
                }
            }
            SimdLevel::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    conv1d_direct_avx2(padded_in, conv, out, epilogue);
                }
            }
            SimdLevel::Scalar => conv1d_direct_scalar(padded_in, conv, out, epilogue),
        }
    }

    fn apply_channel_attention(&self, block: &FastBlock, scratch: &mut SampleScratch, hidden: &mut [f32]) {
        let branch = &scratch.branch;
        let mean = &mut scratch.mean;
        let peak = &mut scratch.peak;
        mean.fill(0.0);
        peak.fill(f32::NEG_INFINITY);
        for tile in 0..TILES {
            let row = &branch[tile * CHANNELS..(tile + 1) * CHANNELS];
            for ch in 0..CHANNELS {
                let v = row[ch];
                mean[ch] += v;
                if v > peak[ch] {
                    peak[ch] = v;
                }
            }
        }
        let inv = 1.0 / TILES as f32;
        for ch in 0..CHANNELS {
            mean[ch] *= inv;
        }

        let mut gate = [0.0f32; CHANNELS];
        for source in [&*mean, &*peak] {
            let mut mid = [0.0f32; ATTN_HIDDEN];
            for unit in 0..ATTN_HIDDEN {
                let w = &block.attention_w0[unit * CHANNELS..(unit + 1) * CHANNELS];
                let mut sum = block.attention_b0[unit];
                for ch in 0..CHANNELS {
                    sum += w[ch] * source[ch];
                }
                mid[unit] = mish_exact(sum);
            }
            let mut out_idx = 0usize;
            for n_tile in 0..(CHANNELS / PACK_N) {
                let tile_w = &block.attention_w1[n_tile * ATTN_HIDDEN * PACK_N..(n_tile + 1) * ATTN_HIDDEN * PACK_N];
                for lane in 0..PACK_N {
                    let mut sum = block.attention_b1[out_idx + lane];
                    for unit in 0..ATTN_HIDDEN {
                        sum += tile_w[unit * PACK_N + lane] * mid[unit];
                    }
                    gate[out_idx + lane] += sum;
                }
                out_idx += PACK_N;
            }
        }
        for ch in 0..CHANNELS {
            gate[ch] = sigmoid_scalar(gate[ch]);
        }
        scratch.gate = gate;

        for tile in 0..TILES {
            let h_row = &mut hidden[tile * CHANNELS..(tile + 1) * CHANNELS];
            let b_row = &branch[tile * CHANNELS..(tile + 1) * CHANNELS];
            for ch in 0..CHANNELS {
                h_row[ch] += b_row[ch] * gate[ch];
            }
        }
    }

    fn run_block_for_sample(
        &self,
        block: &FastBlock,
        hidden: &mut [f32],
        scratch: &mut SampleScratch,
        probe: Option<&mut FastProbe>,
    ) {
        self.norm_mish_to_padded(hidden, &mut scratch.pad_a, &block.norm_a);
        scratch.pad_b[..CHANNELS].fill(0.0);
        scratch.pad_b[(TILES + 1) * CHANNELS..PADDED_TILES * CHANNELS].fill(0.0);
        self.conv1d_direct(
            &scratch.pad_a,
            &block.conv_a,
            &mut scratch.pad_b[CHANNELS..(TILES + 1) * CHANNELS],
            Epilogue::BiasMish(&block.conv_a_bias),
        );
        self.conv1d_direct(
            &scratch.pad_b,
            &block.conv_b,
            &mut scratch.branch,
            Epilogue::None,
        );
        if let Some(p) = probe {
            p.resunit1.copy_from_slice(&scratch.branch);
            self.apply_channel_attention(block, scratch, hidden);
            p.gate1.copy_from_slice(&scratch.gate);
            for tile in 0..TILES {
                for ch in 0..CHANNELS {
                    let idx = tile * CHANNELS + ch;
                    p.ca1[idx] = scratch.branch[idx] * scratch.gate[ch];
                }
            }
            p.block1.copy_from_slice(hidden);
        } else {
            self.apply_channel_attention(block, scratch, hidden);
        }
    }

    fn run_tail_for_sample(
        &self,
        hidden: &[f32],
        mask: &[f32],
        scratch: &mut SampleScratch,
        q_out: &mut [f32],
    ) {
        self.norm_mish_to_padded(hidden, &mut scratch.pad_a, &self.tail_norm);
        self.conv1d_direct(
            &scratch.pad_a,
            &self.tail_conv,
            &mut scratch.tapered,
            Epilogue::BiasMish(&self.tail_conv_bias),
        );
        let flat_dim = TAIL * TILES;
        match self.simd {
            SimdLevel::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gemv_packed_bias_mish_avx512(
                        &scratch.tapered,
                        &self.tail_linear,
                        &self.tail_linear_bias,
                        &mut scratch.phi,
                        flat_dim,
                        HIDDEN_DIM,
                    );
                }
            }
            SimdLevel::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gemv_packed_bias_mish_avx2(
                        &scratch.tapered,
                        &self.tail_linear,
                        &self.tail_linear_bias,
                        &mut scratch.phi,
                        flat_dim,
                        HIDDEN_DIM,
                    );
                }
            }
            SimdLevel::Scalar => gemv_packed_bias_mish_scalar(
                &scratch.tapered,
                &self.tail_linear,
                &self.tail_linear_bias,
                &mut scratch.phi,
                flat_dim,
                HIDDEN_DIM,
            ),
        }

        for out_idx in 0..(SLOTS + 1) {
            let row = &self.dqn[out_idx * HIDDEN_DIM..(out_idx + 1) * HIDDEN_DIM];
            scratch.dqn_out[out_idx] =
                self.dqn_bias[out_idx] + dot_product(row, &scratch.phi, self.simd);
        }

        let value = scratch.dqn_out[0];
        let mut legal_sum = 0.0f32;
        let mut legal_count = 0.0f32;
        for slot in 0..SLOTS {
            if mask[slot] > 0.0 {
                legal_sum += scratch.dqn_out[1 + slot];
                legal_count += 1.0;
            }
        }
        let legal_mean = legal_sum / legal_count.max(1.0);
        for slot in 0..SLOTS {
            q_out[slot] = if mask[slot] > 0.0 {
                value + scratch.dqn_out[1 + slot] - legal_mean
            } else {
                -1e30
            };
        }
    }

    pub fn q_values(&self, obs: &[f32], mask: &[f32], batch: usize) -> Result<Vec<f32>> {
        let (_, q) = self.forward(obs, mask, batch, false)?;
        Ok(q)
    }

    pub fn forward(
        &self,
        obs: &[f32],
        mask: &[f32],
        batch: usize,
        probe: bool,
    ) -> Result<(FastProbe, Vec<f32>)> {
        anyhow::ensure!(obs.len() == batch * PLANES * TILES, "observation shape mismatch");
        anyhow::ensure!(mask.len() == batch * SLOTS, "mask shape mismatch");

        let sample_act = TILES * CHANNELS;
        let mut hiddens = vec![0.0f32; batch * sample_act];
        let mut q = vec![0.0f32; batch * SLOTS];

        if !probe && batch < PARALLEL_SAMPLE_THRESHOLD {
            let mut stem_pad = vec![0.0f32; PADDED_TILES * PLANES];
            let mut scratch = SampleScratch::new();
            for sample in 0..batch {
                let obs_slice = &obs[sample * PLANES * TILES..(sample + 1) * PLANES * TILES];
                let h_slice = &mut hiddens[sample * sample_act..(sample + 1) * sample_act];
                self.transpose_sample(obs_slice, &mut stem_pad);
                self.conv1d_direct(&stem_pad, &self.stem, h_slice, Epilogue::None);
                for block in &self.blocks {
                    self.run_block_for_sample(block, h_slice, &mut scratch, None);
                }
                let mask_slice = &mask[sample * SLOTS..(sample + 1) * SLOTS];
                let q_slice = &mut q[sample * SLOTS..(sample + 1) * SLOTS];
                self.run_tail_for_sample(h_slice, mask_slice, &mut scratch, q_slice);
            }
            return Ok((FastProbe::default(), q));
        }

        let mut report = FastProbe::default();
        if probe {
            report.stem = vec![0.0f32; batch * sample_act];
            report.resunit1 = vec![0.0f32; batch * sample_act];
            report.gate1 = vec![0.0f32; batch * CHANNELS];
            report.ca1 = vec![0.0f32; batch * sample_act];
            report.block1 = vec![0.0f32; batch * sample_act];
            report.phi = vec![0.0f32; batch * HIDDEN_DIM];
        }

        hiddens
            .par_chunks_mut(sample_act)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; PADDED_TILES * PLANES],
                |stem_pad, (sample, h_slice)| {
                    let obs_slice = &obs[sample * PLANES * TILES..(sample + 1) * PLANES * TILES];
                    self.transpose_sample(obs_slice, stem_pad);
                    self.conv1d_direct(stem_pad, &self.stem, h_slice, Epilogue::None);
                },
            );

        if probe {
            report.stem.copy_from_slice(&hiddens);
        }

        for (block_index, block) in self.blocks.iter().enumerate() {
            if probe && block_index == 0 {
                let mut scratch = SampleScratch::new();
                let mut first_probe = FastProbe {
                    resunit1: vec![0.0f32; sample_act],
                    gate1: vec![0.0f32; CHANNELS],
                    ca1: vec![0.0f32; sample_act],
                    block1: vec![0.0f32; sample_act],
                    ..FastProbe::default()
                };
                for sample in 0..batch {
                    let h_slice = &mut hiddens[sample * sample_act..(sample + 1) * sample_act];
                    self.run_block_for_sample(block, h_slice, &mut scratch, Some(&mut first_probe));
                    report.resunit1[sample * sample_act..(sample + 1) * sample_act]
                        .copy_from_slice(&first_probe.resunit1);
                    report.gate1[sample * CHANNELS..(sample + 1) * CHANNELS]
                        .copy_from_slice(&first_probe.gate1);
                    report.ca1[sample * sample_act..(sample + 1) * sample_act]
                        .copy_from_slice(&first_probe.ca1);
                    report.block1[sample * sample_act..(sample + 1) * sample_act]
                        .copy_from_slice(&first_probe.block1);
                }
            } else {
                hiddens.par_chunks_mut(sample_act).for_each_init(
                    SampleScratch::new,
                    |scratch, h_slice| {
                        self.run_block_for_sample(block, h_slice, scratch, None);
                    },
                );
            }
        }

        if probe {
            let mut scratch = SampleScratch::new();
            for sample in 0..batch {
                let h_slice = &hiddens[sample * sample_act..(sample + 1) * sample_act];
                let mask_slice = &mask[sample * SLOTS..(sample + 1) * SLOTS];
                let q_slice = &mut q[sample * SLOTS..(sample + 1) * SLOTS];
                self.run_tail_for_sample(h_slice, mask_slice, &mut scratch, q_slice);
                report.phi[sample * HIDDEN_DIM..(sample + 1) * HIDDEN_DIM]
                    .copy_from_slice(&scratch.phi);
            }
        } else {
            q.par_chunks_mut(SLOTS).enumerate().for_each_init(
                SampleScratch::new,
                |scratch, (sample, q_slice)| {
                    let h_slice = &hiddens[sample * sample_act..(sample + 1) * sample_act];
                    let mask_slice = &mask[sample * SLOTS..(sample + 1) * SLOTS];
                    self.run_tail_for_sample(h_slice, mask_slice, scratch, q_slice);
                },
            );
        }

        Ok((report, q))
    }

    pub fn time_convolutions(&self, rows: usize, repetitions: usize) -> f64 {
        let batch = (rows / TILES).max(1);
        let sample_act = TILES * CHANNELS;
        let conv = &self.blocks[0].conv_b;
        let input = vec![0.5f32; batch * PADDED_TILES * CHANNELS];
        let mut output = vec![0.0f32; batch * sample_act];
        let started = Instant::now();
        for _ in 0..repetitions {
            output
                .par_chunks_mut(sample_act)
                .enumerate()
                .for_each(|(sample, out_slice)| {
                    let in_slice =
                        &input[sample * PADDED_TILES * CHANNELS..(sample + 1) * PADDED_TILES * CHANNELS];
                    self.conv1d_direct(in_slice, conv, out_slice, Epilogue::None);
                });
        }
        std::hint::black_box(&output);
        started.elapsed().as_secs_f64()
    }

    pub fn to_channel_major(&self, values: &[f32], batch: usize, channels: usize) -> Vec<f32> {
        let rows = batch * TILES;
        let mut out = vec![0.0f32; rows * channels];
        for sample in 0..batch {
            for channel in 0..channels {
                for tile in 0..TILES {
                    out[(sample * channels + channel) * TILES + tile] =
                        values[(sample * TILES + tile) * channels + channel];
                }
            }
        }
        out
    }
}

#[inline]
fn mish_exact(value: f32) -> f32 {
    if value >= 16.0 {
        return value;
    }
    if value <= -16.0 {
        return 0.0;
    }
    let softplus = value.max(0.0) + ((-value.abs()).exp() + 1.0).ln();
    value * softplus.tanh()
}

#[inline]
fn sigmoid_scalar(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn dot_product(a: &[f32], b: &[f32], simd: SimdLevel) -> f32 {
    match simd {
        SimdLevel::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                return dot_product_avx512(a, b);
            }
        }
        SimdLevel::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                return dot_product_avx2(a, b);
            }
        }
        SimdLevel::Scalar => {}
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_product_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_reduce_add_ps, _mm512_setzero_ps};
    let len = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i + 16)), _mm512_loadu_ps(b.as_ptr().add(i + 16)), acc1);
        i += 32;
    }
    let mut sum = _mm512_reduce_add_ps(std::arch::x86_64::_mm512_add_ps(acc0, acc1));
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};
    let len = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), _mm256_add_ps(acc0, acc1));
    let mut sum = buf.iter().sum::<f32>();
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

fn norm_mish_scalar(src: &[f32], dst: &mut [f32], scale: &[f32], shift: &[f32], channels: usize) {
    for tile in 0..TILES {
        let base = tile * channels;
        for ch in 0..channels {
            dst[base + ch] = mish_exact(src[base + ch] * scale[ch] + shift[ch]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn mish_vec_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_x = _mm256_andnot_ps(sign_mask, x);
    let neg_abs = _mm256_sub_ps(zero, abs_x);
    let t = _mm256_max_ps(neg_abs, _mm256_set1_ps(-80.0));
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let r = _mm256_mul_ps(t, log2e);
    let k_f = _mm256_round_ps(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let f = _mm256_sub_ps(r, k_f);
    let mut p = _mm256_set1_ps(0.00015403530);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0013333558));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009618129));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550411));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931472));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0));
    let k_i = _mm256_cvtps_epi32(k_f);
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(k_i, _mm256_set1_epi32(127)), 23);
    let scale = _mm256_castsi256_ps(exp_bits);
    let u = _mm256_mul_ps(p, scale);
    let two_u = _mm256_add_ps(u, u);
    let u2 = _mm256_mul_ps(u, u);
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let two_u2 = _mm256_add_ps(u2, u2);
    let num_pos = _mm256_add_ps(one, two_u);
    let den_pos = _mm256_add_ps(num_pos, two_u2);
    let num_neg = _mm256_add_ps(u2, two_u);
    let den_neg = _mm256_add_ps(num_neg, two);
    let is_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
    let num = _mm256_blendv_ps(num_pos, num_neg, is_neg);
    let den = _mm256_blendv_ps(den_pos, den_neg, is_neg);
    _mm256_mul_ps(x, _mm256_div_ps(num, den))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mish_vec_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let abs_x = _mm512_abs_ps(x);
    let neg_abs = _mm512_sub_ps(zero, abs_x);
    let t = _mm512_max_ps(neg_abs, _mm512_set1_ps(-80.0));
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let r = _mm512_mul_ps(t, log2e);
    let k_f = _mm512_roundscale_ps(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let f = _mm512_sub_ps(r, k_f);
    let mut p = _mm512_set1_ps(0.00015403530);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.0013333558));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.009618129));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.05550411));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.2402265));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.6931472));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0));
    let k_i = _mm512_cvtps_epi32(k_f);
    let exp_bits = _mm512_slli_epi32(_mm512_add_epi32(k_i, _mm512_set1_epi32(127)), 23);
    let scale = _mm512_castsi512_ps(exp_bits);
    let u = _mm512_mul_ps(p, scale);
    let two_u = _mm512_add_ps(u, u);
    let u2 = _mm512_mul_ps(u, u);
    let one = _mm512_set1_ps(1.0);
    let two = _mm512_set1_ps(2.0);
    let two_u2 = _mm512_add_ps(u2, u2);
    let num_pos = _mm512_add_ps(one, two_u);
    let den_pos = _mm512_add_ps(num_pos, two_u2);
    let num_neg = _mm512_add_ps(u2, two_u);
    let den_neg = _mm512_add_ps(num_neg, two);
    let is_neg = _mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ);
    let num = _mm512_mask_blend_ps(is_neg, num_pos, num_neg);
    let den = _mm512_mask_blend_ps(is_neg, den_pos, den_neg);
    _mm512_mul_ps(x, _mm512_div_ps(num, den))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_mish_avx2(src: &[f32], dst: &mut [f32], scale: &[f32], shift: &[f32], channels: usize) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    for tile in 0..TILES {
        let base = tile * channels;
        let mut ch = 0usize;
        while ch + 8 <= channels {
            let x = _mm256_loadu_ps(src.as_ptr().add(base + ch));
            let s = _mm256_loadu_ps(scale.as_ptr().add(ch));
            let b = _mm256_loadu_ps(shift.as_ptr().add(ch));
            let y = mish_vec_avx2(_mm256_fmadd_ps(x, s, b));
            _mm256_storeu_ps(dst.as_mut_ptr().add(base + ch), y);
            ch += 8;
        }
        while ch < channels {
            dst[base + ch] = mish_exact(src[base + ch] * scale[ch] + shift[ch]);
            ch += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn norm_mish_avx512(src: &[f32], dst: &mut [f32], scale: &[f32], shift: &[f32], channels: usize) {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_storeu_ps};
    for tile in 0..TILES {
        let base = tile * channels;
        let mut ch = 0usize;
        while ch + 16 <= channels {
            let x = _mm512_loadu_ps(src.as_ptr().add(base + ch));
            let s = _mm512_loadu_ps(scale.as_ptr().add(ch));
            let b = _mm512_loadu_ps(shift.as_ptr().add(ch));
            let y = mish_vec_avx512(_mm512_fmadd_ps(x, s, b));
            _mm512_storeu_ps(dst.as_mut_ptr().add(base + ch), y);
            ch += 16;
        }
        while ch < channels {
            dst[base + ch] = mish_exact(src[base + ch] * scale[ch] + shift[ch]);
            ch += 1;
        }
    }
}

fn conv1d_direct_scalar(padded_in: &[f32], conv: &PackedConv, out: &mut [f32], epilogue: Epilogue<'_>) {
    let in_ch = conv.in_channels;
    let out_ch = conv.out_channels;
    let n_tiles = out_ch / PACK_N;
    let k_total = 3 * in_ch;
    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let w_tile = &conv.weights[n_tile * k_total * PACK_N..(n_tile + 1) * k_total * PACK_N];
        for t in 0..TILES {
            let mut acc = [0.0f32; PACK_N];
            for tap in 0..3 {
                let in_row = &padded_in[(t + tap) * in_ch..(t + tap + 1) * in_ch];
                let w_tap = &w_tile[tap * in_ch * PACK_N..(tap + 1) * in_ch * PACK_N];
                for c in 0..in_ch {
                    let a = in_row[c];
                    let w = &w_tap[c * PACK_N..(c + 1) * PACK_N];
                    for lane in 0..PACK_N {
                        acc[lane] += a * w[lane];
                    }
                }
            }
            let dst = &mut out[t * out_ch + out_base..t * out_ch + out_base + PACK_N];
            match epilogue {
                Epilogue::None => dst.copy_from_slice(&acc),
                Epilogue::BiasMish(bias) => {
                    let b = &bias[out_base..out_base + PACK_N];
                    for lane in 0..PACK_N {
                        dst[lane] = mish_exact(acc[lane] + b[lane]);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv1d_direct_avx2(padded_in: &[f32], conv: &PackedConv, out: &mut [f32], epilogue: Epilogue<'_>) {
    use std::arch::x86_64::*;
    let in_ch = conv.in_channels;
    let out_ch = conv.out_channels;
    let n_tiles = out_ch / PACK_N;
    let k_total = 3 * in_ch;
    let in_ptr = padded_in.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let w_tile = conv.weights.as_ptr().add(n_tile * k_total * PACK_N);
        for half in 0..2usize {
            let col_off = out_base + half * 16;
            let w_col = half * 16;
            let mut t = 0usize;
            while t + 6 <= TILES {
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a20 = _mm256_setzero_ps();
                let mut a21 = _mm256_setzero_ps();
                let mut a30 = _mm256_setzero_ps();
                let mut a31 = _mm256_setzero_ps();
                let mut a40 = _mm256_setzero_ps();
                let mut a41 = _mm256_setzero_ps();
                let mut a50 = _mm256_setzero_ps();
                let mut a51 = _mm256_setzero_ps();
                for tap in 0..3usize {
                    let row_base = in_ptr.add((t + tap) * in_ch);
                    let w_tap = w_tile.add(tap * in_ch * PACK_N + w_col);
                    for c in 0..in_ch {
                        let w_ptr = w_tap.add(c * PACK_N);
                        let b0 = _mm256_loadu_ps(w_ptr);
                        let b1 = _mm256_loadu_ps(w_ptr.add(8));
                        let v0 = _mm256_broadcast_ss(&*row_base.add(c));
                        let v1 = _mm256_broadcast_ss(&*row_base.add(in_ch + c));
                        let v2 = _mm256_broadcast_ss(&*row_base.add(2 * in_ch + c));
                        let v3 = _mm256_broadcast_ss(&*row_base.add(3 * in_ch + c));
                        let v4 = _mm256_broadcast_ss(&*row_base.add(4 * in_ch + c));
                        let v5 = _mm256_broadcast_ss(&*row_base.add(5 * in_ch + c));
                        a00 = _mm256_fmadd_ps(v0, b0, a00);
                        a01 = _mm256_fmadd_ps(v0, b1, a01);
                        a10 = _mm256_fmadd_ps(v1, b0, a10);
                        a11 = _mm256_fmadd_ps(v1, b1, a11);
                        a20 = _mm256_fmadd_ps(v2, b0, a20);
                        a21 = _mm256_fmadd_ps(v2, b1, a21);
                        a30 = _mm256_fmadd_ps(v3, b0, a30);
                        a31 = _mm256_fmadd_ps(v3, b1, a31);
                        a40 = _mm256_fmadd_ps(v4, b0, a40);
                        a41 = _mm256_fmadd_ps(v4, b1, a41);
                        a50 = _mm256_fmadd_ps(v5, b0, a50);
                        a51 = _mm256_fmadd_ps(v5, b1, a51);
                    }
                }
                match epilogue {
                    Epilogue::None => {}
                    Epilogue::BiasMish(bias) => {
                        let b0 = _mm256_loadu_ps(bias.as_ptr().add(col_off));
                        let b1 = _mm256_loadu_ps(bias.as_ptr().add(col_off + 8));
                        a00 = mish_vec_avx2(_mm256_add_ps(a00, b0));
                        a01 = mish_vec_avx2(_mm256_add_ps(a01, b1));
                        a10 = mish_vec_avx2(_mm256_add_ps(a10, b0));
                        a11 = mish_vec_avx2(_mm256_add_ps(a11, b1));
                        a20 = mish_vec_avx2(_mm256_add_ps(a20, b0));
                        a21 = mish_vec_avx2(_mm256_add_ps(a21, b1));
                        a30 = mish_vec_avx2(_mm256_add_ps(a30, b0));
                        a31 = mish_vec_avx2(_mm256_add_ps(a31, b1));
                        a40 = mish_vec_avx2(_mm256_add_ps(a40, b0));
                        a41 = mish_vec_avx2(_mm256_add_ps(a41, b1));
                        a50 = mish_vec_avx2(_mm256_add_ps(a50, b0));
                        a51 = mish_vec_avx2(_mm256_add_ps(a51, b1));
                    }
                }
                _mm256_storeu_ps(out_ptr.add(t * out_ch + col_off), a00);
                _mm256_storeu_ps(out_ptr.add(t * out_ch + col_off + 8), a01);
                _mm256_storeu_ps(out_ptr.add((t + 1) * out_ch + col_off), a10);
                _mm256_storeu_ps(out_ptr.add((t + 1) * out_ch + col_off + 8), a11);
                _mm256_storeu_ps(out_ptr.add((t + 2) * out_ch + col_off), a20);
                _mm256_storeu_ps(out_ptr.add((t + 2) * out_ch + col_off + 8), a21);
                _mm256_storeu_ps(out_ptr.add((t + 3) * out_ch + col_off), a30);
                _mm256_storeu_ps(out_ptr.add((t + 3) * out_ch + col_off + 8), a31);
                _mm256_storeu_ps(out_ptr.add((t + 4) * out_ch + col_off), a40);
                _mm256_storeu_ps(out_ptr.add((t + 4) * out_ch + col_off + 8), a41);
                _mm256_storeu_ps(out_ptr.add((t + 5) * out_ch + col_off), a50);
                _mm256_storeu_ps(out_ptr.add((t + 5) * out_ch + col_off + 8), a51);
                t += 6;
            }
            if t + 4 == TILES {
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a20 = _mm256_setzero_ps();
                let mut a21 = _mm256_setzero_ps();
                let mut a30 = _mm256_setzero_ps();
                let mut a31 = _mm256_setzero_ps();
                for tap in 0..3usize {
                    let row_base = in_ptr.add((t + tap) * in_ch);
                    let w_tap = w_tile.add(tap * in_ch * PACK_N + w_col);
                    for c in 0..in_ch {
                        let w_ptr = w_tap.add(c * PACK_N);
                        let b0 = _mm256_loadu_ps(w_ptr);
                        let b1 = _mm256_loadu_ps(w_ptr.add(8));
                        let v0 = _mm256_broadcast_ss(&*row_base.add(c));
                        let v1 = _mm256_broadcast_ss(&*row_base.add(in_ch + c));
                        let v2 = _mm256_broadcast_ss(&*row_base.add(2 * in_ch + c));
                        let v3 = _mm256_broadcast_ss(&*row_base.add(3 * in_ch + c));
                        a00 = _mm256_fmadd_ps(v0, b0, a00);
                        a01 = _mm256_fmadd_ps(v0, b1, a01);
                        a10 = _mm256_fmadd_ps(v1, b0, a10);
                        a11 = _mm256_fmadd_ps(v1, b1, a11);
                        a20 = _mm256_fmadd_ps(v2, b0, a20);
                        a21 = _mm256_fmadd_ps(v2, b1, a21);
                        a30 = _mm256_fmadd_ps(v3, b0, a30);
                        a31 = _mm256_fmadd_ps(v3, b1, a31);
                    }
                }
                match epilogue {
                    Epilogue::None => {}
                    Epilogue::BiasMish(bias) => {
                        let b0 = _mm256_loadu_ps(bias.as_ptr().add(col_off));
                        let b1 = _mm256_loadu_ps(bias.as_ptr().add(col_off + 8));
                        a00 = mish_vec_avx2(_mm256_add_ps(a00, b0));
                        a01 = mish_vec_avx2(_mm256_add_ps(a01, b1));
                        a10 = mish_vec_avx2(_mm256_add_ps(a10, b0));
                        a11 = mish_vec_avx2(_mm256_add_ps(a11, b1));
                        a20 = mish_vec_avx2(_mm256_add_ps(a20, b0));
                        a21 = mish_vec_avx2(_mm256_add_ps(a21, b1));
                        a30 = mish_vec_avx2(_mm256_add_ps(a30, b0));
                        a31 = mish_vec_avx2(_mm256_add_ps(a31, b1));
                    }
                }
                _mm256_storeu_ps(out_ptr.add(t * out_ch + col_off), a00);
                _mm256_storeu_ps(out_ptr.add(t * out_ch + col_off + 8), a01);
                _mm256_storeu_ps(out_ptr.add((t + 1) * out_ch + col_off), a10);
                _mm256_storeu_ps(out_ptr.add((t + 1) * out_ch + col_off + 8), a11);
                _mm256_storeu_ps(out_ptr.add((t + 2) * out_ch + col_off), a20);
                _mm256_storeu_ps(out_ptr.add((t + 2) * out_ch + col_off + 8), a21);
                _mm256_storeu_ps(out_ptr.add((t + 3) * out_ch + col_off), a30);
                _mm256_storeu_ps(out_ptr.add((t + 3) * out_ch + col_off + 8), a31);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn conv1d_direct_avx512(padded_in: &[f32], conv: &PackedConv, out: &mut [f32], epilogue: Epilogue<'_>) {
    use std::arch::x86_64::*;
    let in_ch = conv.in_channels;
    let out_ch = conv.out_channels;
    let n_tiles = out_ch / PACK_N;
    let k_total = 3 * in_ch;
    let in_ptr = padded_in.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let w_tile = conv.weights.as_ptr().add(n_tile * k_total * PACK_N);
        let mut t = 0usize;
        while t + 8 <= TILES {
            let mut a00 = _mm512_setzero_ps();
            let mut a01 = _mm512_setzero_ps();
            let mut a10 = _mm512_setzero_ps();
            let mut a11 = _mm512_setzero_ps();
            let mut a20 = _mm512_setzero_ps();
            let mut a21 = _mm512_setzero_ps();
            let mut a30 = _mm512_setzero_ps();
            let mut a31 = _mm512_setzero_ps();
            let mut a40 = _mm512_setzero_ps();
            let mut a41 = _mm512_setzero_ps();
            let mut a50 = _mm512_setzero_ps();
            let mut a51 = _mm512_setzero_ps();
            let mut a60 = _mm512_setzero_ps();
            let mut a61 = _mm512_setzero_ps();
            let mut a70 = _mm512_setzero_ps();
            let mut a71 = _mm512_setzero_ps();
            for tap in 0..3usize {
                let row_base = in_ptr.add((t + tap) * in_ch);
                let w_tap = w_tile.add(tap * in_ch * PACK_N);
                for c in 0..in_ch {
                    let w_ptr = w_tap.add(c * PACK_N);
                    let b0 = _mm512_loadu_ps(w_ptr);
                    let b1 = _mm512_loadu_ps(w_ptr.add(16));
                    let v0 = _mm512_set1_ps(*row_base.add(c));
                    let v1 = _mm512_set1_ps(*row_base.add(in_ch + c));
                    let v2 = _mm512_set1_ps(*row_base.add(2 * in_ch + c));
                    let v3 = _mm512_set1_ps(*row_base.add(3 * in_ch + c));
                    let v4 = _mm512_set1_ps(*row_base.add(4 * in_ch + c));
                    let v5 = _mm512_set1_ps(*row_base.add(5 * in_ch + c));
                    let v6 = _mm512_set1_ps(*row_base.add(6 * in_ch + c));
                    let v7 = _mm512_set1_ps(*row_base.add(7 * in_ch + c));
                    a00 = _mm512_fmadd_ps(v0, b0, a00);
                    a01 = _mm512_fmadd_ps(v0, b1, a01);
                    a10 = _mm512_fmadd_ps(v1, b0, a10);
                    a11 = _mm512_fmadd_ps(v1, b1, a11);
                    a20 = _mm512_fmadd_ps(v2, b0, a20);
                    a21 = _mm512_fmadd_ps(v2, b1, a21);
                    a30 = _mm512_fmadd_ps(v3, b0, a30);
                    a31 = _mm512_fmadd_ps(v3, b1, a31);
                    a40 = _mm512_fmadd_ps(v4, b0, a40);
                    a41 = _mm512_fmadd_ps(v4, b1, a41);
                    a50 = _mm512_fmadd_ps(v5, b0, a50);
                    a51 = _mm512_fmadd_ps(v5, b1, a51);
                    a60 = _mm512_fmadd_ps(v6, b0, a60);
                    a61 = _mm512_fmadd_ps(v6, b1, a61);
                    a70 = _mm512_fmadd_ps(v7, b0, a70);
                    a71 = _mm512_fmadd_ps(v7, b1, a71);
                }
            }
            match epilogue {
                Epilogue::None => {}
                Epilogue::BiasMish(bias) => {
                    let b0 = _mm512_loadu_ps(bias.as_ptr().add(out_base));
                    let b1 = _mm512_loadu_ps(bias.as_ptr().add(out_base + 16));
                    a00 = mish_vec_avx512(_mm512_add_ps(a00, b0));
                    a01 = mish_vec_avx512(_mm512_add_ps(a01, b1));
                    a10 = mish_vec_avx512(_mm512_add_ps(a10, b0));
                    a11 = mish_vec_avx512(_mm512_add_ps(a11, b1));
                    a20 = mish_vec_avx512(_mm512_add_ps(a20, b0));
                    a21 = mish_vec_avx512(_mm512_add_ps(a21, b1));
                    a30 = mish_vec_avx512(_mm512_add_ps(a30, b0));
                    a31 = mish_vec_avx512(_mm512_add_ps(a31, b1));
                    a40 = mish_vec_avx512(_mm512_add_ps(a40, b0));
                    a41 = mish_vec_avx512(_mm512_add_ps(a41, b1));
                    a50 = mish_vec_avx512(_mm512_add_ps(a50, b0));
                    a51 = mish_vec_avx512(_mm512_add_ps(a51, b1));
                    a60 = mish_vec_avx512(_mm512_add_ps(a60, b0));
                    a61 = mish_vec_avx512(_mm512_add_ps(a61, b1));
                    a70 = mish_vec_avx512(_mm512_add_ps(a70, b0));
                    a71 = mish_vec_avx512(_mm512_add_ps(a71, b1));
                }
            }
            _mm512_storeu_ps(out_ptr.add(t * out_ch + out_base), a00);
            _mm512_storeu_ps(out_ptr.add(t * out_ch + out_base + 16), a01);
            _mm512_storeu_ps(out_ptr.add((t + 1) * out_ch + out_base), a10);
            _mm512_storeu_ps(out_ptr.add((t + 1) * out_ch + out_base + 16), a11);
            _mm512_storeu_ps(out_ptr.add((t + 2) * out_ch + out_base), a20);
            _mm512_storeu_ps(out_ptr.add((t + 2) * out_ch + out_base + 16), a21);
            _mm512_storeu_ps(out_ptr.add((t + 3) * out_ch + out_base), a30);
            _mm512_storeu_ps(out_ptr.add((t + 3) * out_ch + out_base + 16), a31);
            _mm512_storeu_ps(out_ptr.add((t + 4) * out_ch + out_base), a40);
            _mm512_storeu_ps(out_ptr.add((t + 4) * out_ch + out_base + 16), a41);
            _mm512_storeu_ps(out_ptr.add((t + 5) * out_ch + out_base), a50);
            _mm512_storeu_ps(out_ptr.add((t + 5) * out_ch + out_base + 16), a51);
            _mm512_storeu_ps(out_ptr.add((t + 6) * out_ch + out_base), a60);
            _mm512_storeu_ps(out_ptr.add((t + 6) * out_ch + out_base + 16), a61);
            _mm512_storeu_ps(out_ptr.add((t + 7) * out_ch + out_base), a70);
            _mm512_storeu_ps(out_ptr.add((t + 7) * out_ch + out_base + 16), a71);
            t += 8;
        }
        if t + 2 == TILES {
            let mut a00 = _mm512_setzero_ps();
            let mut a01 = _mm512_setzero_ps();
            let mut a10 = _mm512_setzero_ps();
            let mut a11 = _mm512_setzero_ps();
            for tap in 0..3usize {
                let row_base = in_ptr.add((t + tap) * in_ch);
                let w_tap = w_tile.add(tap * in_ch * PACK_N);
                for c in 0..in_ch {
                    let w_ptr = w_tap.add(c * PACK_N);
                    let b0 = _mm512_loadu_ps(w_ptr);
                    let b1 = _mm512_loadu_ps(w_ptr.add(16));
                    let v0 = _mm512_set1_ps(*row_base.add(c));
                    let v1 = _mm512_set1_ps(*row_base.add(in_ch + c));
                    a00 = _mm512_fmadd_ps(v0, b0, a00);
                    a01 = _mm512_fmadd_ps(v0, b1, a01);
                    a10 = _mm512_fmadd_ps(v1, b0, a10);
                    a11 = _mm512_fmadd_ps(v1, b1, a11);
                }
            }
            match epilogue {
                Epilogue::None => {}
                Epilogue::BiasMish(bias) => {
                    let b0 = _mm512_loadu_ps(bias.as_ptr().add(out_base));
                    let b1 = _mm512_loadu_ps(bias.as_ptr().add(out_base + 16));
                    a00 = mish_vec_avx512(_mm512_add_ps(a00, b0));
                    a01 = mish_vec_avx512(_mm512_add_ps(a01, b1));
                    a10 = mish_vec_avx512(_mm512_add_ps(a10, b0));
                    a11 = mish_vec_avx512(_mm512_add_ps(a11, b1));
                }
            }
            _mm512_storeu_ps(out_ptr.add(t * out_ch + out_base), a00);
            _mm512_storeu_ps(out_ptr.add(t * out_ch + out_base + 16), a01);
            _mm512_storeu_ps(out_ptr.add((t + 1) * out_ch + out_base), a10);
            _mm512_storeu_ps(out_ptr.add((t + 1) * out_ch + out_base + 16), a11);
        }
    }
}

fn gemv_packed_bias_mish_scalar(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    out: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
    let n_tiles = out_dim / PACK_N;
    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let w_tile = &weights[n_tile * in_dim * PACK_N..(n_tile + 1) * in_dim * PACK_N];
        let mut acc = [0.0f32; PACK_N];
        for k in 0..in_dim {
            let a = input[k];
            let w = &w_tile[k * PACK_N..(k + 1) * PACK_N];
            for lane in 0..PACK_N {
                acc[lane] += a * w[lane];
            }
        }
        for lane in 0..PACK_N {
            out[out_base + lane] = mish_exact(acc[lane] + bias[out_base + lane]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_packed_bias_mish_avx2(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    out: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
    use std::arch::x86_64::*;
    let n_tiles = out_dim / PACK_N;
    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let w_tile = weights.as_ptr().add(n_tile * in_dim * PACK_N);
        let mut a0 = _mm256_loadu_ps(bias.as_ptr().add(out_base));
        let mut a1 = _mm256_loadu_ps(bias.as_ptr().add(out_base + 8));
        let mut a2 = _mm256_loadu_ps(bias.as_ptr().add(out_base + 16));
        let mut a3 = _mm256_loadu_ps(bias.as_ptr().add(out_base + 24));
        for k in 0..in_dim {
            let v = _mm256_broadcast_ss(&*input.as_ptr().add(k));
            let w = w_tile.add(k * PACK_N);
            a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w), a0);
            a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w.add(8)), a1);
            a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w.add(16)), a2);
            a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w.add(24)), a3);
        }
        _mm256_storeu_ps(out.as_mut_ptr().add(out_base), mish_vec_avx2(a0));
        _mm256_storeu_ps(out.as_mut_ptr().add(out_base + 8), mish_vec_avx2(a1));
        _mm256_storeu_ps(out.as_mut_ptr().add(out_base + 16), mish_vec_avx2(a2));
        _mm256_storeu_ps(out.as_mut_ptr().add(out_base + 24), mish_vec_avx2(a3));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gemv_packed_bias_mish_avx512(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    out: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
    use std::arch::x86_64::*;
    let n_tiles = out_dim / PACK_N;
    for n_tile in 0..n_tiles {
        let out_base = n_tile * PACK_N;
        let w_tile = weights.as_ptr().add(n_tile * in_dim * PACK_N);
        let mut a0 = _mm512_loadu_ps(bias.as_ptr().add(out_base));
        let mut a1 = _mm512_loadu_ps(bias.as_ptr().add(out_base + 16));
        for k in 0..in_dim {
            let v = _mm512_set1_ps(*input.as_ptr().add(k));
            let w = w_tile.add(k * PACK_N);
            a0 = _mm512_fmadd_ps(v, _mm512_loadu_ps(w), a0);
            a1 = _mm512_fmadd_ps(v, _mm512_loadu_ps(w.add(16)), a1);
        }
        _mm512_storeu_ps(out.as_mut_ptr().add(out_base), mish_vec_avx512(a0));
        _mm512_storeu_ps(out.as_mut_ptr().add(out_base + 16), mish_vec_avx512(a1));
    }
}
