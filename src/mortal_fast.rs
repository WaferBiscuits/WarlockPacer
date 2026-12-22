// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, anyhow};
use candle_core::{safetensors, Device, Tensor};
use rayon::prelude::*;

const CHANNELS: usize = 192;
const BLOCKS: usize = 40;
const PLANES: usize = 1012;
const TILES: usize = 34;
const SLOTS: usize = 46;
const TAIL: usize = 32;
const BATCH_NORM_EPS: f32 = 1e-3;
const TABLE_LIMIT: f32 = 16.0;
const TABLE_STEP: f32 = 512.0;
const TABLE_SIZE: usize = 16384;

struct Affine {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct FastBlock {
    norm_a: Affine,
    conv_a: Vec<f32>,
    conv_a_bias: Vec<f32>,
    conv_b: Vec<f32>,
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

pub struct MortalFast {
    mish_table: Vec<f32>,
    stem: Vec<f32>,
    blocks: Vec<FastBlock>,
    tail_norm: Affine,
    tail_conv: Vec<f32>,
    tail_conv_bias: Vec<f32>,
    tail_linear: Vec<f32>,
    tail_linear_bias: Vec<f32>,
    dqn: Vec<f32>,
    dqn_bias: Vec<f32>,
}

fn flat(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.flatten_all()?.to_vec1::<f32>()?)
}

fn reorder_conv(raw: &[f32], out_channels: usize, in_channels: usize, kernel: usize) -> Vec<f32> {
    let mut reordered = vec![0.0f32; kernel * in_channels * out_channels];
    for out_index in 0..out_channels {
        for tap in 0..kernel {
            for in_index in 0..in_channels {
                let source = (out_index * in_channels + in_index) * kernel + tap;
                reordered[(tap * in_channels + in_index) * out_channels + out_index] = raw[source];
            }
        }
    }
    reordered
}

fn reorder_linear(raw: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut reordered = vec![0.0f32; out_dim * in_dim];
    for out_index in 0..out_dim {
        for in_index in 0..in_dim {
            reordered[in_index * out_dim + out_index] = raw[out_index * in_dim + in_index];
        }
    }
    reordered
}

fn reorder_tail_linear(raw: &[f32]) -> Vec<f32> {
    let out_dim = 1024usize;
    let flat_dim = TAIL * TILES;
    let mut reordered = vec![0.0f32; out_dim * flat_dim];
    for out_index in 0..out_dim {
        for tile in 0..TILES {
            for channel in 0..TAIL {
                let our_index = tile * TAIL + channel;
                let source = out_index * flat_dim + channel * TILES + tile;
                reordered[our_index * out_dim + out_index] = raw[source];
            }
        }
    }
    reordered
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

fn gather(map: &HashMap<String, Tensor>, key: &str) -> Result<Vec<f32>> {
    flat(map.get(key).ok_or_else(|| anyhow!("missing {key}"))?)
}

impl MortalFast {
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

        let stem = reorder_conv(&gather(&map, "encoder.net.0.weight")?, CHANNELS, PLANES, 3);

        let mut blocks = Vec::with_capacity(BLOCKS);
        for index in 1..=BLOCKS {
            let prefix = format!("encoder.net.{index}");
            let norm_a = affine_from(&map, &format!("{prefix}.res_unit.0"))?;
            let norm_b = affine_from(&map, &format!("{prefix}.res_unit.3"))?;
            let conv_a_raw = reorder_conv(
                &gather(&map, &format!("{prefix}.res_unit.2.weight"))?,
                CHANNELS,
                CHANNELS,
                3,
            );
            let mut conv_a = conv_a_raw;
            for out_index in 0..CHANNELS {
                let factor = norm_b.scale[out_index];
                for tap in 0..3 {
                    for in_index in 0..CHANNELS {
                        conv_a[(tap * CHANNELS + in_index) * CHANNELS + out_index] *= factor;
                    }
                }
            }
            let conv_a_bias = norm_b.shift.clone();
            let conv_b = reorder_conv(
                &gather(&map, &format!("{prefix}.res_unit.5.weight"))?,
                CHANNELS,
                CHANNELS,
                3,
            );
            let attention_w0 = reorder_linear(
                &gather(&map, &format!("{prefix}.ca.shared_mlp.0.weight"))?,
                CHANNELS / 16,
                CHANNELS,
            );
            let attention_b0 = gather(&map, &format!("{prefix}.ca.shared_mlp.0.bias"))?;
            let attention_w1 = reorder_linear(
                &gather(&map, &format!("{prefix}.ca.shared_mlp.2.weight"))?,
                CHANNELS,
                CHANNELS / 16,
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
        let tail_conv = reorder_conv(&gather(&map, "encoder.net.43.weight")?, TAIL, CHANNELS, 3);
        let tail_conv_bias = gather(&map, "encoder.net.43.bias")?;
        let tail_linear = reorder_tail_linear(&gather(&map, "encoder.net.46.weight")?);
        let tail_linear_bias = gather(&map, "encoder.net.46.bias")?;
        let dqn = reorder_linear(&gather(&map, "dqn.net.weight")?, SLOTS + 1, 1024);
        let dqn_bias = gather(&map, "dqn.net.bias")?;

        let mut mish_table = Vec::with_capacity(TABLE_SIZE + 1);
        for index in 0..=TABLE_SIZE {
            let x = -TABLE_LIMIT + index as f32 / TABLE_STEP;
            mish_table.push(mish_exact(x));
        }

        Ok(Self {
            mish_table,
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

    fn transpose_input(&self, obs: &[f32], batch: usize) -> Vec<f32> {
        let rows = batch * TILES;
        let mut out = vec![0.0f32; rows * PLANES];
        out.par_chunks_mut(32 * PLANES).enumerate().for_each(|(chunk_index, block)| {
            let base_row = chunk_index * 32;
            let rows_here = block.len() / PLANES;
            for local in 0..rows_here {
                let row = base_row + local;
                let tile = row % TILES;
                let sample = row / TILES;
                let destination = &mut block[local * PLANES..(local + 1) * PLANES];
                for plane in 0..PLANES {
                    destination[plane] = obs[(sample * PLANES + plane) * TILES + tile];
                }
            }
        });
        out
    }

    fn im2col(&self, x: &[f32], rows: usize, channels: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * 3 * channels];
        let chunk_rows = 32;
        out.par_chunks_mut(chunk_rows * 3 * channels).enumerate().for_each(|(chunk_index, block)| {
            let base_row = chunk_index * chunk_rows;
            let rows_here = block.len() / (3 * channels);
            for local in 0..rows_here {
                let row = base_row + local;
                let sample = row / TILES;
                let tile = (row % TILES) as isize;
                let destination = &mut block[local * 3 * channels..(local + 1) * 3 * channels];
                for tap in 0..3isize {
                    let source_tile = tile + tap - 1;
                    let slot = &mut destination[tap as usize * channels..(tap as usize + 1) * channels];
                    if source_tile < 0 || source_tile >= TILES as isize {
                        slot.fill(0.0);
                    } else {
                        let source_row = sample * TILES + source_tile as usize;
                        slot.copy_from_slice(&x[source_row * channels..(source_row + 1) * channels]);
                    }
                }
            }
        });
        out
    }

    fn gemm(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
        let rows_per_tile = 8usize;
        let depth_panel = 32usize;
        out.fill(0.0);
        let mut depth_start = 0usize;
        while depth_start < k {
            let depth_count = depth_panel.min(k - depth_start);
            out.par_chunks_mut(rows_per_tile * n).enumerate().for_each(|(chunk_index, block)| {
                let base_row = chunk_index * rows_per_tile;
                let rows_here = block.len() / n;
                accumulate_tile(a, b, block, base_row, rows_here, n, k, depth_start, depth_count);
            });
            depth_start += depth_count;
        }
    }

    fn apply_affine(&self, values: &mut [f32], affine: &Affine, channels: usize) {
        values.par_chunks_mut(2048).enumerate().for_each(|(chunk_index, block)| {
            let base = chunk_index * 2048;
            for (offset, value) in block.iter_mut().enumerate() {
                let channel = (base + offset) % channels;
                *value = *value * affine.scale[channel] + affine.shift[channel];
            }
        });
    }

    fn add_bias(&self, values: &mut [f32], bias: &[f32], channels: usize) {
        values.par_chunks_mut(2048).enumerate().for_each(|(chunk_index, block)| {
            let base = chunk_index * 2048;
            for (offset, value) in block.iter_mut().enumerate() {
                let channel = (base + offset) % channels;
                *value += bias[channel];
            }
        });
    }

    fn conv(&self, x: &[f32], rows: usize, in_channels: usize, kernel: &[f32], out_channels: usize) -> Vec<f32> {
        let columns = self.im2col(x, rows, in_channels);
        let mut out = vec![0.0f32; rows * out_channels];
        self.gemm(&columns, kernel, &mut out, rows, out_channels, 3 * in_channels);
        out
    }

    fn channel_gate(&self, values: &[f32], batch: usize, block: &FastBlock) -> Vec<f32> {
        let hidden = CHANNELS / 16;
        (0..batch)
            .into_par_iter()
            .map(|sample| {
                let base = sample * TILES;
                let mut mean = vec![0.0f32; CHANNELS];
                let mut peak = vec![f32::NEG_INFINITY; CHANNELS];
                for tile in 0..TILES {
                    let row = &values[(base + tile) * CHANNELS..(base + tile + 1) * CHANNELS];
                    for channel in 0..CHANNELS {
                        let value = row[channel];
                        mean[channel] += value;
                        if value > peak[channel] {
                            peak[channel] = value;
                        }
                    }
                }
                let factor = 1.0 / TILES as f32;
                for channel in 0..CHANNELS {
                    mean[channel] *= factor;
                }
                let mut gate = vec![0.0f32; CHANNELS];
                for source in [&mean, &peak] {
                    let mut first = vec![0.0f32; hidden];
                    for unit in 0..hidden {
                        let mut sum = block.attention_b0[unit];
                        for channel in 0..CHANNELS {
                            sum += block.attention_w0[channel * hidden + unit] * source[channel];
                        }
                        first[unit] = mish_table_lookup(&self.mish_table, sum);
                    }
                    for channel in 0..CHANNELS {
                        let mut sum = block.attention_b1[channel];
                        for unit in 0..hidden {
                            sum += block.attention_w1[unit * CHANNELS + channel] * first[unit];
                        }
                        gate[channel] += sum;
                    }
                }
                for channel in 0..CHANNELS {
                    gate[channel] = sigmoid_scalar(gate[channel]);
                }
                gate
            })
            .collect::<Vec<Vec<f32>>>()
            .into_iter()
            .flatten()
            .collect()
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
        let rows = batch * TILES;
        let mut hidden = self.transpose_input(obs, batch);
        hidden = self.conv(&hidden, rows, PLANES, &self.stem, CHANNELS);
        let mut report = FastProbe::default();
        if probe {
            report.stem = hidden.clone();
        }

        for (block_index, block) in self.blocks.iter().enumerate() {
            let first = probe && block_index == 0;
            let current = &hidden;
            let mut branch = current.clone();
            self.apply_affine(&mut branch, &block.norm_a, CHANNELS);
            let table = &self.mish_table;
            branch.par_iter_mut().for_each(|value| *value = mish_table_lookup(table, *value));
            let mut projected = self.conv(&branch, rows, CHANNELS, &block.conv_a, CHANNELS);
            self.add_bias(&mut projected, &block.conv_a_bias, CHANNELS);
            projected.par_iter_mut().for_each(|value| *value = mish_table_lookup(table, *value));
            let mut second = self.conv(&projected, rows, CHANNELS, &block.conv_b, CHANNELS);
            if first {
                report.resunit1 = second.clone();
            }
            let gate = self.channel_gate(&second, batch, block);
            if first {
                report.gate1 = gate.clone();
            }
            let rows_per_sample = TILES * CHANNELS;
            second.par_chunks_mut(2048).enumerate().for_each(|(chunk_index, chunk)| {
                let base = chunk_index * 2048;
                for (offset, value) in chunk.iter_mut().enumerate() {
                    let flat_index = base + offset;
                    let channel = flat_index % CHANNELS;
                    let sample = flat_index / rows_per_sample;
                    *value *= gate[sample * CHANNELS + channel];
                }
            });
            if first {
                report.ca1 = second.clone();
            }
            let merged: Vec<f32> = current.iter().zip(second.iter()).map(|(a, b)| a + b).collect();
            if first {
                report.block1 = merged.clone();
            }
            hidden = merged;
        }

        let mut tail = hidden;
        self.apply_affine(&mut tail, &self.tail_norm, CHANNELS);
        let tail_table = &self.mish_table;
        tail.par_iter_mut().for_each(|value| *value = mish_table_lookup(tail_table, *value));
        let mut tapered = self.conv(&tail, rows, CHANNELS, &self.tail_conv, TAIL);
        self.add_bias(&mut tapered, &self.tail_conv_bias, TAIL);
        tapered.par_iter_mut().for_each(|value| *value = mish_table_lookup(tail_table, *value));

        let flat_dim = TAIL * TILES;
        let mut phi = vec![0.0f32; batch * 1024];
        self.gemm(&tapered, &self.tail_linear, &mut phi, batch, 1024, flat_dim);
        phi.par_chunks_mut(2048).enumerate().for_each(|(chunk_index, block)| {
            let base = chunk_index * 2048;
            for (offset, value) in block.iter_mut().enumerate() {
                let index = (base + offset) % 1024;
                *value = mish_table_lookup(&self.mish_table, *value + self.tail_linear_bias[index]);
            }
        });

        if probe {
            report.phi = phi.clone();
        }
        let mut output = vec![0.0f32; batch * (SLOTS + 1)];
        self.gemm(&phi, &self.dqn, &mut output, batch, SLOTS + 1, 1024);
        output.par_chunks_mut(SLOTS + 1).enumerate().for_each(|(sample, row)| {
            for (index, value) in row.iter_mut().enumerate() {
                *value += self.dqn_bias[index];
            }
            let value = row[0];
            let mut legal_sum = 0.0f32;
            let mut legal_count = 0.0f32;
            for slot in 0..SLOTS {
                if mask[sample * SLOTS + slot] > 0.0 {
                    legal_sum += row[1 + slot];
                    legal_count += 1.0;
                }
            }
            let legal_mean = legal_sum / legal_count.max(1.0);
            for slot in 0..SLOTS {
                row[1 + slot] = if mask[sample * SLOTS + slot] > 0.0 {
                    value + row[1 + slot] - legal_mean
                } else {
                    -1e30
                };
            }
        });

        let mut q = vec![0.0f32; batch * SLOTS];
        q.par_chunks_mut(SLOTS).enumerate().for_each(|(sample, row)| {
            for slot in 0..SLOTS {
                row[slot] = output[sample * (SLOTS + 1) + 1 + slot];
            }
        });
        Ok((report, q))
    }

    pub fn time_convolutions(&self, rows: usize, repetitions: usize) -> f64 {
        let x = vec![0.5f32; rows * CHANNELS];
        let kernel = &self.blocks[0].conv_b;
        let mut sink = Vec::new();
        let started = std::time::Instant::now();
        for _ in 0..repetitions {
            sink = self.conv(&x, rows, CHANNELS, kernel, CHANNELS);
        }
        std::hint::black_box(&sink);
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
    let softplus = value.max(0.0) + ((-value.abs()).exp() + 1.0).ln();
    value * softplus.tanh()
}

#[inline]
fn mish_table_lookup(table: &[f32], value: f32) -> f32 {
    if value >= TABLE_LIMIT {
        return value;
    }
    if value <= -TABLE_LIMIT {
        return mish_exact(value);
    }
    let position = (value + TABLE_LIMIT) * TABLE_STEP;
    let index = position as usize;
    let fraction = position - index as f32;
    let left = table[index];
    let right = table[index + 1];
    left + fraction * (right - left)
}

#[inline]
fn sigmoid_scalar(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn accumulate_tile(
    a: &[f32],
    b: &[f32],
    block: &mut [f32],
    base_row: usize,
    rows_here: usize,
    n: usize,
    k: usize,
    depth_start: usize,
    depth_count: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if rows_here == 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                accumulate_eight_rows_avx2(a, b, block, base_row, n, k, depth_start, depth_count)
            };
            return;
        }
    }
    accumulate_tile_scalar(a, b, block, base_row, rows_here, n, k, depth_start, depth_count);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_eight_rows_avx2(
    a: &[f32],
    b: &[f32],
    block: &mut [f32],
    base_row: usize,
    n: usize,
    k: usize,
    depth_start: usize,
    depth_count: usize,
) {
    use std::arch::x86_64::{
        _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_storeu_ps,
    };
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let out_ptr = block.as_mut_ptr();
    let depth_end = depth_start + depth_count;
    let mut column = 0usize;
    while column + 8 <= n {
        let mut acc0 = _mm256_loadu_ps(out_ptr.add(column));
        let mut acc1 = _mm256_loadu_ps(out_ptr.add(n + column));
        let mut acc2 = _mm256_loadu_ps(out_ptr.add(2 * n + column));
        let mut acc3 = _mm256_loadu_ps(out_ptr.add(3 * n + column));
        let mut acc4 = _mm256_loadu_ps(out_ptr.add(4 * n + column));
        let mut acc5 = _mm256_loadu_ps(out_ptr.add(5 * n + column));
        let mut acc6 = _mm256_loadu_ps(out_ptr.add(6 * n + column));
        let mut acc7 = _mm256_loadu_ps(out_ptr.add(7 * n + column));
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut acc4 = _mm256_setzero_ps();
        let mut acc5 = _mm256_setzero_ps();
        let mut acc6 = _mm256_setzero_ps();
        let mut acc7 = _mm256_setzero_ps();
        for depth in depth_start..depth_end {
            let source = _mm256_loadu_ps(b_ptr.add(depth * n + column));
            acc0 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row) * k + depth)),
                source,
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 1) * k + depth)),
                source,
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 2) * k + depth)),
                source,
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 3) * k + depth)),
                source,
                acc3,
            );
            acc4 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 4) * k + depth)),
                source,
                acc4,
            );
            acc5 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 5) * k + depth)),
                source,
                acc5,
            );
            acc6 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 6) * k + depth)),
                source,
                acc6,
            );
            acc7 = _mm256_fmadd_ps(
                _mm256_broadcast_ss(&*a_ptr.add((base_row + 7) * k + depth)),
                source,
                acc7,
            );
        }
        _mm256_storeu_ps(out_ptr.add(column), acc0);
        _mm256_storeu_ps(out_ptr.add(n + column), acc1);
        _mm256_storeu_ps(out_ptr.add(2 * n + column), acc2);
        _mm256_storeu_ps(out_ptr.add(3 * n + column), acc3);
        _mm256_storeu_ps(out_ptr.add(4 * n + column), acc4);
        _mm256_storeu_ps(out_ptr.add(5 * n + column), acc5);
        _mm256_storeu_ps(out_ptr.add(6 * n + column), acc6);
        _mm256_storeu_ps(out_ptr.add(7 * n + column), acc7);
        column += 8;
    }
    while column < n {
        for row in 0..8 {
            let a_row = &a[(base_row + row) * k..(base_row + row + 1) * k];
            let mut acc = block[row * n + column];
            for depth in depth_start..depth_end {
                acc += a_row[depth] * b[depth * n + column];
            }
            block[row * n + column] = acc;
        }
        column += 1;
    }
}

fn accumulate_tile_scalar(
    a: &[f32],
    b: &[f32],
    block: &mut [f32],
    base_row: usize,
    rows_here: usize,
    n: usize,
    k: usize,
    depth_start: usize,
    depth_count: usize,
) {
    let depth_end = depth_start + depth_count;
    let mut column = 0usize;
    while column + 4 <= n {
        let mut acc = [[0.0f32; 4]; 8];
        for row in 0..rows_here {
            for lane in 0..4 {
                acc[row][lane] = block[row * n + column + lane];
            }
        }
        for depth in depth_start..depth_end {
            let source = &b[depth * n + column..depth * n + column + 4];
            for row in 0..rows_here {
                let weight = a[(base_row + row) * k + depth];
                acc[row][0] += weight * source[0];
                acc[row][1] += weight * source[1];
                acc[row][2] += weight * source[2];
                acc[row][3] += weight * source[3];
            }
        }
        for row in 0..rows_here {
            let target = &mut block[row * n + column..row * n + column + 4];
            for lane in 0..4 {
                target[lane] = acc[row][lane];
            }
        }
        column += 4;
    }
    while column < n {
        for row in 0..rows_here {
            let a_row = &a[(base_row + row) * k..(base_row + row + 1) * k];
            let mut acc = block[row * n + column];
            for depth in depth_start..depth_end {
                acc += a_row[depth] * b[depth * n + column];
            }
            block[row * n + column] = acc;
        }
        column += 1;
    }
}
