use std::time::Instant;

use anyhow::Result;
use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::ops::{log_softmax, softmax};

#[derive(Clone, Copy)]
pub struct ModelShape {
    pub name: &'static str,
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn_hidden: usize,
    pub planes: usize,
    pub scalars: usize,
    pub tiles: usize,
    pub action_slots: usize,
}

pub fn shape_s_2m(planes: usize, scalars: usize) -> ModelShape {
    ModelShape {
        name: "S-2M",
        d_model: 160,
        layers: 6,
        heads: 5,
        ffn_hidden: 320,
        planes,
        scalars,
        tiles: 34,
        action_slots: 43,
    }
}

pub fn shape_s_1m(planes: usize, scalars: usize) -> ModelShape {
    ModelShape {
        name: "S-1M",
        d_model: 128,
        layers: 4,
        heads: 4,
        ffn_hidden: 256,
        planes,
        scalars,
        tiles: 34,
        action_slots: 43,
    }
}

pub fn shape_s_3m(planes: usize, scalars: usize) -> ModelShape {
    ModelShape {
        name: "S-3M",
        d_model: 192,
        layers: 7,
        heads: 6,
        ffn_hidden: 384,
        planes,
        scalars,
        tiles: 34,
        action_slots: 43,
    }
}

pub fn shape_s_2m_wide(planes: usize, scalars: usize) -> ModelShape {
    ModelShape {
        name: "S-2M-W",
        d_model: 224,
        layers: 4,
        heads: 4,
        ffn_hidden: 448,
        planes,
        scalars,
        tiles: 34,
        action_slots: 43,
    }
}

pub fn shape_by_name(name: &str, planes: usize, scalars: usize) -> Option<ModelShape> {
    match name {
        "s-2m" | "s" | "2m" => Some(shape_s_2m(planes, scalars)),
        "s-1m" | "1m" => Some(shape_s_1m(planes, scalars)),
        "s-3m" | "3m" => Some(shape_s_3m(planes, scalars)),
        "s-2m-w" | "wide" => Some(shape_s_2m_wide(planes, scalars)),
        "m-4m" | "m" | "4m" => Some(shape_m_4m(planes, scalars)),
        _ => None,
    }
}

pub fn shape_m_4m(planes: usize, scalars: usize) -> ModelShape {
    ModelShape {
        name: "M-4M",
        d_model: 208,
        layers: 8,
        heads: 8,
        ffn_hidden: 555,
        planes,
        scalars,
        tiles: 34,
        action_slots: 43,
    }
}

struct BlockParams {
    norm_attn: Var,
    qkv: Var,
    proj: Var,
    norm_ffn: Var,
    gate: Var,
    up: Var,
    down: Var,
}

pub struct ConvFormer {
    shape: ModelShape,
    stem: Var,
    conv_left: Var,
    conv_mid: Var,
    conv_right: Var,
    tile_embedding: Var,
    scalar_projection: Var,
    blocks: Vec<BlockParams>,
    final_norm: Var,
    pointer_query: Var,
    global_slots: Var,
    value_weight: Var,
    param_count: usize,
}

fn next_uniform(state: &mut u64) -> f32 {
    *state = (*state)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let value = ((*state) >> 40) as f32 / (1u32 << 24) as f32;
    value * 2.0 - 1.0
}

fn make_var(shape: &[usize], fan_in: usize, rng: &mut u64, dev: &Device) -> Result<Var> {
    let count: usize = shape.iter().product();
    let scale = 1.0 / (fan_in as f32).sqrt();
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        values.push(next_uniform(rng) * scale);
    }
    let tensor = Tensor::from_vec(values, shape, dev)?;
    Ok(Var::from_tensor(&tensor)?)
}

fn project(x: &Tensor, weight: &Var) -> Result<Tensor> {
    let weight_tensor = weight.as_tensor();
    let dims = x.dims();
    let in_dim = *dims.last().ok_or_else(|| anyhow::anyhow!("empty tensor"))?;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let flat = x.reshape((rows, in_dim))?;
    let out_dim = weight_tensor.dim(0)?;
    let projected = flat.matmul(&weight_tensor.t()?)?;
    let mut shape: Vec<usize> = dims[..dims.len() - 1].to_vec();
    shape.push(out_dim);
    Ok(projected.reshape(shape)?)
}

fn rms_norm(x: &Tensor, gain: &Var) -> Result<Tensor> {
    let mean_square = x.sqr()?.mean_keepdim(D::Minus1)?.affine(1.0, 1e-6)?;
    let denom = mean_square.sqrt()?;
    Ok(x.broadcast_div(&denom)?.broadcast_mul(gain.as_tensor())?)
}

fn swi_glu(x: &Tensor, gate: &Var, up: &Var, down: &Var) -> Result<Tensor> {
    let gated = project(x, gate)?.silu()?;
    let value = project(x, up)?;
    project(&(gated * value)?, down)
}

impl ConvFormer {
    pub fn new(shape: ModelShape, dev: &Device) -> Result<Self> {
        let d = shape.d_model;
        let ffn = shape.ffn_hidden;
        let mut rng = 0x5eed_1234_abcd_9876u64;
        let stem = make_var(&[d, shape.planes], shape.planes, &mut rng, dev)?;
        let conv_left = make_var(&[d, d], d, &mut rng, dev)?;
        let conv_mid = make_var(&[d, d], d, &mut rng, dev)?;
        let conv_right = make_var(&[d, d], d, &mut rng, dev)?;
        let tile_embedding = make_var(&[shape.tiles, d], d, &mut rng, dev)?;
        let scalar_projection = make_var(&[d, shape.scalars], shape.scalars, &mut rng, dev)?;
        let mut blocks = Vec::with_capacity(shape.layers);
        for _ in 0..shape.layers {
            blocks.push(BlockParams {
                norm_attn: make_var(&[d], d, &mut rng, dev)?,
                qkv: make_var(&[3 * d, d], d, &mut rng, dev)?,
                proj: make_var(&[d, d], d, &mut rng, dev)?,
                norm_ffn: make_var(&[d], d, &mut rng, dev)?,
                gate: make_var(&[ffn, d], d, &mut rng, dev)?,
                up: make_var(&[ffn, d], d, &mut rng, dev)?,
                down: make_var(&[d, ffn], ffn, &mut rng, dev)?,
            });
        }
        let final_norm = make_var(&[d], d, &mut rng, dev)?;
        let pointer_query = make_var(&[d, d], d, &mut rng, dev)?;
        let global_slots = make_var(&[9, d], d, &mut rng, dev)?;
        let value_weight = make_var(&[1, d], d, &mut rng, dev)?;

        let mut model = Self {
            shape,
            stem,
            conv_left,
            conv_mid,
            conv_right,
            tile_embedding,
            scalar_projection,
            blocks,
            final_norm,
            pointer_query,
            global_slots,
            value_weight,
            param_count: 0,
        };
        model.param_count = model.count_parameters()?;
        Ok(model)
    }

    pub fn param_count_value(&self) -> usize {
        self.param_count
    }

    fn count_parameters(&self) -> Result<usize> {
        let mut total = 0usize;
        for var in self.all_vars() {
            total += var.as_tensor().elem_count();
        }
        Ok(total)
    }

    pub fn all_vars(&self) -> Vec<&Var> {
        let mut vars = vec![
            &self.stem,
            &self.conv_left,
            &self.conv_mid,
            &self.conv_right,
            &self.tile_embedding,
            &self.scalar_projection,
            &self.final_norm,
            &self.pointer_query,
            &self.global_slots,
            &self.value_weight,
        ];
        for block in &self.blocks {
            vars.push(&block.norm_attn);
            vars.push(&block.qkv);
            vars.push(&block.proj);
            vars.push(&block.norm_ffn);
            vars.push(&block.gate);
            vars.push(&block.up);
            vars.push(&block.down);
        }
        vars
    }

    fn stem_forward(&self, planes: &Tensor, scalars: &Tensor, dev: &Device) -> Result<Tensor> {
        let batch = planes.dim(0)?;
        let d = self.shape.d_model;
        let tiles = self.shape.tiles;
        let base = project(planes, &self.stem)?;
        let tile_embedding = self.tile_embedding.as_tensor().reshape((1, tiles, d))?;
        let mut hidden = base.broadcast_add(&tile_embedding)?;

        let zeros = Tensor::zeros((batch, 1, d), DType::F32, dev)?;
        let left = Tensor::cat(&[&zeros, &hidden.narrow(1, 0, tiles - 1)?], 1)?;
        let right = Tensor::cat(&[&hidden.narrow(1, 1, tiles - 1)?, &zeros], 1)?;
        hidden = (project(&hidden, &self.conv_mid)?
            + project(&left, &self.conv_left)?
            + project(&right, &self.conv_right)?)?;

        let global = project(scalars, &self.scalar_projection)?.unsqueeze(1)?;
        Ok(Tensor::cat(&[&global, &hidden], 1)?)
    }

    fn attention(&self, x: &Tensor, block: &BlockParams, _dev: &Device) -> Result<Tensor> {
        let batch = x.dim(0)?;
        let tokens = x.dim(1)?;
        let d = self.shape.d_model;
        let heads = self.shape.heads;
        let head_dim = d / heads;

        let normalized = rms_norm(x, &block.norm_attn)?;
        let qkv = project(&normalized, &block.qkv)?;
        let q = qkv.narrow(2, 0, d)?;
        let k = qkv.narrow(2, d, d)?;
        let v = qkv.narrow(2, 2 * d, d)?;

        let to_heads = |t: &Tensor| -> Result<Tensor> {
            Ok(t.reshape((batch, tokens, heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let q = to_heads(&q)?;
        let k = to_heads(&k)?;
        let v = to_heads(&v)?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?.affine(scale, 0.0)?;
        let weights = softmax(&scores, D::Minus1)?;
        let context = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((batch, tokens, d))?;
        let projected = project(&context, &block.proj)?;
        Ok((x + projected)?)
    }

    pub fn forward(&self, planes: &Tensor, scalars: &Tensor, dev: &Device) -> Result<Tensor> {
        let mut hidden = self.stem_forward(planes, scalars, dev)?;
        for block in &self.blocks {
            hidden = self.attention(&hidden, block, dev)?;
            let normalized = rms_norm(&hidden, &block.norm_ffn)?;
            let ffn = swi_glu(&normalized, &block.gate, &block.up, &block.down)?;
            hidden = (hidden + ffn)?;
        }
        let normalized = rms_norm(&hidden, &self.final_norm)?;
        let batch = normalized.dim(0)?;
        let d = self.shape.d_model;
        let tiles = self.shape.tiles;
        let global = normalized.narrow(1, 0, 1)?.reshape((batch, d))?;
        let tile_states = normalized.narrow(1, 1, tiles)?;
        let query = project(&global, &self.pointer_query)?;
        let tile_logits = tile_states
            .broadcast_mul(&query.reshape((batch, 1, d))?)?
            .sum(D::Minus1)?;
        let global_logits = project(&global, &self.global_slots)?;
        Ok(Tensor::cat(&[&tile_logits, &global_logits], 1)?)
    }

    fn loss(
        &self,
        planes: &Tensor,
        scalars: &Tensor,
        mask: &Tensor,
        labels: &Tensor,
        dev: &Device,
    ) -> Result<Tensor> {
        let logits = self.forward(planes, scalars, dev)?;
        let slots = self.shape.action_slots;
        let batch = logits.dim(0)?;
        let penalty = mask.affine(-1.0, 1.0)?.affine(-1e9, 0.0)?;
        let masked = logits.broadcast_add(&penalty)?;
        let log_probs = log_softmax(&masked, D::Minus1)?;
        let arange = Tensor::arange(0u32, slots as u32, dev)?.reshape((1, slots))?;
        let target = labels.reshape((batch, 1))?.broadcast_eq(&arange)?;
        let one_hot = target.to_dtype(DType::F32)?;
        let picked = (log_probs * one_hot)?.sum_all()?;
        Ok(picked.affine(-1.0 / batch as f64, 0.0)?)
    }
}

fn synthetic_batch(
    shape: &ModelShape,
    batch: usize,
    dev: &Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let mut rng = 0x1234_5678_9abc_def0u64;
    let plane_count = batch * shape.tiles * shape.planes;
    let mut planes = Vec::with_capacity(plane_count);
    for _ in 0..plane_count {
        planes.push(next_uniform(&mut rng));
    }
    let planes = Tensor::from_vec(planes, (batch, shape.tiles, shape.planes), dev)?;

    let scalar_count = batch * shape.scalars;
    let mut scalars = Vec::with_capacity(scalar_count);
    for _ in 0..scalar_count {
        scalars.push(next_uniform(&mut rng));
    }
    let scalars = Tensor::from_vec(scalars, (batch, shape.scalars), dev)?;

    let mut mask = Vec::with_capacity(batch * shape.action_slots);
    for slot in 0..batch * shape.action_slots {
        mask.push(if slot % 5 < 3 { 1.0f32 } else { 0.0f32 });
    }
    let mask = Tensor::from_vec(mask, (batch, shape.action_slots), dev)?;

    let labels: Vec<u32> = (0..batch).map(|i| (i % 3) as u32).collect();
    let labels = Tensor::from_vec(labels, batch, dev)?;

    Ok((planes, scalars, mask, labels))
}

pub struct TrainBenchResult {
    pub name: String,
    pub param_count: usize,
    pub batch: usize,
    pub steps: usize,
    pub step_ms: f64,
    pub states_per_second: f64,
    pub states_per_hour: f64,
    pub forward_batch1_p50_ms: f64,
    pub forward_batch1_p95_ms: f64,
    pub threads: usize,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn run_train_bench(
    shape: ModelShape,
    batch: usize,
    steps: usize,
    latency_samples: usize,
) -> Result<TrainBenchResult> {
    let dev = Device::Cpu;
    let model = ConvFormer::new(shape, &dev)?;
    let (planes, scalars, mask, labels) = synthetic_batch(&model.shape, batch, &dev)?;

    let warmup = model.loss(&planes, &scalars, &mask, &labels, &dev)?;
    let _ = warmup.backward()?;
    drop(warmup);

    let start = Instant::now();
    for _ in 0..steps {
        let loss = model.loss(&planes, &scalars, &mask, &labels, &dev)?;
        let gradient_store = loss.backward()?;
        drop(gradient_store);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let step_ms = elapsed * 1000.0 / steps.max(1) as f64;
    let states_per_second = (batch * steps) as f64 / elapsed.max(1e-9);

    let single_planes = planes.narrow(0, 0, 1)?;
    let single_scalars = scalars.narrow(0, 0, 1)?;
    let mut latencies = Vec::with_capacity(latency_samples);
    for _ in 0..latency_samples {
        let started = Instant::now();
        let logits = model.forward(&single_planes, &single_scalars, &dev)?;
        drop(logits);
        latencies.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    latencies.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
        });

    Ok(TrainBenchResult {
        name: model.shape.name.to_string(),
        param_count: model.param_count,
        batch,
        steps,
        step_ms,
        states_per_second,
        states_per_hour: states_per_second * 3600.0,
        forward_batch1_p50_ms: percentile(&latencies, 0.50),
        forward_batch1_p95_ms: percentile(&latencies, 0.95),
        threads,
    })
}

pub fn report_to_json(report: &TrainBenchResult) -> String {
    format!(
        "{{\n  \"model\": \"{}\",\n  \"param_count\": {},\n  \"batch\": {},\n  \"steps\": {},\n  \"threads\": {},\n  \"step_ms\": {:.3},\n  \"states_per_second\": {:.2},\n  \"states_per_hour\": {:.1},\n  \"forward_batch1_p50_ms\": {:.3},\n  \"forward_batch1_p95_ms\": {:.3}\n}}",
        report.name,
        report.param_count,
        report.batch,
        report.steps,
        report.threads,
        report.step_ms,
        report.states_per_second,
        report.states_per_hour,
        report.forward_batch1_p50_ms,
        report.forward_batch1_p95_ms
    )
}
