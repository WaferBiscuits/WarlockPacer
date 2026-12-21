pub struct ModelSpec {
    pub name: &'static str,
    pub d_model: u64,
    pub layers: u64,
    pub ffn_ratio: f64,
    pub planes: u64,
    pub scalars: u64,
    pub tile_tokens: u64,
    pub global_tokens: u64,
    pub action_slots: u64,
    pub extra_slots: u64,
    pub value_hidden: u64,
}

impl ModelSpec {
    pub fn tokens(&self) -> u64 {
        self.tile_tokens + self.global_tokens
    }

    pub fn parameters(&self) -> u64 {
        let d = self.d_model;
        let ffn = (self.ffn_ratio * d as f64).round() as u64;
        let stem = self.planes * d + 3 * d * d;
        let token = self.tile_tokens * d + self.scalars * d + d;
        let per_block = 4 * d * d + 3 * d * ffn + 6 * d;
        let trunk = self.layers * per_block;
        let pointer = d * d + self.extra_slots * d;
        let heads = pointer + self.value_hidden * d + self.value_hidden + (self.extra_slots + 8) * d + 2 * d;
        stem + token + trunk + heads
    }

    pub fn forward_macs(&self) -> u64 {
        let d = self.d_model;
        let ffn = (self.ffn_ratio * d as f64).round() as u64;
        let t = self.tokens();
        let stem = self.tile_tokens * (self.planes * d + 3 * d * d);
        let per_token = 4 * d * d + 3 * d * ffn;
        let per_block = per_token * t + 2 * t * t * d;
        let trunk = self.layers * per_block;
        let pointer = d * d + self.action_slots * d + self.extra_slots * d;
        let heads = pointer + self.value_hidden * d + (self.extra_slots + 8) * d;
        stem + trunk + heads
    }

    pub fn forward_flops(&self) -> u64 {
        2 * self.forward_macs()
    }
}

pub struct ReferenceBudget {
    pub name: &'static str,
    pub params: u64,
    pub forward_flops: u64,
}

pub fn default_specs() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            name: "Jong4C-S-2M",
            d_model: 160,
            layers: 6,
            ffn_ratio: 2.0,
            planes: 56,
            scalars: 29,
            tile_tokens: 34,
            global_tokens: 1,
            action_slots: 37,
            extra_slots: 9,
            value_hidden: 64,
        },
        ModelSpec {
            name: "Jong4C-M-4M",
            d_model: 208,
            layers: 8,
            ffn_ratio: 2.67,
            planes: 56,
            scalars: 29,
            tile_tokens: 34,
            global_tokens: 1,
            action_slots: 37,
            extra_slots: 9,
            value_hidden: 64,
        },
        ModelSpec {
            name: "Jong4C-L-6M",
            d_model: 256,
            layers: 8,
            ffn_ratio: 2.67,
            planes: 56,
            scalars: 29,
            tile_tokens: 34,
            global_tokens: 1,
            action_slots: 37,
            extra_slots: 9,
            value_hidden: 64,
        },
    ]
}

pub fn mortal_reference() -> ReferenceBudget {
    let positions = 34u64;
    let in_channels = 1012u64;
    let channels = 192u64;
    let blocks = 40u64;
    let tail_channels = 32u64;
    let flattened = tail_channels * positions;
    let phi = 1024u64;
    let action_width = 47u64;
    let se_hidden = (channels / 16).max(1);
    let stem_params = in_channels * channels * 3;
    let block_params = 2 * channels * channels * 3
        + 2 * channels * se_hidden
        + 2 * se_hidden * channels
        + 4 * channels;
    let tail_params = channels * tail_channels * 3 + flattened * phi;
    let head_params = phi * action_width;
    let params = stem_params + blocks * block_params + tail_params + head_params;
    let stem_macs = positions * in_channels * channels * 3;
    let block_macs = 2 * positions * channels * channels * 3 + 2 * positions * channels * se_hidden;
    let tail_macs = positions * channels * tail_channels * 3 + flattened * phi;
    let head_macs = phi * action_width;
    let forward_macs = stem_macs + blocks * block_macs + tail_macs + head_macs;
    ReferenceBudget {
        name: "Mortal-192x40-v4",
        params,
        forward_flops: 2 * forward_macs,
    }
}

pub fn budget_report_json() -> String {
    let specs = default_specs();
    let mortal = mortal_reference();
    let mut entries = Vec::new();
    for spec in &specs {
        let params = spec.parameters();
        let flops = spec.forward_flops();
        let rel = flops as f64 / mortal.forward_flops as f64;
        entries.push(format!(
            "    {{\"name\": \"{}\", \"params\": {}, \"forward_flops\": {}, \"relative_to_mortal\": {:.4}}}",
            spec.name, params, flops, rel
        ));
    }
    format!(
        "{{\n  \"mortal_reference\": {{\"name\": \"{}\", \"params\": {}, \"forward_flops\": {}}},\n  \"models\": [\n{}\n  ]\n}}",
        mortal.name,
        mortal.params,
        mortal.forward_flops,
        entries.join(",\n")
    )
}
