use std::fs;
use std::thread;

pub struct CpuReport {
    pub arch: String,
    pub os: String,
    pub logical_cores: usize,
    pub model: String,
    pub flags: Vec<String>,
    pub recommended_precision: String,
    pub recommended_target_baseline: String,
}

fn read_cpuinfo() -> String {
    fs::read_to_string("/proc/cpuinfo").unwrap_or_default()
}

fn parse_cpu_model(info: &str) -> String {
    for line in info.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("model name") || lower.starts_with("hardware") {
            if let Some((_, value)) = line.split_once(':') {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
    }
    "unknown".to_string()
}

fn detect_flags(info: &str) -> Vec<String> {
    let mut found = Vec::new();
    let lower = info.to_ascii_lowercase();
    let candidates: &[&str] = if cfg!(target_arch = "x86_64") {
        &[
            "avx2",
            "fma",
            "bmi2",
            "avx512f",
            "avx512bw",
            "avx512vl",
            "avx512_vnni",
            "avx512_bf16",
            "amx_bf16",
            "amx_int8",
        ]
    } else if cfg!(target_arch = "aarch64") {
        &["asimd", "neon", "dotprod", "i8mm", "bf16", "sve", "fp16"]
    } else {
        &[]
    };
    let tokens: Vec<&str> = lower
        .lines()
        .filter(|line| {
            let l = line.trim_start();
            l.starts_with("flags") || l.starts_with("features")
        })
        .flat_map(|line| line.split_whitespace())
        .collect();
    for name in candidates {
        if tokens.contains(name) {
            found.push((*name).to_string());
        }
    }
    found
}

fn choose_precision(flags: &[String]) -> String {
    let has = |name: &str| flags.iter().any(|f| f == name);
    if has("amx_bf16") || has("avx512_bf16") || has("bf16") {
        "bf16_candidate".to_string()
    } else {
        "fp32".to_string()
    }
}

fn choose_baseline() -> String {
    if cfg!(target_arch = "x86_64") {
        "x86-64-v3".to_string()
    } else if cfg!(target_arch = "aarch64") {
        "aarch64-generic".to_string()
    } else {
        "generic".to_string()
    }
}

pub fn probe_cpu() -> CpuReport {
    let info = read_cpuinfo();
    let flags = detect_flags(&info);
    let logical_cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let recommended_precision = choose_precision(&flags);
    CpuReport {
        arch: std::env::consts::ARCH.to_string(),
        os: std::env::consts::OS.to_string(),
        logical_cores,
        model: parse_cpu_model(&info),
        flags,
        recommended_precision,
        recommended_target_baseline: choose_baseline(),
    }
}

pub fn report_to_json(report: &CpuReport) -> String {
    let escaped_model = report.model.replace('\\', "\\\\").replace('"', "\\\"");
    let flags_json = report
        .flags
        .iter()
        .map(|f| format!("\"{}\"", f))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{{\n  \"arch\": \"{}\",\n  \"os\": \"{}\",\n  \"logical_cores\": {},\n  \"model\": \"{}\",\n  \"flags\": [{}],\n  \"recommended_precision\": \"{}\",\n  \"recommended_target_baseline\": \"{}\"\n}}",
        report.arch,
        report.os,
        report.logical_cores,
        escaped_model,
        flags_json,
        report.recommended_precision,
        report.recommended_target_baseline
    )
}
