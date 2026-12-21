use std::env;
use std::fs;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct CpuReport {
    pub timestamp_unix: u64,
    pub arch: String,
    pub os: String,
    pub kernel_release: String,
    pub logical_cores: usize,
    pub vendor: String,
    pub model: String,
    pub cache_size: String,
    pub l3_cache: String,
    pub mem_total_mib: u64,
    pub mem_available_mib: u64,
    pub flags: Vec<String>,
    pub recommended_precision: String,
    pub recommended_target_baseline: String,
    pub gh_workflow: String,
    pub gh_job: String,
    pub gh_run_id: String,
    pub gh_run_attempt: String,
    pub gh_sha: String,
    pub runner_name: String,
}

fn read_text(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

fn parse_cpuinfo_field(info: &str, key_prefix: &str) -> String {
    for line in info.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with(key_prefix) {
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

fn parse_meminfo_mib(info: &str, key_prefix: &str) -> u64 {
    for line in info.lines() {
        if line.starts_with(key_prefix) {
            if let Some((_, rest)) = line.split_once(':') {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb / 1024;
                    }
                }
            }
        }
    }
    0
}

fn detect_flags(info: &str) -> Vec<String> {
    let mut found = Vec::new();
    let lower = info.to_ascii_lowercase();
    let candidates = [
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
    ];
    let tokens: Vec<&str> = lower
        .lines()
        .filter(|line| line.trim_start().starts_with("flags"))
        .flat_map(|line| line.split_whitespace())
        .collect();
    for name in candidates {
        if tokens.contains(&name) {
            found.push(name.to_string());
        }
    }
    found
}

fn choose_precision(flags: &[String]) -> String {
    let has = |name: &str| flags.iter().any(|f| f == name);
    if has("amx_bf16") || has("avx512_bf16") {
        "bf16_candidate".to_string()
    } else {
        "fp32".to_string()
    }
}

fn env_or_unknown(name: &str) -> String {
    env::var(name)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn json_escape(input: &str) -> String {
    input
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

pub fn probe_cpu() -> CpuReport {
    let info = read_text("/proc/cpuinfo");
    let meminfo = read_text("/proc/meminfo");
    let flags = detect_flags(&info);
    let logical_cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let recommended_precision = choose_precision(&flags);
    let kernel_release = {
        let raw = read_text("/proc/sys/kernel/osrelease");
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            "unknown".to_string()
        } else {
            trimmed.to_string()
        }
    };
    let l3_cache = {
        let raw = read_text("/sys/devices/system/cpu/cpu0/cache/index3/size");
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            "unknown".to_string()
        } else {
            trimmed.to_string()
        }
    };
    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    CpuReport {
        timestamp_unix,
        arch: env::consts::ARCH.to_string(),
        os: env::consts::OS.to_string(),
        kernel_release,
        logical_cores,
        vendor: parse_cpuinfo_field(&info, "vendor_id"),
        model: parse_cpuinfo_field(&info, "model name"),
        cache_size: parse_cpuinfo_field(&info, "cache size"),
        l3_cache,
        mem_total_mib: parse_meminfo_mib(&meminfo, "MemTotal"),
        mem_available_mib: parse_meminfo_mib(&meminfo, "MemAvailable"),
        flags,
        recommended_precision,
        recommended_target_baseline: "x86-64-v3".to_string(),
        gh_workflow: env_or_unknown("GITHUB_WORKFLOW"),
        gh_job: env_or_unknown("GITHUB_JOB"),
        gh_run_id: env_or_unknown("GITHUB_RUN_ID"),
        gh_run_attempt: env_or_unknown("GITHUB_RUN_ATTEMPT"),
        gh_sha: env_or_unknown("GITHUB_SHA"),
        runner_name: env_or_unknown("RUNNER_NAME"),
    }
}

pub fn report_to_json(report: &CpuReport) -> String {
    let flags_json = report
        .flags
        .iter()
        .map(|f| format!("\"{}\"", json_escape(f)))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{{\n  \"timestamp_unix\": {},\n  \"arch\": \"{}\",\n  \"os\": \"{}\",\n  \"kernel_release\": \"{}\",\n  \"logical_cores\": {},\n  \"vendor\": \"{}\",\n  \"model\": \"{}\",\n  \"cache_size\": \"{}\",\n  \"l3_cache\": \"{}\",\n  \"mem_total_mib\": {},\n  \"mem_available_mib\": {},\n  \"flags\": [{}],\n  \"recommended_precision\": \"{}\",\n  \"recommended_target_baseline\": \"{}\",\n  \"gh_workflow\": \"{}\",\n  \"gh_job\": \"{}\",\n  \"gh_run_id\": \"{}\",\n  \"gh_run_attempt\": \"{}\",\n  \"gh_sha\": \"{}\",\n  \"runner_name\": \"{}\"\n}}",
        report.timestamp_unix,
        json_escape(&report.arch),
        json_escape(&report.os),
        json_escape(&report.kernel_release),
        report.logical_cores,
        json_escape(&report.vendor),
        json_escape(&report.model),
        json_escape(&report.cache_size),
        json_escape(&report.l3_cache),
        report.mem_total_mib,
        report.mem_available_mib,
        flags_json,
        json_escape(&report.recommended_precision),
        json_escape(&report.recommended_target_baseline),
        json_escape(&report.gh_workflow),
        json_escape(&report.gh_job),
        json_escape(&report.gh_run_id),
        json_escape(&report.gh_run_attempt),
        json_escape(&report.gh_sha),
        json_escape(&report.runner_name)
    )
}
