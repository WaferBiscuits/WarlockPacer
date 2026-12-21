use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use crate::sha256::sha256_file;

pub struct FetchResult {
    pub url: String,
    pub path: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub download_ms: f64,
    pub verify_ms: f64,
    pub throughput_mb_s: f64,
    pub verified: bool,
}

pub fn fetch_and_verify(
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> Result<FetchResult, String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let dl_start = Instant::now();
    let status = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "-o",
            dest.to_str().ok_or_else(|| "invalid dest path".to_string())?,
            url,
        ])
        .status()
        .map_err(|e| format!("failed to run curl: {}", e))?;
    if !status.success() {
        return Err(format!("curl failed with status {} for {}", status, url));
    }
    let dl_elapsed = dl_start.elapsed().as_secs_f64();

    let verify_start = Instant::now();
    let (actual_size, actual_sha) =
        sha256_file(dest).map_err(|e| format!("failed to hash {}: {}", dest.display(), e))?;
    let verify_elapsed = verify_start.elapsed().as_secs_f64();

    let size_ok = expected_size.map_or(true, |s| s == actual_size);
    let sha_ok = expected_sha256.map_or(true, |h| h.eq_ignore_ascii_case(&actual_sha));
    if !size_ok {
        return Err(format!(
            "size mismatch for {}: expected {:?}, got {}",
            url, expected_size, actual_size
        ));
    }
    if !sha_ok {
        return Err(format!(
            "sha256 mismatch for {}: expected {:?}, got {}",
            url, expected_sha256, actual_sha
        ));
    }

    let mb = actual_size as f64 / (1024.0 * 1024.0);
    let throughput = mb / dl_elapsed.max(1e-9);
    Ok(FetchResult {
        url: url.to_string(),
        path: dest.display().to_string(),
        size_bytes: actual_size,
        sha256: actual_sha,
        download_ms: dl_elapsed * 1000.0,
        verify_ms: verify_elapsed * 1000.0,
        throughput_mb_s: throughput,
        verified: true,
    })
}

pub fn fetch_result_json(result: &FetchResult) -> String {
    format!(
        "{{\n  \"url\": \"{}\",\n  \"size_bytes\": {},\n  \"sha256\": \"{}\",\n  \"download_ms\": {:.2},\n  \"verify_ms\": {:.2},\n  \"throughput_mb_s\": {:.2},\n  \"verified\": {}\n}}",
        result.url,
        result.size_bytes,
        result.sha256,
        result.download_ms,
        result.verify_ms,
        result.throughput_mb_s,
        result.verified
    )
}
