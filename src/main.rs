mod bench;
mod budget;
mod ckpt;
mod cpu_probe;
mod hf_fetch;
mod sha256;

use std::path::PathBuf;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "probe".to_string());
    match cmd.as_str() {
        "probe" => {
            let report = cpu_probe::probe_cpu();
            println!("{}", cpu_probe::report_to_json(&report));
            Ok(())
        }
        "budget" => {
            println!("{}", budget::budget_report_json());
            Ok(())
        }
        "bench" => {
            let size = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let iters = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let result = bench::run_gemm_bench(size, iters);
            println!("{}", bench::bench_result_json(&result));
            Ok(())
        }
        "bench-mt" => {
            let size = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(512);
            let iters = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let threads = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let result = bench::run_gemm_bench_mt(size, iters, threads);
            println!("{}", bench::bench_result_json(&result));
            Ok(())
        }
        "fetch-check" => {
            let url = args
                .next()
                .ok_or_else(|| "usage: fetch-check <url> <dest> [size] [sha256]".to_string())?;
            let dest = args
                .next()
                .map(PathBuf::from)
                .ok_or_else(|| "usage: fetch-check <url> <dest> [size] [sha256]".to_string())?;
            let expected_size = args.next().and_then(|s| s.parse::<u64>().ok());
            let expected_sha = args.next();
            let result = hf_fetch::fetch_and_verify(
                &url,
                &dest,
                expected_size,
                expected_sha.as_deref(),
            )?;
            println!("{}", hf_fetch::fetch_result_json(&result));
            Ok(())
        }
        "ckpt-smoke" => {
            let path = args
                .next()
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jong4c_smoke.ckpt"));
            let summary = ckpt::run_roundtrip_smoke(&path)?;
            println!("{}", summary);
            Ok(())
        }
        other => Err(format!("unknown command: {}", other)),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {}", err);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scaling_is_monotonic_and_smaller_than_mortal() {
        let specs = budget::default_specs();
        let mortal = budget::mortal_reference();
        assert!(specs[0].parameters() < specs[1].parameters());
        assert!(specs[1].parameters() < specs[2].parameters());
        assert!(specs[0].forward_flops() < mortal.forward_flops);
        assert!(specs[1].forward_flops() < mortal.forward_flops);
        assert!(specs[2].forward_flops() < mortal.forward_flops);
    }

    #[test]
    fn cpu_probe_reports_positive_cores() {
        let report = cpu_probe::probe_cpu();
        assert!(report.logical_cores >= 1);
        assert_eq!(report.recommended_target_baseline, "x86-64-v3");
    }

    #[test]
    fn checkpoint_roundtrip_verifies_integrity() {
        let path = std::env::temp_dir().join(format!(
            "jong4c_unit_test_{}.ckpt",
            std::process::id()
        ));
        let json = ckpt::run_roundtrip_smoke(&path).expect("roundtrip failed");
        assert!(json.contains("\"roundtrip_ok\": true"));
    }

    #[test]
    fn gemm_bench_single_and_multithread_match_checksum() {
        let single = bench::run_gemm_bench(64, 2);
        let multi = bench::run_gemm_bench_mt(64, 2, 4);
        assert!(single.gflops > 0.0);
        assert!(multi.gflops > 0.0);
        assert!((single.checksum - multi.checksum).abs() < 1e-4);
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256::sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256::sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
