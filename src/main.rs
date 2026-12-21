mod bench;
mod budget;
mod ckpt;
mod cpu_probe;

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
        assert!(!report.arch.is_empty());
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
    fn gemm_bench_produces_positive_throughput() {
        let result = bench::run_gemm_bench(64, 2);
        assert!(result.gflops > 0.0);
        assert!(result.elapsed_ms > 0.0);
    }
}
