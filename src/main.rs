mod bench;
mod budget;
mod ckpt;
mod cpu_probe;
mod hf_fetch;
mod label;
mod riichi_bench;
mod tenhou;
mod train;
mod mortal_fast;
mod mortal_net;
mod play;
mod student;
mod sha256;
mod train_bench;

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
        "riichi-bench" => {
            let sets = args
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(20);
            let threads = args
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1);
            let key = args
                .next()
                .map(|s| {
                    let trimmed = s.trim_start_matches("0x");
                    u64::from_str_radix(trimmed, 16)
                        .or_else(|_| s.parse::<u64>())
                        .map_err(|e| format!("invalid seed key: {}", e))
                })
                .transpose()?
                .unwrap_or(riichi_bench::DEFAULT_KEY);
            let sample_every = args
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(16);
            let report = riichi_bench::run_riichi_bench(sets, threads, key, sample_every)
                .map_err(|e| format!("riichi bench failed: {:#}", e))?;
            println!("{}", riichi_bench::report_to_json(&report));
            Ok(())
        }
        "train-bench" => {
            let which = args.next().unwrap_or_else(|| "s".to_string());
            let batch = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let steps = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3);
            let latency_samples = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(30);
            let shape = match which.as_str() {
                "s" | "2m" | "s-2m" => train_bench::shape_s_2m(56, 29),
                "m" | "4m" | "m-4m" => train_bench::shape_m_4m(56, 29),
                "v4s" => train_bench::shape_s_2m(1012, 29),
                other => return Err(format!("unknown model: {}", other)),
            };
            let report = train_bench::run_train_bench(shape, batch, steps, latency_samples)
                .map_err(|e| format!("train bench failed: {:#}", e))?;
            println!("{}", train_bench::report_to_json(&report));
            Ok(())
        }
        "arena-student" => {
            let student = args.next().ok_or_else(usage_arena_student)?;
            let mortal = args.next().ok_or_else(usage_arena_student)?;
            let sets = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(8);
            let seed = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(1);
            let key = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(riichi_bench::DEFAULT_KEY);
            let report = student::run_mixed_arena(
                std::path::Path::new(&student),
                std::path::Path::new(&mortal),
                sets,
                seed,
                key,
            )
            .map_err(|e| format!("arena-student failed: {:#}", e))?;
            println!("{}", report.to_json());
            Ok(())
        }
        "arena" => {
            let challenger = args.next().ok_or_else(usage_arena)?;
            let champion = args.next().ok_or_else(usage_arena)?;
            let sets = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(8);
            let seed = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(1);
            let key = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(riichi_bench::DEFAULT_KEY);
            let options = play::ArenaOptions {
                challenger: std::path::PathBuf::from(&challenger),
                champion: std::path::PathBuf::from(&champion),
                seed,
                key,
                sets,
            };
            let report = play::run_arena(&options).map_err(|e| format!("arena failed: {:#}", e))?;
            println!("{}", report.to_json());
            Ok(())
        }
        "mortal-label" => {
            let shard = args.next().ok_or_else(usage_label)?;
            let out = args.next().ok_or_else(usage_label)?;
            let weights = args.next().ok_or_else(usage_label)?;
            let chunk = args.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(64);
            let max_states = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let max_hanchan = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let threads = args.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(4);
            let start_hanchan = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let ordinal_base = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let options = label::LabelOptions {
                chunk,
                max_states,
                threads,
                max_hanchan,
                start_hanchan,
                ordinal_base,
            };
            let report = label::run_label(
                std::path::Path::new(&shard),
                std::path::Path::new(&out),
                std::path::Path::new(&weights),
                &options,
            )
            .map_err(|e| format!("label failed: {:#}", e))?;
            println!("{}", report.to_json());
            Ok(())
        }
        "label-check" => {
            let raw = args.next().ok_or_else(usage_label_check)?;
            let paths = raw
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(std::path::PathBuf::from)
                .collect::<Vec<_>>();
            let expected = args.next().and_then(|value| value.parse::<u64>().ok());
            let audit = train::audit_labels(paths)
                .map_err(|error| format!("label audit failed: {:#}", error))?;
            println!("{}", audit.to_json());
            if let Some(expected) = expected {
                if audit.records as u64 != expected {
                    return Err(format!(
                        "label record count {} does not match expected {}",
                        audit.records, expected
                    ));
                }
            }
            if !audit.is_contiguous() {
                return Err(format!(
                    "labels are not contiguous: non_monotonic={} duplicates={}",
                    audit.non_monotonic, audit.duplicates
                ));
            }
            Ok(())
        }
        "train" => {
            let shard = args.next().ok_or_else(usage_train)?;
            let out_dir = args.next().ok_or_else(usage_train)?;
            let batch = args.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(256);
            let steps = args.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(200);
            let lr = args.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(3e-4);
            let labels = args
                .next()
                .filter(|s| !s.is_empty() && s != "-")
                .map(|s| {
                    s.split(',')
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                        .map(std::path::PathBuf::from)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let distill = args.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let resume = args.next().filter(|s| !s.is_empty() && s != "-").map(std::path::PathBuf::from);
            let wall_minutes = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let shape = args.next().unwrap_or_else(|| "s-2m".to_string());
            let temperature = args.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);
            let anneal_steps = args.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            let options = train::TrainOptions {
                shard: std::path::PathBuf::from(&shard),
                labels,
                out_dir: std::path::PathBuf::from(&out_dir),
                batch,
                steps,
                learning_rate: lr,
                distill_weight: distill,
                temperature,
                resume,
                wall_seconds: wall_minutes.saturating_mul(60),
                shape,
                anneal_steps,
            };
            let report = train::run_train(&options).map_err(|e| format!("train failed: {:#}", e))?;
            println!("{}", report.to_json());
            Ok(())
        }
        "tenhou-count" => {
            let shard = args.next().ok_or_else(usage_count)?;
            let stride = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(1000);
            let max_hanchan = args.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let report = tenhou::count_trainable(
                std::path::Path::new(&shard),
                stride,
                max_hanchan,
            )
            .map_err(|e| format!("count failed: {:#}", e))?;
            println!("{}", report);
            Ok(())
        }
        "tenhou-scan" => {
            let input = args
                .next()
                .ok_or_else(|| "usage: tenhou-scan <parquet> [limit_hanchan] [replay] [index_out]".to_string())?;
            let limit_hanchan = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let replay = args
                .next()
                .map(|s| s != "0")
                .unwrap_or(true);
            let index_out = args.next().map(std::path::PathBuf::from);
            let options = tenhou::ScanOptions {
                limit_hanchan,
                replay,
                index_out,
            };
            let report = tenhou::scan_shard(std::path::Path::new(&input), &options)
                .map_err(|e| format!("scan failed: {:#}", e))?;
            println!("{}", report.to_json());
            Ok(())
        }
        "riichi-dump" => {
            let sets = args
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(4);
            let threads = args
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1);
            let key = args
                .next()
                .map(|s| {
                    let trimmed = s.trim_start_matches("0x");
                    u64::from_str_radix(trimmed, 16)
                        .or_else(|_| s.parse::<u64>())
                        .map_err(|e| format!("invalid seed key: {}", e))
                })
                .transpose()?
                .unwrap_or(riichi_bench::DEFAULT_KEY);
            let sample_every = args
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(4);
            let limit = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let out = args
                .next()
                .ok_or_else(|| "usage: riichi-dump <sets> <threads> <key> <sample_every> <limit> <out.bin>".to_string())?;
            let states = riichi_bench::run_riichi_dump(
                sets,
                threads,
                key,
                sample_every,
                limit,
                std::path::Path::new(&out),
            )
            .map_err(|e| format!("dump failed: {:#}", e))?;
            match states {
                Some(values) => println!(
                    "{{\"states\": {}, \"planes\": {}, \"tiles\": {}, \"slots\": {}}}",
                    values.count,
                    mortal_net::MORTAL_PLANES,
                    mortal_net::MORTAL_TILES,
                    mortal_net::MORTAL_SLOTS
                ),
                None => return Err("no states dumped".to_string()),
            }
            Ok(())
        }
        "mortal-gen-states" => {
            let count = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let out = args
                .next()
                .ok_or_else(|| "usage: mortal-gen-states <count> <out.bin>".to_string())?;
            let bytes = mortal_net::write_states(std::path::Path::new(&out), count, 0x5eed_1234_abcd_9876)
                .map_err(|e| format!("gen states failed: {:#}", e))?;
            println!("{}", mortal_net::describe_states(std::path::Path::new(&out))
                .map_err(|e| format!("describe states failed: {:#}", e))?);
            eprintln!("wrote {} bytes to {}", bytes, out);
            Ok(())
        }
        "mortal-check" => {
            let states_path = args
                .next()
                .ok_or_else(|| "usage: mortal-check <states.bin> <weights.safetensors> [reference_dir] [latency_samples]".to_string())?;
            let weights_path = args
                .next()
                .ok_or_else(|| "usage: mortal-check <states.bin> <weights.safetensors> [reference_dir] [latency_samples]".to_string())?;
            let reference = args.next();
            let backend = args.next().unwrap_or_else(|| "candle".to_string());
            let latency_samples = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let states = mortal_net::StateSet::read(std::path::Path::new(&states_path))
                .map_err(|e| format!("read states failed: {:#}", e))?;
            let reference_path = reference.as_ref().map(|value| std::path::PathBuf::from(value));
            let report = match backend.as_str() {
                "fast" => mortal_net::run_check_fast(
                    &states,
                    std::path::Path::new(&weights_path),
                    reference_path.as_deref(),
                    latency_samples,
                )
                .map_err(|e| format!("fast check failed: {:#}", e))?,
                _ => mortal_net::run_check(
                    &states,
                    std::path::Path::new(&weights_path),
                    reference_path.as_deref(),
                    latency_samples,
                )
                .map_err(|e| format!("mortal check failed: {:#}", e))?,
            };
            println!("{}", mortal_net::check_report_to_json(&report));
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

fn usage_label() -> String {
    "usage: mortal-label <shard.parquet> <out.bin> <weights.safetensors> [chunk] [max_states] [max_hanchan] [threads] [start_hanchan] [ordinal_base]".to_string()
}

fn usage_label_check() -> String {
    "usage: label-check <labels.bin[,labels2.bin...]> [expected_records]".to_string()
}

fn usage_count() -> String {
    "usage: tenhou-count <shard.parquet> [stride] [max_hanchan]".to_string()
}

fn usage_arena_student() -> String {
    "usage: arena-student <student.safetensors> <mortal.safetensors> [sets] [seed] [key]".to_string()
}

fn usage_arena() -> String {
    "usage: arena <challenger.safetensors> <champion.safetensors> [sets] [seed] [key]".to_string()
}

fn usage_train() -> String {
    "usage: train <shard.parquet> <out_dir> [batch] [steps] [lr] [labels|-] [distill] [resume|-] [wall_minutes] [shape] [temperature] [anneal_steps]".to_string()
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

    #[test]
    fn riichi_self_play_is_symmetric_around_two_point_five() {
        let report = riichi_bench::run_riichi_bench(2, 1, riichi_bench::DEFAULT_KEY, 64)
            .expect("riichi bench failed");
        assert_eq!(report.hanchans, 8);
        assert!(report.encode_samples > 0);
        assert_eq!(report.mask_mismatches, 0);
        assert!(report.average_legal_options > 0.0 && report.average_legal_options <= 46.0);
        assert_eq!(report.rank_counts.iter().sum::<u64>(), 32);
        assert!((report.average_rank - 2.5).abs() < 1e-9);
        assert!(report.hanchan_per_second > 0.0);
    }
}
