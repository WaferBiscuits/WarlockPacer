use std::thread;
use std::time::Instant;

pub struct GemmBenchResult {
    pub size: usize,
    pub iters: usize,
    pub threads: usize,
    pub elapsed_ms: f64,
    pub gflops: f64,
    pub checksum: f64,
}

fn fill_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let value = ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        data.push(value);
    }
    data
}

fn gemm_rows(a: &[f32], b: &[f32], c_slice: &mut [f32], row_start: usize, size: usize, tile: usize) {
    let row_count = c_slice.len() / size;
    c_slice.fill(0.0);
    for ii in (0..row_count).step_by(tile) {
        let i_end = (ii + tile).min(row_count);
        for kk in (0..size).step_by(tile) {
            let k_end = (kk + tile).min(size);
            for jj in (0..size).step_by(tile) {
                let j_end = (jj + tile).min(size);
                for local_i in ii..i_end {
                    let global_i = row_start + local_i;
                    let c_row = &mut c_slice[local_i * size + jj..local_i * size + j_end];
                    for k in kk..k_end {
                        let aik = a[global_i * size + k];
                        let b_row = &b[k * size + jj..k * size + j_end];
                        for (dst, src) in c_row.iter_mut().zip(b_row.iter()) {
                            *dst += aik * *src;
                        }
                    }
                }
            }
        }
    }
}

pub fn run_gemm_bench(size: usize, iters: usize) -> GemmBenchResult {
    run_gemm_bench_mt(size, iters, 1)
}

pub fn run_gemm_bench_mt(size: usize, iters: usize, threads: usize) -> GemmBenchResult {
    let active_threads = threads.max(1).min(size.max(1));
    let a = fill_matrix(size * size, 0x9E37_79B9_7F4A_7C15);
    let b = fill_matrix(size * size, 0xBF58_476D_1CE4_E5B9);
    let mut c = vec![0.0f32; size * size];
    let tile = 32usize.min(size);
    let rows_per_thread = (size + active_threads - 1) / active_threads;
    let chunk_len = rows_per_thread * size;

    let start = Instant::now();
    for _ in 0..iters {
        if active_threads == 1 {
            gemm_rows(&a, &b, &mut c, 0, size, tile);
        } else {
            thread::scope(|scope| {
                for (idx, chunk) in c.chunks_mut(chunk_len).enumerate() {
                    let row_start = idx * rows_per_thread;
                    let a_ref = &a;
                    let b_ref = &b;
                    scope.spawn(move || {
                        gemm_rows(a_ref, b_ref, chunk, row_start, size, tile);
                    });
                }
            });
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let total_flops = 2.0 * (size as f64).powi(3) * iters as f64;
    let checksum: f64 = c.iter().step_by(size.max(1)).map(|v| *v as f64).sum();
    GemmBenchResult {
        size,
        iters,
        threads: active_threads,
        elapsed_ms: elapsed * 1000.0,
        gflops: total_flops / elapsed.max(1e-9) / 1e9,
        checksum,
    }
}

pub fn bench_result_json(result: &GemmBenchResult) -> String {
    format!(
        "{{\n  \"size\": {},\n  \"iters\": {},\n  \"threads\": {},\n  \"elapsed_ms\": {:.3},\n  \"gflops\": {:.3},\n  \"checksum\": {:.6}\n}}",
        result.size, result.iters, result.threads, result.elapsed_ms, result.gflops, result.checksum
    )
}
