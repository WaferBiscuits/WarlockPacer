import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

def percentile(sorted_values, p):
    if not sorted_values:
        return 0.0
    idx = round((len(sorted_values) - 1) * p)
    return sorted_values[min(max(idx, 0), len(sorted_values) - 1)]

def main():
    checkpoint = sys.argv[1]
    report_path = sys.argv[2]
    safetensors_path = sys.argv[3]

    model_dir = os.environ.get("MODEL_DIR")
    if model_dir:
        sys.path.insert(0, model_dir)
    from model import Brain, DQN

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    mortal_sd = state["mortal"]
    dqn_sd = state["current_dqn"]

    expected_in_channels = 1012
    conv_weights = {
        key: value
        for key, value in mortal_sd.items()
        if value.ndim == 3 and int(value.shape[2]) == 3
    }
    stem_key = next(
        key for key, value in conv_weights.items() if int(value.shape[1]) == expected_in_channels
    )
    conv_channels = int(conv_weights[stem_key].shape[0])
    in_channels = int(conv_weights[stem_key].shape[1])
    num_blocks = sum(1 for key in mortal_sd if key.endswith(".res_unit.0.weight"))

    brain = Brain(
        conv_channels=conv_channels, num_blocks=num_blocks, is_oracle=False, version=4
    ).eval()
    dqn = DQN(version=4).eval()
    try:
        brain.load_state_dict(mortal_sd, strict=True)
        dqn.load_state_dict(dqn_sd, strict=True)
    except RuntimeError as error:
        print("first mortal keys:", list(mortal_sd)[:12])
        print("first dqn keys:", list(dqn_sd)[:12])
        raise error

    parameter_count = sum(p.numel() for p in brain.parameters()) + sum(
        p.numel() for p in dqn.parameters()
    )

    obs = torch.randn(1, in_channels, 34)
    mask = torch.ones(1, 46, dtype=torch.bool)
    batch = 256
    batch_obs = torch.randn(batch, in_channels, 34)
    batch_mask = torch.ones(batch, 46, dtype=torch.bool)

    sweep = []
    for thread_count in (1, 2, 4):
        torch.set_num_threads(thread_count)
        latencies = []
        with torch.inference_mode():
            for _ in range(10):
                phi = brain(obs)
                _ = dqn(phi, mask)
            for _ in range(100):
                started = time.perf_counter()
                phi = brain(obs)
                _ = dqn(phi, mask)
                latencies.append((time.perf_counter() - started) * 1000.0)
            rounds = 5
            started = time.perf_counter()
            for _ in range(rounds):
                phi = brain(batch_obs)
                _ = dqn(phi, batch_mask)
            batch_elapsed = time.perf_counter() - started
        latencies.sort()
        sweep.append(
            {
                "threads": thread_count,
                "batch1_p50_ms": percentile(latencies, 0.50),
                "batch1_p95_ms": percentile(latencies, 0.95),
                "batch1_mean_ms": statistics.fmean(latencies),
                "batch256_states_per_second": (batch * rounds) / batch_elapsed,
            }
        )

    report = {
        "checkpoint": Path(checkpoint).name,
        "in_channels": in_channels,
        "conv_channels": conv_channels,
        "num_blocks": num_blocks,
        "parameter_count": parameter_count,
        "torch_version": torch.__version__,
        "threads_sweep": sweep,
    }
    Path(report_path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))

    from safetensors.torch import save_file
    merged = {f"mortal.{k}": v.contiguous() for k, v in mortal_sd.items()}
    merged.update({f"dqn.{k}": v.contiguous() for k, v in dqn_sd.items()})
    save_file(merged, safetensors_path, metadata={"format": "mortal-582500-v4"})

if __name__ == "__main__":
    main()
