import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch


def percentile(values, p):
    if not values:
        return 0.0
    index = round((len(values) - 1) * p)
    return values[min(max(index, 0), len(values) - 1)]


def read_states(path):
    with open(path, "rb") as handle:
        magic = handle.read(8)
        if magic != b"J4CSTAT1":
            raise ValueError(f"unexpected state magic: {magic!r}")
        count, planes, tiles, slots = struct.unpack("<IIII", handle.read(16))
        plane_bytes = count * planes * tiles * 4
        mask_bytes = count * slots * 4
        plane_values = np.frombuffer(handle.read(plane_bytes), dtype="<f4")
        mask_values = np.frombuffer(handle.read(mask_bytes), dtype="<f4")
    obs = plane_values.reshape(count, planes, tiles).astype(np.float32).copy()
    mask = mask_values.reshape(count, slots).astype(np.float32).copy()
    return obs, mask


def main():
    checkpoint = sys.argv[1]
    states_path = sys.argv[2]
    reference_dir = Path(sys.argv[3])
    safetensors_out = sys.argv[4]
    report_out = sys.argv[5]
    reference_dir.mkdir(parents=True, exist_ok=True)

    model_dir = os.environ.get("MODEL_DIR")
    if model_dir:
        sys.path.insert(0, model_dir)
    from model import Brain, DQN

    manifest = torch.load(checkpoint, weights_only=True, map_location="cpu")
    mortal_sd = manifest["mortal"]
    dqn_sd = manifest["current_dqn"]

    conv_weights = {
        key: value
        for key, value in mortal_sd.items()
        if value.ndim == 3 and int(value.shape[2]) == 3
    }
    obs, mask = read_states(states_path)
    planes = int(obs.shape[1])

    stem_key = next(
        key for key, value in conv_weights.items() if int(value.shape[1]) == planes
    )
    conv_channels = int(conv_weights[stem_key].shape[0])
    num_blocks = sum(1 for key in mortal_sd if key.endswith(".res_unit.0.weight"))

    brain = Brain(
        conv_channels=conv_channels, num_blocks=num_blocks, is_oracle=False, version=4
    ).eval()
    dqn = DQN(version=4).eval()
    brain.load_state_dict(mortal_sd, strict=True)
    dqn.load_state_dict(dqn_sd, strict=True)

    parameter_count = sum(p.numel() for p in brain.parameters()) + sum(
        p.numel() for p in dqn.parameters()
    )

    obs_tensor = torch.from_numpy(obs)
    mask_tensor = torch.from_numpy(mask).bool()

    sweep = []
    with torch.inference_mode():
        for thread_count in (1, 2, 3, 4):
            torch.set_num_threads(thread_count)
            phi = brain(obs_tensor)
            q = dqn(phi, mask_tensor)
            batch_q = q.masked_fill(~mask_tensor, 0.0).to(torch.float32).contiguous()
            batch_argmax = q.masked_fill(~mask_tensor, -1e30).argmax(-1).to(torch.int64)
            latencies = []
            for _ in range(10):
                torch.set_num_threads(thread_count)
                for _ in range(2):
                    single_obs = obs_tensor[:1]
                    single_mask = mask_tensor[:1]
                    _ = dqn(brain(single_obs), single_mask)
            for _ in range(60):
                single_obs = obs_tensor[:1]
                single_mask = mask_tensor[:1]
                started = time.perf_counter()
                _ = dqn(brain(single_obs), single_mask)
                latencies.append((time.perf_counter() - started) * 1000.0)
            latencies.sort()
            rounds = 3
            started = time.perf_counter()
            for _ in range(rounds):
                _ = dqn(brain(obs_tensor), mask_tensor)
            elapsed = time.perf_counter() - started
            sweep.append(
                {
                    "threads": thread_count,
                    "batch_q_digest": float(batch_q.double().sum().item()),
                    "batch_argmax_digest": int(batch_argmax.sum().item()),
                    "batch1_p50_ms": percentile(latencies, 0.50),
                    "batch1_p95_ms": percentile(latencies, 0.95),
                    "states_per_second": obs.shape[0] * rounds / elapsed,
                }
            )

        torch.set_num_threads(4)
        for _ in range(3):
            _ = dqn(brain(obs_tensor), mask_tensor)
        t_stem = 0.0
        t_blocks = 0.0
        t_tail = 0.0
        t_dqn = 0.0
        t_conv = 0.0
        t_ca = 0.0
        t_act = 0.0
        breakdown_rounds = 3
        for _ in range(breakdown_rounds):
            t0 = time.perf_counter()
            h = brain.encoder.net[0](obs_tensor)
            t1 = time.perf_counter()
            t_stem += t1 - t0
            for idx in range(1, num_blocks + 1):
                blk = brain.encoder.net[idx]
                c0 = time.perf_counter()
                b = blk.res_unit[0](h)
                b = blk.res_unit[1](b)
                c1 = time.perf_counter()
                b = blk.res_unit[2](b)
                c2 = time.perf_counter()
                b = blk.res_unit[3](b)
                b = blk.res_unit[4](b)
                c3 = time.perf_counter()
                b = blk.res_unit[5](b)
                c4 = time.perf_counter()
                b = blk.ca(b)
                c5 = time.perf_counter()
                h = h + b
                c6 = time.perf_counter()
                t_act += (c1 - c0) + (c3 - c2) + (c6 - c5)
                t_conv += (c2 - c1) + (c4 - c3)
                t_ca += c5 - c4
            t2 = time.perf_counter()
            t_blocks += t2 - t1
            for idx in range(num_blocks + 1, len(brain.encoder.net)):
                h = brain.encoder.net[idx](h)
            phi_b = brain.actv(h)
            t3 = time.perf_counter()
            _ = dqn(phi_b, mask_tensor)
            t4 = time.perf_counter()
            t_tail += t3 - t2
            t_dqn += t4 - t3
        scale = 1000.0 / (obs.shape[0] * breakdown_rounds)
        stage_breakdown_4t_ms_per_state = {
            "stem": t_stem * scale,
            "blocks_total": t_blocks * scale,
            "blocks_conv": t_conv * scale,
            "blocks_bn_mish_add": t_act * scale,
            "blocks_ca": t_ca * scale,
            "tail": t_tail * scale,
            "dqn": t_dqn * scale,
        }

        stem_out = brain.encoder.net[0](obs_tensor)
        first_block = brain.encoder.net[1]
        res_unit_out = first_block.res_unit(stem_out)
        mean_stat = res_unit_out.mean(-1)
        peak_stat = res_unit_out.amax(-1)
        gate = (
            first_block.ca.shared_mlp(mean_stat) + first_block.ca.shared_mlp(peak_stat)
        ).sigmoid()
        ca_out = gate.unsqueeze(-1) * res_unit_out
        block_out = ca_out + stem_out
        phi = brain(obs_tensor)
        q = dqn(phi, mask_tensor)

    legal = mask_tensor
    q_legal = q.masked_fill(~legal, 0.0)
    reference = q_legal.to(torch.float32).contiguous().numpy()
    reference.tofile(reference_dir / "torch_q.f32")
    stem_out.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_stem.f32")
    res_unit_out.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_resunit1.f32")
    mean_stat.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_mean1.f32")
    peak_stat.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_max1.f32")
    gate.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_gate1.f32")
    ca_out.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_ca1.f32")
    block_out.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_block1.f32")
    phi.to(torch.float32).contiguous().numpy().tofile(reference_dir / "torch_phi.f32")
    argmax_reference = q.argmax(-1).to(torch.int64).numpy()

    merged = {f"mortal.{key}": value.contiguous() for key, value in mortal_sd.items()}
    merged.update({f"dqn.{key}": value.contiguous() for key, value in dqn_sd.items()})
    from safetensors.torch import save_file

    save_file(merged, safetensors_out, metadata={"format": "mortal-582500-v4"})

    report = {
        "backend": "torch",
        "torch_version": torch.__version__,
        "mkldnn_available": bool(getattr(torch.backends, "mkldnn", None) and torch.backends.mkldnn.is_available()),
        "mkldnn_enabled": bool(getattr(torch.backends, "mkldnn", None) and torch.backends.mkldnn.enabled),
        "mkl_available": bool(getattr(torch.backends, "mkl", None) and torch.backends.mkl.is_available()),
        "openmp_available": bool(getattr(torch.backends, "openmp", None) and torch.backends.openmp.is_available()),
        "parameter_count": parameter_count,
        "conv_channels": conv_channels,
        "num_blocks": num_blocks,
        "states": int(obs.shape[0]),
        "sweep": sweep,
        "stage_breakdown_4t_ms_per_state": stage_breakdown_4t_ms_per_state,
        "argmax_digest": int(argmax_reference.sum()),
        "legal_slot_sum": float(reference.sum()),
    }
    Path(report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
