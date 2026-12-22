import json
import sys
from pathlib import Path

THREADS = (1, 2, 3, 4)


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    hardware = load(out_dir / "hardware_info.json") or {}
    torch_report = load(out_dir / "torch_report.json") or {}

    lines = []
    lines.append("### backend sweep")
    lines.append("")
    lines.append(
        f"runner `{hardware.get('model', 'unknown')}` / "
        f"{hardware.get('logical_cores', '?')} vCPU / "
        f"L3 `{hardware.get('l3_cache', '?')}` / "
        f"mem `{hardware.get('mem_total_mib', '?')} MiB`"
    )
    lines.append("")
    lines.append(
        f"flags `{' '.join(sorted(hardware.get('flags', []))) or 'unknown'}`"
    )
    lines.append("")
    lines.append(
        f"torch `{torch_report.get('torch_version', '?')}` "
        f"mkldnn=`{torch_report.get('mkldnn_available')}` "
        f"mkl=`{torch_report.get('mkl_available')}` "
        f"openmp=`{torch_report.get('openmp_available')}`"
    )
    lines.append("")
    lines.append("#### throughput and latency by thread count")
    lines.append("")
    lines.append("| backend | isa | threads | batch=1 p50 ms | batch=256 states/s | legal dQ max | argmax |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for entry in torch_report.get("sweep", []):
        lines.append(
            f"| torch | oneDNN | {entry['threads']} | {entry['batch1_p50_ms']:.3f} | "
            f"{entry['states_per_second']:.1f} | reference | reference |"
        )
    for backend in ("candle", "fast"):
        for threads in THREADS:
            report = load(out_dir / f"{backend}_check_{threads}t.json")
            if not report:
                lines.append(f"| {backend} | - | {threads} | missing | missing | missing | missing |")
                continue
            lines.append(
                f"| {backend} | {report.get('simd', '-')} | {threads} | "
                f"{report['batch1_p50_ms']:.3f} | "
                f"{report['throughput_states_per_second']:.1f} | "
                f"{report['legal_slot_max_abs_diff']:.2e} | "
                f"{report['argmax_agreement']:.4f} |"
            )
    for simd in ("scalar", "avx2", "avx512"):
        for threads in (1, 4):
            report = load(out_dir / f"fast_{simd}_check_{threads}t.json")
            if not report:
                continue
            lines.append(
                f"| fast-forced | {report.get('simd', simd)} | {threads} | "
                f"{report['batch1_p50_ms']:.3f} | "
                f"{report['throughput_states_per_second']:.1f} | "
                f"{report['legal_slot_max_abs_diff']:.2e} | "
                f"{report['argmax_agreement']:.4f} |"
            )
    lines.append("")
    lines.append("#### invariance across thread counts")
    lines.append("")
    lines.append("| backend | layer | max dQ across 1..4 threads |")
    lines.append("|---|---|---:|")

    digest_lines = []
    torch_digests = {
        entry["threads"]: (entry.get("batch_q_digest"), entry.get("batch_argmax_digest"))
        for entry in torch_report.get("sweep", [])
    }
    if torch_digests:
        unique_q = {value[0] for value in torch_digests.values()}
        unique_argmax = {value[1] for value in torch_digests.values()}
        digest_lines.append(
            f"| torch | batch q digests identical | {'yes' if len(unique_q) == 1 else 'no'} |"
        )
        digest_lines.append(
            f"| torch | batch argmax digests identical | {'yes' if len(unique_argmax) == 1 else 'no'} |"
        )

    fields = (
        "stem_max_abs_diff",
        "resunit1_max_abs_diff",
        "gate1_max_abs_diff",
        "ca1_max_abs_diff",
        "block1_max_abs_diff",
        "phi_max_abs_diff",
        "legal_slot_max_abs_diff",
        "argmax_agreement",
    )
    for backend in ("candle", "fast"):
        reports = [
            load(out_dir / f"{backend}_check_{threads}t.json") for threads in THREADS
        ]
        reports = [report for report in reports if report]
        if not reports:
            continue
        for field in fields:
            values = [report[field] for report in reports]
            if field == "argmax_agreement":
                worst = min(values)
                digest_lines.append(
                    f"| {backend} | {field} (min across threads) | {worst:.4f} |"
                )
            else:
                worst = max(values)
                digest_lines.append(f"| {backend} | {field} | {worst:.2e} |")
    lines.extend(digest_lines)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
