# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2024 Jong4C contributors

import json
import math
import pathlib
import re
import sys

SHARD_PATTERN = re.compile(r"shard-(\d+)-")


def shard_id(path: pathlib.Path):
    for part in reversed(path.parts):
        match = SHARD_PATTERN.search(part)
        if match:
            return int(match.group(1))
    return None


def load_reports(root: pathlib.Path):
    reports = []
    for path in sorted(root.rglob("arena_report.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        hw_path = path.parent / "hardware_info.json"
        hw = json.loads(hw_path.read_text(encoding="utf-8")) if hw_path.exists() else {}
        reports.append((path, data, hw))
    return reports


def aggregate(reports, expected_shards=None):
    total_sets = 0
    total_games = 0
    total_illegal = 0
    total_wall = 0.0
    ranks = [0, 0, 0, 0]
    champion_rank_sum = 0.0
    challengers = set()
    champions = set()
    hardware = []

    for _, data, hw in reports:
        games = int(data.get("games", 0))
        sets = int(data.get("sets", 0))
        total_sets += sets
        total_games += games
        total_illegal += int(data.get("illegal_moves", 0))
        total_wall = max(total_wall, float(data.get("wall_seconds", 0.0)))
        ranks[0] += int(data.get("rank1", 0))
        ranks[1] += int(data.get("rank2", 0))
        ranks[2] += int(data.get("rank3", 0))
        ranks[3] += int(data.get("rank4", 0))
        champion_rank_sum += float(data.get("champion_avg_rank", 0.0)) * games
        challengers.add(data.get("challenger", "unknown"))
        champions.add(data.get("champion", "unknown"))
        hardware.append(
            {
                "model": hw.get("model", "unknown"),
                "avx512f": "avx512f" in hw.get("flags", []),
                "avx2": "avx2" in hw.get("flags", []),
                "games": games,
                "games_per_second": data.get("games_per_second", 0.0),
            }
        )

    if total_games == 0:
        raise SystemExit("no games found in arena reports")

    shard_ids = sorted(
        {sid for sid in (shard_id(path) for path, _, _ in reports) if sid is not None}
    )
    missing_shards = (
        [index for index in range(expected_shards) if index not in set(shard_ids)]
        if expected_shards
        else []
    )

    rank_sum = sum((index + 1) * count for index, count in enumerate(ranks))
    mean_rank = rank_sum / total_games
    variance = (
        sum(((index + 1) - mean_rank) ** 2 * count for index, count in enumerate(ranks))
        / total_games
    )
    ci95 = 1.96 * math.sqrt(variance / total_games)

    return {
        "shards": len(reports),
        "shard_ids": shard_ids,
        "expected_shards": expected_shards,
        "missing_shards": missing_shards,
        "challenger": sorted(challengers),
        "champion": sorted(champions),
        "sets": total_sets,
        "games": total_games,
        "challenger_avg_rank": round(mean_rank, 6),
        "challenger_ci95_half_width": round(ci95, 6),
        "challenger_ci95_low": round(mean_rank - ci95, 6),
        "challenger_ci95_high": round(mean_rank + ci95, 6),
        "champion_avg_rank": round(champion_rank_sum / total_games, 6),
        "rank1": ranks[0],
        "rank2": ranks[1],
        "rank3": ranks[2],
        "rank4": ranks[3],
        "illegal_moves": total_illegal,
        "max_shard_wall_seconds": round(total_wall, 3),
        "hardware": hardware,
    }


def main():
    root = None
    expected_shards = None
    for arg in sys.argv[1:]:
        if arg.startswith("--expected-shards="):
            expected_shards = int(arg.split("=", 1)[1])
        elif root is None:
            root = pathlib.Path(arg)
    if root is None:
        root = pathlib.Path(".")
    reports = load_reports(root)
    if not reports:
        raise SystemExit(f"no arena_report.json found under {root}")
    summary = aggregate(reports, expected_shards)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["missing_shards"]:
        print(
            f"missing shards: {summary['missing_shards']} (expected {expected_shards})",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
