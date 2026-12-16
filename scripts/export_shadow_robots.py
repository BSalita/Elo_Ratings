"""Write shadow_robots.parquet for the Brill Elo app from the leaderboard's replay views.

Current version only: one replay model per shadow robot.
  S:MortyAI       models.json "default" (the prod model the leaderboard replays: prod1214 on 2026-12-16)
  S:MortyAINovel  the newest model whose "entrant" starts with "Morty AI Novel" (novel1214 on 2026-12-16)
--robot S:MortyAI=prod1214 overrides one.

Usage:
  python scripts/export_shadow_robots.py [--replay-dir .../data/brill-replay] [--out <dir>] [--robot ID=KEY]
The output goes to BRILL_ELO_CACHE_DIR (elo/data/brill by default) unless --out is given.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from datetime import datetime

import polars as pl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import brill_shadows  # noqa: E402
import elo_brill  # noqa: E402

DEFAULT_REPLAY_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "brill-replay"


def current_models(models: dict) -> dict[str, str]:
    """{shadow id: model key} of the current versions."""
    picked = {"S:MortyAI": models["default"]}
    novel = [(m.get("added", ""), key) for key, m in models["models"].items()
             if (m.get("entrant") or "").startswith("Morty AI Novel")]
    if novel:
        picked["S:MortyAINovel"] = max(novel)[1]
    return picked


def main() -> None:
    start = datetime.now()
    print(f"start {start:%Y-%m-%d %H:%M:%S}")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay-dir", type=pathlib.Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--out", type=pathlib.Path, default=elo_brill.CACHE_DIR)
    parser.add_argument("--robot", action="append", default=[], help="ID=MODEL_KEY, e.g. S:MortyAI=prod1214")
    args = parser.parse_args()

    models = json.loads((args.replay_dir / "models.json").read_text(encoding="utf-8"))
    picked = current_models(models)
    for item in args.robot:
        pid, key = item.split("=", 1)
        picked[pid] = key
    frames = []
    for pid, key in picked.items():
        if pid not in brill_shadows.SHADOW_ROBOTS:
            raise SystemExit(f"unknown shadow robot {pid}; known: {list(brill_shadows.SHADOW_ROBOTS)}")
        path = args.replay_dir / "board-table" / "views" / f"replay-{key}" / "boards.parquet"
        replay = pl.read_parquet(path)  # fail fast when the view is missing
        model = models["models"][key]["name"]
        frame = brill_shadows.raw_from_replay(replay, pid, brill_shadows.SHADOW_ROBOTS[pid]["name"], key, model)
        print(f"{pid}: {key}, {frame.height} boards, {frame['tournament_id'].n_unique()} events, "
              f"{replay['date'].min()} to {replay['date'].max()}")
        frames.append(frame)
    out = args.out / brill_shadows.SHADOW_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pl.concat(frames).write_parquet(tmp)
    for _ in range(5):  # the app may be reading it
        try:
            tmp.replace(out)
            break
        except PermissionError:
            time.sleep(1)
    else:
        raise SystemExit(f"could not replace {out}")
    end = datetime.now()
    print(f"wrote {out}\nend {end:%Y-%m-%d %H:%M:%S} elapsed {end - start}")


if __name__ == "__main__":
    main()
