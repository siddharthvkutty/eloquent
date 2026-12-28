"""The learning loop: ELOquent teaches itself, round after round.

    .venv/bin/python trainer/learn.py

Each round:
  1. the best network so far plays itself and saves the games
  2. a new network trains on the recent games
  3. the new one plays a match against the best, and replaces it only if stronger
  4. the outcome is added to data/log.jsonl

Stop it whenever you like with Ctrl-C and run the same command to carry on. At most
the match or training in progress is repeated; finished games are never lost.
Everything runs on three CPU cores, at low priority.
"""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "target/release/eloquent"
CORES = 3
# Rounds of games to train on. Older ones were played by weaker networks.
WINDOW = 5
# Games against Gen 0 after each promotion, enough for about +-30 Elo.
MEASURE_GAMES = 400
ELO = re.compile(r"(\d+) games: .*?([+-]\d+) Elo \(95%: ([+-]\d+) to ([+-]\d+)\)")


def engine(*args, accept=(0,)):
    """Runs an engine command, passes on its output, and returns (exit code, output)."""
    process = subprocess.Popen([ENGINE, *map(str, args)], stdout=subprocess.PIPE, text=True)
    lines = []
    for line in process.stdout:
        print("   ", line, end="", flush=True)
        lines.append(line)
    code = process.wait()
    if code not in accept:
        raise SystemExit(f"eloquent {args[0]} failed with exit code {code}")
    return code, "".join(lines)


def elo_from(output):
    """The last Elo estimate the engine printed."""
    games, elo, low, high = map(int, ELO.findall(output)[-1])
    return {"games": games, "elo": elo, "low": low, "high": high}


def play_round(folder, log, positions):
    number = len(log) + 1
    promotions = [entry for entry in log if entry["promoted"]]
    generation = len(promotions)
    net = lambda n: folder / f"round-{n:03}.net"
    best = net(promotions[-1]["round"] if promotions else 0)
    print(f"\n=== Round {number}: generation {generation} ({best.name}) plays itself", flush=True)
    games = lambda n: folder / f"round-{n:03}.bin"
    engine("selfplay", best, games(number), positions, CORES)

    # A random network's games teach through their results alone, since its scores
    # mean nothing. Once there are better games to learn from, drop them.
    players = [entry["player"] for entry in log] + [generation]
    recent = [n for n, player in enumerate(players, 1) if player > 0 or generation == 0][-WINDOW:]
    new = net(number)
    if not new.exists():
        print(f"=== Round {number}: training on the games of rounds {recent}", flush=True)
        unfinished = new.with_suffix(".unfinished")
        unfinished.unlink(missing_ok=True)
        command = [sys.executable, ROOT / "trainer/train.py", *map(games, recent),
                   "--out", unfinished, "--seed", str(number),
                   "--result-weight", "0.5" if generation else "1"]
        if generation:
            command += ["--start", best]
        subprocess.run(command, check=True)
        unfinished.rename(new)

    print(f"=== Round {number}: is the new network stronger?", flush=True)
    code, output = engine("match", new, best, CORES, accept=(0, 2))
    entry = {
        "round": number,
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "player": generation,
        "promoted": code == 0,
        "match": elo_from(output),
    }
    if entry["promoted"]:
        print(f"=== Round {number}: generation {generation + 1} against Gen 0", flush=True)
        entry["against_gen0"] = elo_from(engine("measure", new, "gen0", MEASURE_GAMES, CORES)[1])
    return entry


def describe(entry):
    match = entry["match"]
    text = f"round {entry['round']:>3}  {entry['time']}  {match['elo']:+5} Elo  "
    if not entry["promoted"]:
        return text + "rejected"
    gen0 = entry["against_gen0"]
    text += f"PROMOTED to generation {entry['player'] + 1}, {gen0['elo']:+} Elo against Gen 0"
    return text + (" (stronger!)" if gen0["low"] > 0 else "")


def main():
    parser = argparse.ArgumentParser(description="Play, train, test, repeat.")
    parser.add_argument("--positions", type=int, default=2_000_000, help="per round")
    parser.add_argument("--rounds", type=int, help="stop after this many (default: never)")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="where everything is kept")
    args = parser.parse_args()

    # Inherited by every program started from here, so together they can never
    # use more than these cores.
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:CORES])
    os.nice(10)
    args.data.mkdir(parents=True, exist_ok=True)
    lock = open(args.data / "learn.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the learning loop is already running")

    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=ROOT, check=True)
    log_path = args.data / "log.jsonl"
    log = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
    for entry in log:
        print(describe(entry))
    if not (args.data / "round-000.net").exists():
        engine("newnet", args.data / "round-000.net", 1)

    played = 0
    while args.rounds is None or played < args.rounds:
        entry = play_round(args.data, log, args.positions)
        with open(log_path, "a") as file:
            file.write(json.dumps(entry) + "\n")
        log.append(entry)
        played += 1
        print(f"=== {describe(entry)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to carry on.")
