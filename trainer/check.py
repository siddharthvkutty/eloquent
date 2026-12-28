"""Checks that the engine and the trainer agree on what a network says.

    .venv/bin/python trainer/check.py data/gen1.net data/gen1.bin

The two are separate programs in separate languages. If one had the board upside
down, training would look fine and the engine would still play badly.
"""

import subprocess
import sys

import numpy as np
import torch

from train import RECORD, SCALE, Data, Network

ENGINE = "target/release/eloquent"


def fen(record):
    """A record as a FEN. The side to move is always written as White."""
    board, n = ["1"] * 64, 0
    for square in range(64):
        if int(record["occupied"]) >> square & 1:
            code = int(record["codes"][n // 2]) >> (n % 2 * 4) & 15
            letter = "PNBRQK"[code & 7]
            board[square] = letter.lower() if code & 8 else letter
            n += 1
    ranks = ("".join(board[rank * 8:rank * 8 + 8]) for rank in reversed(range(8)))
    return "/".join(ranks) + " w - - 0 1"


def main():
    net_path, data_path = sys.argv[1:]
    records = np.fromfile(data_path, RECORD)
    rows = np.random.default_rng(1).choice(len(records), min(2000, len(records)), replace=False)

    commands = [f"setoption name EvalFile value {net_path}"]
    for record in records[rows]:
        commands += [f"position fen {fen(record)}", "eval"]
    reply = subprocess.run([ENGINE], input="\n".join(commands) + "\n",
                           capture_output=True, text=True, check=True).stdout
    engine = np.array([int(line.split()[-1]) for line in reply.splitlines() if "eval cp" in line])
    assert len(engine) == len(rows), f"the engine rejected something:\n{reply[:500]}"

    network = Network()
    network.load(net_path)
    data = Data([data_path], "cpu")
    with torch.no_grad():
        trainer = network(*data.batch(torch.from_numpy(rows))).numpy() * SCALE

    # The file holds rounded weights, so only the engine's integer division differs.
    gap = np.abs(engine - trainer)
    print(f"{len(rows)} positions, scores from {engine.min()} to {engine.max()}: "
          f"largest difference {gap.max():.2f} centipawns")
    assert gap.max() < 2, "the engine and the trainer disagree"


if __name__ == "__main__":
    main()
