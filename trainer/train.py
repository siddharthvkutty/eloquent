"""Trains ELOquent's network on self-play games.

    .venv/bin/python trainer/train.py data/gen1.bin --out data/gen1.net

For every saved position the network guesses how well the side to move will do, from
0 (loses) to 1 (wins). It is then nudged towards what really happened: a mix of the
game's result and the score the search gave. Repeated over millions of positions,
that is all the learning there is.

The positions are unpacked on the graphics card, so the CPU has little to do.
The record format is described in src/selfplay.rs and the network in src/nnue.rs.
"""

import argparse
import os
import time

import numpy as np
import torch

HIDDEN = 256
INPUTS = 768
HIDDEN_ONE = 255  # How the engine stores 1.0 for hidden values...
OUTPUT_ONE = 64  # ...and for output weights.
SCALE = 400  # An output of 1.0 means 400 centipawns.
LIMIT = 127 / OUTPUT_ONE  # Larger weights would overflow the engine's integers.
MAGIC = b"ELOQNET1"

RECORD = np.dtype([
    ("occupied", "<i8"), ("codes", "u1", 16), ("score", "<i2"),
    ("result", "u1"), ("unused1", "u1"), ("ply", "<u2"), ("unused2", "<u2"),
])
assert RECORD.itemsize == 32


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = torch.nn.EmbeddingBag(INPUTS, HIDDEN, mode="sum")
        self.bias = torch.nn.Parameter(torch.empty(HIDDEN).uniform_(-0.1, 0.1))
        self.output = torch.nn.Linear(2 * HIDDEN, 1)
        torch.nn.init.uniform_(self.inputs.weight, -0.1, 0.1)
        torch.nn.init.uniform_(self.output.weight, -0.1, 0.1)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, us, them, offsets):
        views = [self.inputs(view, offsets) + self.bias for view in (us, them)]
        return self.output(torch.cat(views, 1).clamp(0, 1).square()).squeeze(1)

    @torch.no_grad()
    def clip(self):
        self.inputs.weight.clamp_(-LIMIT, LIMIT)
        self.bias.clamp_(-LIMIT, LIMIT)
        self.output.weight.clamp_(-LIMIT, LIMIT)

    def to_bytes(self):
        """The engine's file format: everything rounded to small integers."""
        def ints(tensor, one, kind):
            return np.round(tensor.detach().cpu().double().numpy() * one).astype(kind).tobytes()

        return b"".join([
            MAGIC,
            ints(self.inputs.weight, HIDDEN_ONE, "<i2"),
            ints(self.bias, HIDDEN_ONE, "<i2"),
            ints(self.output.weight, OUTPUT_ONE, "<i2"),
            ints(self.output.bias, HIDDEN_ONE * OUTPUT_ONE, "<i4"),
        ])

    @torch.no_grad()
    def load(self, path):
        """Carries on from an engine network file."""
        with open(path, "rb") as file:
            data = file.read()
        numbers = HIDDEN * (INPUTS + 3)
        if not data.startswith(MAGIC) or len(data) != len(MAGIC) + 2 * numbers + 4:
            raise SystemExit(f"{path} is not a network file")
        weights = np.frombuffer(data, "<i2", numbers, len(MAGIC)).reshape(-1, HIDDEN)
        weights = torch.from_numpy(weights.astype(np.float32))
        self.inputs.weight.copy_(weights[:INPUTS] / HIDDEN_ONE)
        self.bias.copy_(weights[INPUTS] / HIDDEN_ONE)
        self.output.weight.copy_(weights[INPUTS + 1:].reshape(1, -1) / OUTPUT_ONE)
        bias = np.frombuffer(data, "<i4", 1, len(data) - 4)[0]
        self.output.bias.fill_(float(bias) / (HIDDEN_ONE * OUTPUT_ONE))


class Data:
    """All records, kept on the graphics card."""

    def __init__(self, paths, device):
        records = np.concatenate([np.fromfile(path, RECORD) for path in paths])
        self.occupied = torch.from_numpy(records["occupied"].copy()).to(device)
        self.codes = torch.from_numpy(records["codes"].copy()).to(device)
        self.score = torch.from_numpy(records["score"].copy()).to(device)
        self.result = torch.from_numpy(records["result"].copy()).to(device)
        self.squares = torch.arange(64, device=device)

    def __len__(self):
        return len(self.occupied)

    def batch(self, rows):
        """Which inputs are on in each position, seen by both sides."""
        present = (self.occupied[rows, None] >> self.squares & 1).bool()
        counts = present.sum(1)
        offsets = counts.cumsum(0) - counts
        row, square = present.nonzero(as_tuple=True)
        # The n-th occupied square of a position has the n-th 4-bit code.
        n = torch.arange(len(row), device=row.device) - offsets[row]
        code = (self.codes[rows][row, n // 2] >> (n % 2 * 4) & 15).long()
        piece, theirs = code & 7, code >> 3
        us = (theirs * 6 + piece) * 64 + square
        # The other side sees the colours swapped and the board upside down.
        them = ((1 - theirs) * 6 + piece) * 64 + (square ^ 56)
        return us, them, offsets

    def target(self, rows, result_weight):
        expected = torch.sigmoid(self.score[rows].float() / SCALE)
        return expected.lerp(self.result[rows].float() / 2, result_weight)


def main():
    parser = argparse.ArgumentParser(description="Train a network on self-play games.")
    parser.add_argument("data", nargs="+", help="files written by `eloquent selfplay`")
    parser.add_argument("--out", required=True, help="network file to write")
    parser.add_argument("--start", help="network file to carry on from (default: random)")
    parser.add_argument("--result-weight", type=float, default=0.5,
                        help="1 learns only from game results, 0 only from search scores. Use 1 for "
                             "the first generation, whose scores come from a random network")
    parser.add_argument("--epochs", type=int, default=20, help="passes over the data")
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--rate", type=float, default=1e-3, help="how big the first nudges are")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Data(args.data, device)
    # Hold back the last 5%, to tell learning from memorising. Neighbouring
    # positions share a game, so random picks would leak answers.
    held_back = len(data) // 20
    train = len(data) - held_back
    if not held_back:
        raise SystemExit("not enough positions to train on")
    test_rows = torch.arange(train, len(data), device=device).split(args.batch)

    network = Network().to(device)
    if args.start:
        network.load(args.start)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.rate)
    steps = args.epochs * -(-train // args.batch)
    # Big steps first, then ever smaller ones to settle down.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, args.rate / 100)

    def error(rows):
        guess = torch.sigmoid(network(*data.batch(rows)))
        return (guess - data.target(rows, args.result_weight)).square()

    @torch.no_grad()
    def test_error():
        return sum(error(rows).sum().item() for rows in test_rows) / held_back

    print(f"{train} positions to learn from, {held_back} held back, on {device}")
    print(f"before: test error {test_error():.5f}")
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        total = torch.zeros((), device=device)
        for rows in torch.randperm(train, device=device).split(args.batch):
            loss = error(rows).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            network.clip()
            total += loss.detach() * len(rows)
        speed = epoch * train / (time.time() - start)
        print(f"epoch {epoch}: training error {total.item() / train:.5f}, "
              f"test error {test_error():.5f}, {speed / 1e6:.2f}M positions/s", flush=True)

    with open(args.out, "xb") as file:
        file.write(network.to_bytes())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
