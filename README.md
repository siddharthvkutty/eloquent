<h1 align="center">♞ ELOquent</h1>

<p align="center">A chess engine that teaches itself.<br>It starts out knowing only the rules, and learns from its own games.</p>

<p align="center">
  <img src="docs/game.png" alt="The final position of a game in which generation 11 of ELOquent, with its learned evaluation, checkmates the hand-written version on move 26" width="860">
</p>

The name is a play on Elo, the rating system chess uses. ELOquent is written in Rust with no dependencies, and plays on Lichess as [ELOquentBot](https://lichess.org/@/ELOquentBot).

## What it learns

A chess engine has two parts. The **search** looks ahead through millions of possible moves. The **evaluation** looks at a position and says who is winning.

ELOquent's search is written by hand. Its evaluation is a small neural network that begins as random numbers, and nobody tells it what a good position looks like. It has never seen a human game or another engine's opinion.

This is what it thinks each piece is worth:

<p align="center">
  <img src="docs/values.png" alt="Piece values. The random network gives every piece 0. Generation 11 gives a pawn 3.2, a knight 6.9, a bishop 7.9, a rook 12.7 and a queen 22.9" width="860">
</p>

Chess books say 1, 3, 3, 5 and 9. After two rounds of learning, ELOquent had found the same order by itself, using nothing but its own games. Its numbers are on a bigger scale, so compare the proportions: it now rates a queen at about 7 pawns, up from 3 in generation 1.

## How it learns

1. **Play.** The best network plays itself until it has saved 2 million positions.
2. **Train.** A new network learns from those games: who won, and what the search found.
3. **Test.** The new network plays the old one. It takes over only if the results show it is really stronger, not lucky.
4. **Repeat.**

<p align="center">
  <img src="docs/loop.png" alt="The learning loop in a terminal, showing eleven promoted generations, the last two marked as stronger than Gen 0, and a twelfth round in progress" width="860">
</p>

## Progress

Every new generation also plays 400 games against **Gen 0**, a version with a hand-written evaluation. Beating it was the first big goal, and **generation 10 was the first to clearly do it**, after about six hours of learning.

| Generation | Score against the one before | Score against Gen 0 |
|---|---|---|
| 1 | 99% or more | 1% or less |
| 2 | 99% or more | 4% |
| 3 | 77% | 14% |
| 4 | 75% | 21% |
| 5 | 65% | 30% |
| 6 | 66% | 36% |
| 7 | 77% | 45% |
| 8 | 60% | 50% |
| 9 | 61% | 54% |
| 10 | 54% | 55% |
| 11 | 53% | 57% |

At 50% it would be exactly as strong as Gen 0.

These games are very quick. With more time to think, generation 11 did a little better and scored 60% over 414 games. It is the network the Lichess bot plays with.

For a sense of scale, in test games against Stockfish set to a limited strength, Gen 0 scored 52% against its 2300 level and 29% against its 2600 level.

## Play it

You need [Rust](https://rustup.rs) and a processor with AVX2, which most PCs since about 2015 have.

```sh
git clone https://github.com/siddharthvkutty/eloquent
cd eloquent
cargo run --release -- play
```

Type moves like `e2e4`. For a proper board, build it with `cargo build --release` and add `target/release/eloquent` to any chess program that supports UCI engines. The terminal game plays as Gen 0. In a chess program, set the `EvalFile` option to the full path of [`deploy/eloquent.net`](deploy/eloquent.net) to play the learned network.

## Teach it

This starts from a random network. It needs Python, and uses three processor cores. An NVIDIA graphics card makes the training step much faster.

```sh
python -m venv .venv
.venv/bin/pip install torch numpy
.venv/bin/python trainer/learn.py
```

A round took about 35 minutes on an i5-9400F and an RTX 3060. Stop it with `Ctrl-C` whenever you like, and run it again to carry on.

## Under the hood

- Alpha-beta search with a transposition table, null-move pruning and late move reductions
- Magic bitboards, with move generation checked against published position counts
- An NNUE network (768 inputs, 256 hidden values for each side) that updates only what a move changes
- Promotion matches decided by a sequential probability ratio test (SPRT)
- Rough hand-set piece values remain in the search, only to choose which captures to look at first and which to skip
