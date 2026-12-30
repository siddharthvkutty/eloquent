"""Draws the README's pictures from the real networks and games in data/.

    taskset -c 0-2 .venv/bin/python docs/images.py

Run it again after more rounds of learning to bring them up to date. Needs Chromium,
JetBrains Mono Nerd Font and Noto Sans Symbols 2.
"""

import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
DATA = ROOT / "data"
ENGINE = ROOT / "target/release/eloquent"
sys.path.insert(0, str(ROOT / "trainer"))
from check import fen  # noqa: E402
from train import RECORD  # noqa: E402

GLYPH = dict(zip("pnbrqk", "♟♞♝♜♛♚"))
NAMES = {"P": "Pawn", "N": "Knight", "B": "Bishop", "R": "Rook", "Q": "Queen"}
CSS = """
* { box-sizing: border-box; margin: 0 }
body { padding: 55px; height: 100vh; font: 15px/20px 'JetBrainsMono Nerd Font', monospace;
  color: #e6e6e6; background: linear-gradient(135deg, #3a2f5b, #1e2a45 50%, #15212e) }
.window { height: 100%; border-radius: 13px; overflow: hidden; background: #1e1e24;
  border: 1px solid #ffffff1a; box-shadow: 0 20px 45px #0007; display: flex; flex-direction: column }
.bar { height: 38px; flex: none; background: #26262e; text-align: center; position: relative;
  font: 13px/38px 'Noto Sans', sans-serif; color: #96969e }
.bar i { position: absolute; top: 13px; width: 12px; height: 12px; border-radius: 50% }
.body { flex: 1; padding: 24px }
b { color: #fff } .o { color: #d97757; font-weight: bold } .m { color: #96969e } .l { color: #7aa2f7 }
pre { font: inherit }
"""


def picture(name, title, body, width, height):
    dots = "".join(f'<i style="left:{x}px;background:{c}"></i>'
                   for x, c in ((16, "#ff5f57"), (36, "#febc2e"), (56, "#28c840")))
    page = (f'<!doctype html><meta charset="utf-8"><style>{CSS}</style><div class="window">'
            f'<div class="bar">{dots}{title}</div><div class="body">{body}</div></div>')
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "page.html"
        source.write_text(page)
        subprocess.run(["chromium", "--headless", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={folder}/profile", "--force-device-scale-factor=2",
                        f"--window-size={width},{height}", f"--screenshot={DOCS / name}",
                        source.as_uri()], check=True, capture_output=True)
    print(DOCS / name)


class Player:
    def __init__(self, net):
        self.process = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.send(f"setoption name EvalFile value {net}")

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def move(self, moves):
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.send("go nodes 5000")
        score = None
        for line in self.process.stdout:
            if found := re.search(r"score (cp|mate) (-?\d+)", line):
                score = found[1], int(found[2])
            if line.startswith("bestmove"):
                return line.split()[1], score


def push(board, move):
    """Plays a legal move on {square: letter}, castling and en passant included."""
    start, end, promotion = move[:2], move[2:4], move[4:]
    piece = board.pop(start)
    if piece in "Pp" and start[0] != end[0] and end not in board:
        del board[end[0] + start[1]]
    if piece in "Kk" and start[0] == "e" and end[0] in "gc":
        rook, to = ("h", "f") if end[0] == "g" else ("a", "d")
        board[to + end[1]] = board.pop(rook + end[1])
    if promotion:
        piece = promotion.upper() if piece == "P" else promotion
    board[end] = piece


def game(white, black):
    """One game from the usual starting position."""
    board = {f + r: p for r, row in (("8", "rnbqkbnr"), ("7", "p" * 8), ("2", "P" * 8), ("1", "RNBQKBNR"))
             for f, p in zip("abcdefgh", row)}
    players, moves, scores, seen = (Player(white), Player(black)), [], [], Counter()
    while True:
        side = len(moves) % 2
        move, score = players[side].move(moves)
        if move == "0000":
            mated = score is None or score[0] == "mate" or abs(score[1]) > 20_000
            ending = "checkmate" if mated else "stalemate"
            break
        push(board, move)
        moves.append(move)
        if side == 0:  # White's opinion, in pawns
            kind, n = score
            scores.append(max(-10, min(10, n / 100 if kind == "cp" else n * 1000)))
        seen[tuple(sorted(board.items())), side] += 1
        if max(seen.values()) == 3 or len(moves) == 400:
            ending = "draw"
            break
    for player in players:
        player.send("quit")
    return board, moves, scores, ending


def draw_game(nets):
    # Without a network the engine uses its hand-written evaluation.
    (new, new_name), (old, old_name) = nets[-1], ("", "Gen 0 (hand-written)")
    board, moves, scores, ending = game(new, old)
    print(f"{new_name} (White) against {old_name}: {ending} after {len(moves)} half-moves:", *moves)
    squares = ""
    for r in "87654321":
        for f in "abcdefgh":
            dark = ("abcdefgh".index(f) + int(r)) % 2 == 1
            colour = "#6d6399" if dark else "#c9c3e0"
            if f + r in (moves[-1][:2], moves[-1][2:4]):
                colour = "#d97757"
            piece = board.get(f + r, "")
            ink = "#fff;-webkit-text-stroke:1.5px #1e1e24;paint-order:stroke fill" if piece.isupper() else "#1e1e24"
            squares += f'<div style="background:{colour};color:{ink}">{GLYPH.get(piece.lower(), "")}</div>'
    if ending == "checkmate":
        winner = new_name if len(moves) % 2 else old_name
        result = f"{winner} wins by checkmate, move {(len(moves) + 1) // 2}"
    else:
        result = f"{ending}, move {(len(moves) + 1) // 2}"
    width, height = 400, 150
    x = lambda i: i * (width - 8) / max(1, len(scores) - 1) + 4
    y = lambda s: height / 2 - s * (height / 2 - 6) / 10
    line = " ".join(f"{x(i):.1f},{y(s):.1f}" for i, s in enumerate(scores))
    last = "".join(f"{n // 2 + 1:>3}. {moves[n]:<6} {moves[n + 1] if n + 1 < len(moves) else ''}\n"
                   for n in range(max(0, (len(moves) - 1) // 2 * 2 - 8), len(moves), 2))
    picture("game.png", "eloquent", f"""
<style>.board {{ display: grid; grid-template: repeat(8, 60px) / repeat(8, 60px); border-radius: 6px;
  overflow: hidden; font: 50px/72px 'Noto Sans Symbols 2'; text-align: center }}
  .body {{ display: flex; gap: 32px }}</style>
<div class="board">{squares}</div>
<div><p class="o">♞ Learned against hand-written</p><br>
<p><span class="m">White</span>  <b>{new_name}</b></p>
<p><span class="m">Black</span>  <b>{old_name}</b></p><br>
<p class="l">{result}</p><br>
<p class="m">How White rated its chances</p>
<svg width="{width}" height="{height}" style="display:block;margin:8px 0">
<line x1="0" x2="{width}" y1="{height / 2}" y2="{height / 2}" stroke="#55555f"/>
<text x="0" y="12" fill="#96969e" font-size="12">winning</text>
<text x="0" y="{height - 4}" fill="#96969e" font-size="12">losing</text>
<polyline points="{line}" fill="none" stroke="#d97757" stroke-width="2" stroke-linejoin="round"/></svg>
<br><p class="m">Last moves</p><pre>{last}</pre></div>""", 1076, 676)


def piece_values(nets):
    """What each network thinks a piece is worth: how much its score drops when one
    is taken off the board, averaged over 1,000 positions from self-play."""
    records = np.fromfile(sorted(DATA.glob("round-*.bin"))[0 if len(nets) < 3 else 1], RECORD)
    rng = np.random.default_rng(1)
    pairs = {p: [] for p in NAMES}
    for record in records[rng.choice(len(records), min(6000, len(records)), replace=False)]:
        rows = re.sub(r"\d", lambda n: "1" * int(n[0]), fen(record).split()[0])
        for piece, found in pairs.items():
            places = [i for i, c in enumerate(rows) if c == piece]
            if places and len(found) < 1000:
                i = rng.choice(places)
                found.append((rows, rows[:i] + "1" + rows[i + 1:]))
    values = []
    for net, _ in nets:
        script = f"setoption name EvalFile value {net}\n" + "".join(
            f"position fen {rows} w - - 0 1\neval\n" for found in pairs.values() for pair in found for rows in pair)
        output = subprocess.run([ENGINE], input=script + "quit\n", capture_output=True, text=True, check=True).stdout
        # A position is refused if taking the piece away leaves an illegal check.
        scores, refused = [], False
        for line in output.splitlines():
            if "eval cp" in line:
                scores.append(np.nan if refused else int(line.split()[-1]))
                refused = False
            else:
                refused = True
        scores = np.array(scores, float).reshape(len(NAMES), -1, 2)
        values.append(np.nanmean(scores[:, :, 0] - scores[:, :, 1], axis=1) / 100)
    return values


def draw_values(nets):
    # The start, the first trained network, and the best so far.
    nets = [nets[0], nets[1], nets[-1]] if len(nets) > 2 else nets
    values = piece_values(nets)
    top = max(v.max() for v in values)
    panels = ""
    for (_, name), row in zip(nets, values):
        print(name, dict(zip(NAMES, row.round(2))))
        bars = "".join(
            f'<div class="row"><span class="g">{GLYPH[p.lower()]}</span><span class="m">{NAMES[p]}</span>'
            f'<span class="t"><i style="width:{max(2, 130 * max(v, 0) / top):.0f}px"></i>{abs(v) if abs(v) < .05 else v:.1f}</span></div>'
            for p, v in zip(NAMES, row))
        panels += f'<div><p><b>{name}</b></p><br>{bars}</div>'
    picture("values.png", "what is a piece worth?", f"""
<style>.panels {{ display: flex; justify-content: space-between }}
.row {{ display: flex; align-items: center; height: 38px }} .g {{ width: 32px; padding-top: 6px; font: 24px 'Noto Sans Symbols 2' }}
.row .m {{ width: 66px }} .t {{ display: flex; align-items: center; gap: 8px; border-left: 1px solid #55555f; width: 184px }}
.t i {{ height: 16px; background: #d97757; border-radius: 0 4px 4px 0 }}</style>
<div class="panels">{panels}</div>
<br><p class="m">Points the network's score drops when that piece is removed.</p>""", 1076, 454)


def draw_loop():
    """Half a minute of the real learning loop, on a copy of the data."""
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as folder:
        copy = Path(folder) / "data"
        shutil.copytree(DATA, copy)
        command = [sys.executable, "-u", ROOT / "trainer/learn.py", "--data", copy]
        # Ends with SIGINT, as Ctrl-C would; the engine stops with it.
        output = subprocess.run(["timeout", "--signal=INT", "35", *command],
                                stdout=subprocess.PIPE, text=True).stdout
    output = output.replace(str(copy), "data")
    lines = [line for line in output.splitlines() if line.strip()]
    print(*lines, sep="\n")
    text = ""
    for line in lines[-20:]:
        line = html.escape(line)
        line = re.sub(r"^(===.*)", r'<span class="o">\1</span>', line)
        line = re.sub(r"(PROMOTED)", r'<span class="l">\1</span>', line)
        line = re.sub(r"^(    .*)", r'<span class="m">\1</span>', line)
        text += line + "\n"
    picture("loop.png", "terminal", '<pre><span class="o">❯</span> .venv/bin/python trainer/learn.py\n'
            f"{text}</pre>", 1130, 55 * 2 + 38 + 48 + 20 * (min(len(lines), 20) + 1) + 2)


def main():
    log = [json.loads(line) for line in (DATA / "log.jsonl").read_text().splitlines()]
    promoted = [entry["round"] for entry in log if entry["promoted"]]
    nets = [(DATA / "round-000.net", "Random network")]
    nets += [(DATA / f"round-{n:03}.net", f"Generation {i}") for i, n in enumerate(promoted, 1)]
    draw_game(nets)
    draw_values(nets)
    draw_loop()


if __name__ == "__main__":
    main()
