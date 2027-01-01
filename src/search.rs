//! Search: choosing a move by looking ahead.
//!
//! The core is *alpha-beta*. We try each move, let the opponent try each reply,
//! and so on. `alpha` is the score we can already force and `beta` the score the
//! opponent can already hold us to. Once a line reaches `beta` the opponent would
//! never allow it, so the rest of it is skipped without changing the answer.
//!
//! That only saves work if good moves are tried first, so much of this file is
//! about guessing which moves are good. The rest skips or shortens lines that
//! are very unlikely to matter; unlike alpha-beta, those are gambles.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::eval::{self, VALUE};
use crate::nnue::{Accumulator, Network};
use crate::types::*;
use crate::{Board, Game, MoveList};

/// Being mated now scores -MATE; being mated in n half-moves, -MATE + n.
pub const MATE: i32 = 32_000;
const MAX_PLY: usize = 128;
/// Scores beyond this are forced mates rather than evaluations.
pub const MATE_FOUND: i32 = MATE - MAX_PLY as i32;
const INFINITE: i32 = MATE + 1;

const NO_MOVE: Move = Move(0);
const HISTORY_MAX: i32 = 16_384;
/// Look at the clock once per this many nodes, since asking the time is slow.
const NODES_PER_CHECK: u64 = 2048;
/// How many captures in a row quiescence may follow freely. After that it only
/// recaptures on the same square. A good evaluation rarely gets this far, but one
/// that has not learned anything yet would otherwise follow millions of them.
const FREE_CAPTURES: usize = 4;
/// The shortcuts below give up on lines that are behind by some margin, in
/// centipawns set for the hand-written evaluation. The network spreads its scores
/// wider, so its margins are this many times larger.
// ponytail: found by matches with generation 11, where 3.2 (the size of its pawn)
// was too much; test again if a later network's scores grow much further.
const NETWORK_MARGIN: i32 = 2;
/// Kept back on every move for the delay between us and the clock.
const OVERHEAD: Duration = Duration::from_millis(50);

/// What a stored score says about the true one: alpha-beta often stops as soon
/// as it knows a move is "at least this good" or "at most this good".
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Bound {
    #[default]
    None,
    Upper,
    Lower,
    Exact,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    mv: Move,
    score: i16,
    depth: i8,
    bound: Bound,
}

/// The transposition table: positions already searched, found by hash. Different
/// move orders often reach the same position, and this avoids redoing the work.
struct Table(Vec<Entry>);

impl Table {
    fn new(megabytes: usize) -> Table {
        let len = (megabytes << 20) / std::mem::size_of::<Entry>();
        Table(vec![Entry::default(); len.max(1)])
    }

    /// Scales the hash down to the table size.
    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        (key as u128 * self.0.len() as u128 >> 64) as usize
    }

    #[inline(always)]
    fn get(&self, key: u64) -> Option<Entry> {
        let entry = self.0[self.index(key)];
        (entry.key == key && entry.bound != Bound::None).then_some(entry)
    }

    fn put(&mut self, key: u64, mut mv: Move, score: i32, depth: i32, bound: Bound) {
        let index = self.index(key);
        let old = &mut self.0[index];
        if old.key == key {
            if bound != Bound::Exact && depth < old.depth as i32 - 3 {
                return;
            }
            if mv == NO_MOVE {
                mv = old.mv;
            }
        }
        *old = Entry { key, mv, score: score as i16, depth: depth as i8, bound };
    }
}

/// When to stop. With nothing set, the search runs until told to stop.
#[derive(Clone, Copy, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// Do not start another iteration if it would probably run past this.
    pub soft: Option<Duration>,
    /// Stop at once, even in the middle of an iteration.
    pub hard: Option<Duration>,
}

impl Limits {
    pub fn move_time(time: Duration) -> Limits {
        Limits { hard: Some(time), ..Limits::default() }
    }

    /// Decides how much of the remaining clock this move deserves.
    pub fn clock(left: Duration, increment: Duration, moves_to_go: Option<u32>) -> Limits {
        let left = left.saturating_sub(OVERHEAD).max(Duration::from_millis(1));
        // Without a time control to reach, plan as if 25 more moves are coming.
        let share = left / moves_to_go.unwrap_or(25).clamp(1, 25);
        let hard_cap = left.mul_f64(0.6);
        let soft = (share + increment.mul_f64(0.75)).min(hard_cap);
        Limits { soft: Some(soft), hard: Some((soft * 3).min(hard_cap)), ..Limits::default() }
    }
}

pub struct Report {
    /// None only if the game is already over by mate or stalemate.
    pub best: Option<Move>,
    /// For the side to move, in centipawns or as a mate score.
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

/// Everything the search remembers. Reusing one between moves keeps what was
/// learned about the game so far.
pub struct Searcher {
    /// Set from another thread to end the search early.
    pub stop: Arc<AtomicBool>,
    /// Print a UCI `info` line after each iteration.
    pub verbose: bool,
    table: Table,
    /// Judges positions. Without one, the hand-written evaluation does.
    network: Option<Arc<Network>>,
    /// The network's working for each ply of the current line.
    accumulators: Vec<Accumulator>,
    /// Two quiet moves per ply that recently refuted a line.
    killers: [[Move; 2]; MAX_PLY],
    /// How often each quiet move has worked: [side][from][to].
    history: Box<[[[i32; 64]; 64]; 2]>,
    /// How many plies to shorten the search of a late move: [depth][move number].
    reductions: Box<[[i32; 64]; 64]>,
    /// Hashes of the game so far, then of the line being searched.
    path: Vec<u64>,
    /// Where in `path` the search began.
    root: usize,
    best: Move,
    nodes: u64,
    start: Instant,
    limits: Limits,
    /// False during the first iteration, so there is always a move to play.
    may_stop: bool,
    stopped: bool,
}

impl Searcher {
    pub fn new(megabytes: usize) -> Searcher {
        let mut reductions = Box::new([[0; 64]; 64]);
        for depth in 1..64 {
            for number in 1..64 {
                let r = 0.75 + (depth as f64).ln() * (number as f64).ln() / 2.25;
                reductions[depth][number] = r as i32;
            }
        }
        Searcher {
            stop: Arc::default(),
            verbose: false,
            table: Table::new(megabytes),
            network: None,
            accumulators: Vec::new(),
            killers: [[NO_MOVE; 2]; MAX_PLY],
            history: Box::new([[[0; 64]; 64]; 2]),
            reductions,
            path: Vec::new(),
            root: 0,
            best: NO_MOVE,
            nodes: 0,
            start: Instant::now(),
            limits: Limits::default(),
            may_stop: false,
            stopped: false,
        }
    }

    /// Resizes the table, which also empties it.
    pub fn set_hash(&mut self, megabytes: usize) {
        // Free the old table first so both are never held at once.
        self.table = Table(Vec::new());
        self.table = Table::new(megabytes);
    }

    /// Switches between the learned evaluation and the hand-written one (None).
    pub fn set_network(&mut self, network: Option<Arc<Network>>) {
        self.accumulators = network.iter().flat_map(|n| vec![n.empty(); MAX_PLY]).collect();
        self.network = network;
        // Scores from the old evaluation mean nothing to the new one.
        self.clear();
    }

    /// What to multiply every margin by.
    #[inline(always)]
    fn margin(&self) -> i32 {
        if self.network.is_some() { NETWORK_MARGIN } else { 1 }
    }

    /// Scores a position without looking ahead.
    pub fn static_score(&mut self, board: &Board) -> i32 {
        self.evaluate(board, 0)
    }

    /// The same, reusing the work done for the previous ply.
    fn evaluate(&mut self, board: &Board, ply: usize) -> i32 {
        let Some(network) = &self.network else {
            return eval::evaluate(board);
        };
        // Start from the position one move earlier, which differs least. If that
        // one was skipped it holds an older position, which works just as well.
        if ply > 0 {
            let (earlier, rest) = self.accumulators.split_at_mut(ply);
            rest[0].clone_from(&earlier[ply - 1]);
        }
        let acc = &mut self.accumulators[ply];
        network.update(acc, board);
        let score = network.evaluate(acc, board.side());
        // In test builds, check the shortcut against the long way round.
        if cfg!(debug_assertions) && self.nodes % 16 == 0 {
            let mut fresh = network.empty();
            network.update(&mut fresh, board);
            assert_eq!(score, network.evaluate(&fresh, board.side()));
        }
        score
    }

    /// Forgets everything, for the start of a new game.
    pub fn clear(&mut self) {
        self.table.0.fill(Entry::default());
        self.killers = [[NO_MOVE; 2]; MAX_PLY];
        *self.history = [[[0; 64]; 64]; 2];
    }

    /// *Iterative deepening*: search 1 ply deep, then 2, then 3... It sounds
    /// wasteful, but each pass is much bigger than the last, and the shallow ones
    /// tell the deep ones which moves to try first. It also means there is a
    /// sensible move ready whenever time runs out.
    pub fn search(&mut self, game: &Game, limits: Limits) -> Report {
        self.start = Instant::now();
        self.limits = limits;
        self.nodes = 0;
        self.stopped = false;
        self.may_stop = false;
        self.best = NO_MOVE;
        self.path.clone_from(&game.history);
        self.root = self.path.len();
        self.killers = [[NO_MOVE; 2]; MAX_PLY];

        let mut report = Report { best: None, score: 0, depth: 0, nodes: 0 };
        let mut moves = MoveList::new();
        game.board.legal_moves(&mut moves);
        if moves.is_empty() {
            report.score = if game.board.in_check() { -MATE } else { 0 };
            return report;
        }

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32).clamp(1, MAX_PLY as i32 - 2);
        for depth in 1..=max_depth {
            let score = self.aspirate(&game.board, depth, report.score);
            if self.stopped {
                break;
            }
            report.score = score;
            report.depth = depth;
            if self.verbose {
                self.print_info(&game.board, depth, score);
            }
            self.may_stop = true;
            // The next iteration usually costs more than all the earlier ones.
            if limits.soft.is_some_and(|soft| self.start.elapsed() > soft / 2) {
                break;
            }
        }
        report.best = Some(self.best);
        report.nodes = self.nodes;
        report
    }

    /// *Aspiration window*: assume the score will be close to last time's. Asking
    /// "is it between 20 and 70?" is cheaper than "what is it?". If the guess is
    /// wrong, widen the window and ask again.
    fn aspirate(&mut self, board: &Board, depth: i32, guess: i32) -> i32 {
        let mut width = 25 * self.margin();
        let (mut alpha, mut beta) = (-INFINITE, INFINITE);
        if depth >= 5 {
            (alpha, beta) = ((guess - width).max(-INFINITE), (guess + width).min(INFINITE));
        }
        loop {
            let score = self.negamax(board, depth, 0, alpha, beta, board.in_check(), false);
            width *= 3;
            if self.stopped || (score > alpha && score < beta) {
                return score;
            } else if score <= alpha {
                alpha = (score - width).max(-INFINITE);
            } else {
                beta = (score + width).min(INFINITE);
            }
        }
    }

    /// Returns the score of `board` for the side to move. One player's gain is
    /// the other's loss, so a move's score is minus the score of what follows.
    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        board: &Board,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        in_check: bool,
        may_pass: bool,
    ) -> i32 {
        if ply > 0 {
            if self.is_draw(board, ply, in_check) {
                return 0;
            }
            // If a shorter mate is already known, nothing here can matter.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        // Checks are forcing, so follow them one ply further.
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.quiesce(board, ply, alpha, beta, in_check, 0, 0);
        }
        if self.should_stop() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply);
        }
        self.nodes += 1;

        // A wide window means this may be on the best line, where the exact
        // score matters. Everywhere else we only ask "is it better than alpha?".
        let on_best_line = beta - alpha > 1;
        let entry = self.table.get(board.hash());
        if let Some(e) = entry {
            let score = from_table(e.score as i32, ply);
            let settled = match e.bound {
                Bound::Exact => true,
                Bound::Lower => score >= beta,
                Bound::Upper => score <= alpha,
                Bound::None => false,
            };
            if !on_best_line && e.depth as i32 >= depth && settled {
                return score;
            }
        }
        let table_move = if ply == 0 { self.best } else { entry.map_or(NO_MOVE, |e| e.mv) };

        let static_score = if in_check { -INFINITE } else { self.evaluate(board, ply) };
        let quiet_node = !on_best_line && !in_check && beta.abs() < MATE_FOUND;
        if quiet_node {
            // *Reverse futility*: so far ahead that the few plies left are
            // unlikely to lose it all.
            if depth <= 6 && static_score - 80 * depth * self.margin() >= beta {
                return static_score;
            }
            // *Null move*: pass, and if the opponent still cannot get below beta
            // even with two moves in a row, a real move would do at least as
            // well. Wrong when every move makes things worse (zugzwang), which
            // is common in pawn endings, so pieces are required.
            if may_pass && depth >= 3 && static_score >= beta && board.has_pieces(board.side()) {
                let after = board.make_null();
                self.path.push(board.hash());
                let score =
                    -self.negamax(&after, depth - 4 - depth / 4, ply + 1, -beta, 1 - beta, false, false);
                self.path.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    // A mate found after passing is not a proven mate.
                    return if score >= MATE_FOUND { beta } else { score };
                }
            }
        }
        // With no remembered move the ordering is poor, so look less deep now;
        // the next iteration will have a move from this one.
        if depth >= 4 && table_move == NO_MOVE {
            depth -= 1;
        }

        let mut moves = MoveList::new();
        board.legal_moves(&mut moves);
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let mut scores = self.score_moves(board, &moves, table_move, self.killers[ply]);
        let side = board.side() as usize;
        let old_alpha = alpha;
        let (mut best_score, mut best_move) = (-INFINITE, NO_MOVE);

        for i in 0..moves.len() {
            let m = pick_next(&mut moves, &mut scores, i);
            let quiet = is_quiet(m);
            let can_skip = quiet_node && quiet && best_score > -MATE_FOUND;

            // *Late move pruning*: near the end of a line, moves this far down
            // the ordering almost never turn out to be best.
            if can_skip && depth <= 4 && i as i32 > 4 + depth * depth {
                continue;
            }
            let after = board.make_move(m);
            let gives_check = after.in_check();
            // *Futility*: too far behind for a quiet move to catch up.
            let margin = (100 + 100 * depth) * self.margin();
            if can_skip && !gives_check && depth <= 4 && static_score + margin <= alpha {
                continue;
            }

            self.path.push(board.hash());
            let mut score;
            if i == 0 {
                score = -self.negamax(&after, depth - 1, ply + 1, -beta, -alpha, gives_check, true);
            } else {
                // *Late move reductions*: trust the ordering and look at later
                // quiet moves less deeply, unless one surprises us.
                let mut reduction = 0;
                if quiet && depth >= 3 && i >= 3 && !in_check && !gives_check {
                    reduction = self.reductions[depth.min(63) as usize][i.min(63)];
                    if on_best_line || self.killers[ply].contains(&m) {
                        reduction -= 1;
                    }
                    reduction = reduction.clamp(0, depth - 2);
                }
                // *Principal variation search*: having found a good move, only
                // ask of the others "are you better?", which is a cheap question.
                score = -self.negamax(
                    &after, depth - 1 - reduction, ply + 1, -alpha - 1, -alpha, gives_check, true,
                );
                if score > alpha && reduction > 0 {
                    score =
                        -self.negamax(&after, depth - 1, ply + 1, -alpha - 1, -alpha, gives_check, true);
                }
                // It is better, so now find out by how much.
                if score > alpha && score < beta {
                    score = -self.negamax(&after, depth - 1, ply + 1, -beta, -alpha, gives_check, true);
                }
            }
            self.path.pop();
            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
            }
            if score > alpha {
                alpha = score;
                best_move = m;
                if ply == 0 {
                    self.best = m;
                }
            }
            if alpha >= beta {
                if quiet {
                    self.reward(&moves[..=i], side, ply, depth);
                }
                break;
            }
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if alpha > old_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.table.put(board.hash(), best_move, to_table(best_score, ply), depth, bound);
        best_score
    }

    /// *Quiescence*: stopping in the middle of an exchange would count a queen as
    /// won just before it is recaptured, so keep going through captures until the
    /// position is calm enough for the evaluation to be trusted.
    ///
    /// `followed` counts the moves since quiescence began, and `last` is the square
    /// the latest of them went to.
    #[allow(clippy::too_many_arguments)]
    fn quiesce(
        &mut self,
        board: &Board,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        in_check: bool,
        followed: usize,
        last: Square,
    ) -> i32 {
        if self.should_stop() {
            return 0;
        }
        self.nodes += 1;
        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply);
        }

        // Captures are optional, so the score is at least that of standing still.
        // In check there is no such option, and every escape must be tried.
        let mut best_score = -MATE + ply as i32;
        let standing = if in_check { -INFINITE } else { self.evaluate(board, ply) };
        if !in_check {
            best_score = standing;
            if best_score >= beta {
                return best_score;
            }
            alpha = alpha.max(best_score);
        }

        // ponytail: generates every move and skips the quiet ones; a captures-only
        // generator would be faster if profiling says this matters.
        let mut moves = MoveList::new();
        board.legal_moves(&mut moves);
        let mut scores = self.score_moves(board, &moves, NO_MOVE, [NO_MOVE; 2]);
        for i in 0..moves.len() {
            let m = pick_next(&mut moves, &mut scores, i);
            if !in_check {
                if is_quiet(m) || followed >= FREE_CAPTURES && m.to() != last {
                    continue;
                }
                // Skip captures that leave us behind even if the piece is free.
                let margin = (VALUE[victim(board, m)] + 200) * self.margin();
                if m.promotion().is_none() && standing + margin <= alpha {
                    continue;
                }
            }
            let after = board.make_move(m);
            let score = -self.quiesce(
                &after, ply + 1, -beta, -alpha, after.in_check(), followed + 1, m.to(),
            );
            if self.stopped {
                return 0;
            }
            best_score = best_score.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        best_score
    }

    fn is_draw(&self, board: &Board, ply: usize, in_check: bool) -> bool {
        if board.insufficient_material() {
            return true;
        }
        if board.halfmove() >= 100 {
            // Checkmate on the hundredth half-move still wins.
            let mut moves = MoveList::new();
            board.legal_moves(&mut moves);
            return !in_check || !moves.is_empty();
        }
        // Only positions since the last capture or pawn move can come back, and
        // only those with the same side to move. A repeat inside the search is
        // scored as a draw at once: whoever wants it can simply do it again. A
        // repeat of a position from the real game has to be the third.
        let mut seen = 0;
        for back in (4..=(board.halfmove() as usize).min(self.path.len())).step_by(2) {
            if self.path[self.path.len() - back] == board.hash() {
                seen += 1;
                if back < ply || seen == 2 {
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    fn should_stop(&mut self) -> bool {
        if self.may_stop && !self.stopped {
            self.stopped = self.limits.nodes.is_some_and(|n| self.nodes >= n)
                || self.nodes % NODES_PER_CHECK == 0
                    && (self.stop.load(Ordering::Relaxed)
                        || self.limits.hard.is_some_and(|t| self.start.elapsed() >= t));
        }
        self.stopped
    }

    /// Guesses how good each move is, so that the best are tried first: the move
    /// remembered from last time, then captures (biggest victim, cheapest
    /// attacker), then quiet moves that worked in similar positions.
    // ponytail: a queen taking a guarded pawn still ranks as a good capture;
    // static exchange evaluation would sort and prune those properly.
    fn score_moves(
        &self,
        board: &Board,
        moves: &[Move],
        table_move: Move,
        killers: [Move; 2],
    ) -> [i32; 256] {
        let mut scores = [0; 256];
        for (score, &m) in scores.iter_mut().zip(moves) {
            *score = if m == table_move {
                4 << 20
            } else if is_quiet(m) {
                // Promotions to a rook, bishop or knight land here; try them last.
                if m.promotion().is_some() {
                    -(1 << 20)
                } else if killers.contains(&m) {
                    1 << 20
                } else {
                    self.history[board.side() as usize][m.from() as usize][m.to() as usize]
                }
            } else {
                let promotion = m.promotion().map_or(0, |p| VALUE[p as usize]);
                let captured = if m.is_capture() { VALUE[victim(board, m)] } else { 0 };
                let attacker = board.piece_at(m.from()).unwrap() as i32;
                (2 << 20) + 16 * (captured + promotion) - attacker
            };
        }
        scores
    }

    /// The last of `tried` was a quiet move that refuted the line. Remember it,
    /// and hold it against the quiet moves that were tried before it.
    fn reward(&mut self, tried: &[Move], side: usize, ply: usize, depth: i32) {
        let (&winner, losers) = tried.split_last().unwrap();
        if self.killers[ply][0] != winner {
            self.killers[ply] = [winner, self.killers[ply][0]];
        }
        let bonus = (16 * depth * depth).min(1200);
        let mut adjust = |m: Move, by: i32| {
            // Moves less the closer it gets to the limit, so it never overflows
            // and old news fades.
            let h = &mut self.history[side][m.from() as usize][m.to() as usize];
            *h += by - *h * by.abs() / HISTORY_MAX;
        };
        adjust(winner, bonus);
        for &m in losers.iter().filter(|&&m| is_quiet(m)) {
            adjust(m, -bonus);
        }
    }

    fn print_info(&self, board: &Board, depth: i32, score: i32) {
        let seconds = self.start.elapsed().as_secs_f64();
        let mut line = format!(
            "info depth {depth} score {} nodes {} nps {} time {} pv",
            uci_score(score),
            self.nodes,
            (self.nodes as f64 / seconds.max(1e-6)) as u64,
            (seconds * 1000.0) as u64,
        );
        // Read the expected line back out of the table, one best move at a time.
        let mut b = *board;
        let mut next = self.best;
        for _ in 0..depth {
            let mut moves = MoveList::new();
            b.legal_moves(&mut moves);
            if !moves.contains(&next) {
                break;
            }
            line += &format!(" {next}");
            b = b.make_move(next);
            next = self.table.get(b.hash()).map_or(NO_MOVE, |e| e.mv);
        }
        println!("{line}");
    }
}

/// `cp 35`, or `mate 3` / `mate -3` counted in full moves.
pub fn uci_score(score: i32) -> String {
    if score.abs() < MATE_FOUND {
        format!("cp {score}")
    } else {
        format!("mate {}", (MATE - score.abs() + 1) / 2 * score.signum())
    }
}

/// Mate scores count plies from the root, but a table entry can be reached at any
/// ply, so entries count from their own position instead.
fn to_table(score: i32, ply: usize) -> i32 {
    if score.abs() < MATE_FOUND { score } else { score + ply as i32 * score.signum() }
}

fn from_table(score: i32, ply: usize) -> i32 {
    if score.abs() < MATE_FOUND { score } else { score - ply as i32 * score.signum() }
}

/// Neither a capture nor a new queen.
#[inline(always)]
fn is_quiet(m: Move) -> bool {
    match m.promotion() {
        Some(p) => p != Piece::Queen,
        None => !m.is_capture(),
    }
}

/// The kind of piece a capture takes. En passant is the one case where the
/// target square is empty.
#[inline(always)]
fn victim(board: &Board, m: Move) -> usize {
    board.piece_at(m.to()).unwrap_or(Piece::Pawn) as usize
}

/// Brings the best remaining move to position `i`. Cheaper than sorting, because
/// a cutoff usually comes within the first few moves.
#[inline(always)]
fn pick_next(moves: &mut MoveList, scores: &mut [i32; 256], i: usize) -> Move {
    let mut best = i;
    for j in i + 1..moves.len() {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    moves.swap(i, best);
    scores.swap(i, best);
    moves[i]
}
