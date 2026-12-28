//! Self-play: the engine plays itself and saves what happened, as training data.
//!
//! Each saved position carries the score its search gave and the result of the
//! game. Games are always played to the end, so the result comes from the rules
//! of chess and not from anybody's opinion of the position.
//!
//! The games are always played by a network, never by the hand-written evaluation:
//! a network trained on that one's games would be copying it, not teaching itself.
//!
//! The file is a plain list of 32-byte records, little-endian, seen from the side
//! to move: "us" is whoever moves next, and Black's positions are turned upside
//! down so that our pawns always move up the board.
//!
//! | bytes | content                                                          |
//! |-------|------------------------------------------------------------------|
//! | 0-7   | occupied squares, bit 0 = a1                                     |
//! | 8-23  | 4 bits per occupied square in order, low half first: piece type, |
//! |       | plus 8 if it is theirs                                           |
//! | 24-25 | search score in centipawns (signed)                              |
//! | 26    | result: 0 loss, 1 draw, 2 win                                    |
//! | 27    | unused                                                           |
//! | 28-29 | half-moves played before this position                           |
//! | 30-31 | unused                                                           |

use std::fs::OpenOptions;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::Write;
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use crate::game::Outcome;
use crate::nnue::Network;
use crate::search::{Limits, Searcher, MATE_FOUND};
use crate::types::pop_lsb;
use crate::zobrist::splitmix;
use crate::{Board, Color, Game, MoveList};

pub const RECORD: usize = 32;

/// Thinking per move. Small, because many quick games teach more than a few
/// careful ones.
pub(crate) const LIMITS: Limits =
    Limits { depth: None, nodes: Some(5_000), soft: None, hard: None };
pub(crate) const HASH_MB: usize = 8;
/// Random moves at the start. The engine always plays the same way, so without
/// them every game would be identical.
const RANDOM_PLIES: u64 = 8;

/// Plays one game. The same seed always gives the same game.
/// Returns its records and White's result (0 loss, 1 draw, 2 win).
pub fn play_game(searcher: &mut Searcher, seed: u64) -> (Vec<[u8; RECORD]>, u8) {
    searcher.clear();
    let mut game = random_opening(seed);
    let mut records = Vec::new();
    let outcome = loop {
        if let Some(outcome) = game.outcome() {
            break outcome;
        }
        let report = searcher.search(&game, LIMITS);
        let best = report.best.expect("the game is not over");
        // Only keep calm positions. In check or in the middle of a trade, the
        // score hangs on the next move, which is the search's job to work out.
        let calm = !game.board.in_check() && !best.is_capture() && best.promotion().is_none();
        if calm && report.score.abs() < MATE_FOUND {
            records.push((game.board.side(), encode(&game, report.score as i16)));
        }
        game.play(best);
    };

    let white = white_result(outcome, game.board.side());
    let finished = records.into_iter().map(|(side, mut record)| {
        record[26] = if side == Color::White { white } else { 2 - white };
        record
    });
    (finished.collect(), white)
}

/// White's result: 0 loss, 1 draw, 2 win. In a checkmate, the side to move at the
/// end is the one that was mated.
pub(crate) fn white_result(outcome: Outcome, side: Color) -> u8 {
    match (outcome, side) {
        (Outcome::Checkmate, Color::White) => 0,
        (Outcome::Checkmate, Color::Black) => 2,
        _ => 1,
    }
}

/// The standard library's randomly seeded hasher is a source of random numbers
/// that needs no extra crate.
pub(crate) fn random_seed() -> u64 {
    RandomState::new().build_hasher().finish()
}

pub(crate) fn random_opening(mut seed: u64) -> Game {
    let mut random = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix(seed)
    };
    // The odd or even count decides who gets to make the first real move.
    let plies = RANDOM_PLIES + random() % 2;
    'retry: loop {
        let mut game = Game::new(Board::start());
        for _ in 0..plies {
            let mut moves = MoveList::new();
            game.board.legal_moves(&mut moves);
            if moves.is_empty() {
                continue 'retry;
            }
            game.play(moves[(random() % moves.len() as u64) as usize]);
        }
        if game.outcome().is_none() {
            return game;
        }
    }
}

/// Everything but the result, which is not known yet.
fn encode(game: &Game, score: i16) -> [u8; RECORD] {
    let board = &game.board;
    let us = board.side();
    // Reversing the bytes of a bitboard swaps rank 1 with rank 8, and so on.
    let (flip, mut occupied) = match us {
        Color::White => (0, board.occupied()),
        Color::Black => (56, board.occupied().swap_bytes()),
    };
    let mut record = [0; RECORD];
    record[..8].copy_from_slice(&occupied.to_le_bytes());
    let mut i = 0;
    while occupied != 0 {
        let sq = pop_lsb(&mut occupied) ^ flip;
        let theirs = board.color(us) & 1 << sq == 0;
        let code = board.piece_at(sq).unwrap() as u8 | (theirs as u8) << 3;
        record[8 + i / 2] |= code << (i % 2 * 4);
        i += 1;
    }
    record[24..26].copy_from_slice(&score.to_le_bytes());
    record[28..30].copy_from_slice(&(game.history.len() as u16).to_le_bytes());
    record
}

/// Plays games with `network` on `threads` threads until the file holds `target` positions.
///
/// Safe to stop at any time: whole games are added as they finish, and running
/// the same command again carries on from what is already there.
pub fn run(network: Network, path: &str, target: u64, threads: usize) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("{path}: {e}");
    let mut file = OpenOptions::new().create(true).append(true).open(path).map_err(fail)?;
    file.try_lock().map_err(|_| format!("{path} is in use by another self-play run"))?;
    let bytes = file.metadata().map_err(fail)?.len();
    let mut positions = bytes / RECORD as u64;
    if bytes % RECORD as u64 != 0 {
        // Only a crash or power cut in the middle of a write leaves this.
        println!("dropping an incomplete record at the end of {path}");
        file.set_len(positions * RECORD as u64).map_err(fail)?;
    }
    println!("{positions} of {target} positions in {path}, using {threads} threads");
    if positions >= target {
        return Ok(());
    }

    let network = Arc::new(network);
    let (sender, receiver) = mpsc::channel();
    for _ in 0..threads {
        let (sender, network) = (sender.clone(), network.clone());
        thread::spawn(move || {
            let mut searcher = Searcher::new(HASH_MB);
            searcher.set_network(Some(network));
            // Sending fails once the main thread has enough and stops listening.
            while sender.send(play_game(&mut searcher, random_seed())).is_ok() {}
        });
    }
    drop(sender);

    let (start, first) = (Instant::now(), positions);
    let mut last_print = start;
    let mut results = [0u64; 3];
    for (records, white) in receiver {
        file.write_all(records.as_flattened()).map_err(fail)?;
        positions += records.len() as u64;
        results[white as usize] += 1;
        let done = positions >= target;
        if done || last_print.elapsed() > Duration::from_secs(10) {
            last_print = Instant::now();
            let rate = (positions - first) as f64 / start.elapsed().as_secs_f64();
            let left = target.saturating_sub(positions) as f64 / rate / 60.0;
            println!(
                "{positions} positions, {} games (white won {}, drew {}, lost {}), {rate:.0}/s, {left:.0} min left",
                results.iter().sum::<u64>(),
                results[2],
                results[1],
                results[0],
            );
        }
        if done {
            break;
        }
    }
    Ok(())
}
