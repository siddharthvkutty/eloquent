//! Perft counts every sequence of legal moves to a fixed depth. The right totals
//! are well known, so a single rule bug anywhere shows up as a wrong number.

use crate::{Board, Move, MoveList};

pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = MoveList::new();
    board.legal_moves(&mut moves);
    if depth == 1 {
        // The moves are already legal, so there is no need to play them.
        return moves.len() as u64;
    }
    moves.iter().map(|&m| perft(&board.make_move(m), depth - 1)).sum()
}

/// Perft split by first move, for tracking down which move has the bug.
pub fn divide(board: &Board, depth: u32) -> Vec<(Move, u64)> {
    let mut moves = MoveList::new();
    board.legal_moves(&mut moves);
    moves.iter().map(|&m| (m, perft(&board.make_move(m), depth.saturating_sub(1)))).collect()
}
