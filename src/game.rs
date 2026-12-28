//! A game in progress: the current position plus the ones before it.
//!
//! A `Board` alone cannot tell that a position has occurred before, so the
//! threefold repetition rule needs this history.

use crate::{Board, Move, MoveList};

#[derive(Clone)]
pub struct Game {
    pub board: Board,
    /// Hashes of every earlier position, oldest first.
    pub history: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// The side to move has been mated.
    Checkmate,
    Stalemate,
    Repetition,
    FiftyMoves,
    InsufficientMaterial,
}

impl Game {
    pub fn new(board: Board) -> Game {
        Game { board, history: Vec::new() }
    }

    /// Plays a legal move.
    pub fn play(&mut self, m: Move) {
        self.history.push(self.board.hash());
        self.board = self.board.make_move(m);
    }

    pub fn outcome(&self) -> Option<Outcome> {
        let mut moves = MoveList::new();
        self.board.legal_moves(&mut moves);
        if moves.is_empty() {
            // Mate comes first: it wins even on the hundredth half-move.
            Some(if self.board.in_check() { Outcome::Checkmate } else { Outcome::Stalemate })
        } else if self.board.halfmove() >= 100 {
            Some(Outcome::FiftyMoves)
        } else if self.board.insufficient_material() {
            Some(Outcome::InsufficientMaterial)
        } else if self.history.iter().filter(|&&h| h == self.board.hash()).count() >= 2 {
            Some(Outcome::Repetition)
        } else {
            None
        }
    }
}
