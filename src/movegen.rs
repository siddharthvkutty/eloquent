//! Legal move generation.
//!
//! The simple method makes every plausible move and throws away those that leave
//! the king attacked. This one works out the constraints first, so nothing is
//! wasted:
//!
//! * In check, a move must capture the checker or block it (`target`).
//! * A pinned piece may only move along the line between its king and the pinner.
//! * In double check, only the king can move.

use std::ops::{Deref, DerefMut};

use crate::attacks;
use crate::board::{Board, BK, BQ, WK, WQ};
use crate::types::*;

/// No legal position has more than 218 moves.
const MAX_MOVES: usize = 256;

/// A fixed-size list on the stack, so generating moves never allocates memory.
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [Move(0); MAX_MOVES], len: 0 }
    }

    #[inline(always)]
    fn push(&mut self, from: Square, to: Square, flag: u16) {
        self.moves[self.len] = Move::new(from, to, flag);
        self.len += 1;
    }

    /// Adds a pawn move, expanded into four if it promotes.
    #[inline(always)]
    fn push_pawn(&mut self, from: Square, to: Square, flag: u16) {
        if to / 8 == 0 || to / 8 == 7 {
            for piece in (0..4).rev() {
                self.push(from, to, flag | Move::PROMOTION | piece);
            }
        } else {
            self.push(from, to, flag);
        }
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for MoveList {
    type Target = [Move];

    #[inline(always)]
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

/// Lets search reorder the moves in place.
impl DerefMut for MoveList {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }
}

impl Board {
    /// Appends every legal move to `list`.
    pub fn legal_moves(&self, list: &mut MoveList) {
        let us = self.side();
        let them = us.flip();
        let (ours, theirs, occ) = (self.color(us), self.color(them), self.occupied());
        let king = self.king(us);

        // Lift the king off the board first, or it would shield the squares
        // directly behind it from a sliding attacker.
        let mut to_bb = attacks::king(king) & !ours;
        while to_bb != 0 {
            let to = pop_lsb(&mut to_bb);
            if self.attackers(to, them, occ ^ 1 << king) == 0 {
                list.push(king, to, capture_flag(theirs, to));
            }
        }

        let checkers = self.attackers(king, them, occ);
        let target = match checkers.count_ones() {
            0 => {
                self.castling_moves(list, king, occ);
                !ours
            }
            1 => checkers | attacks::between(king, checkers.trailing_zeros() as Square),
            _ => return,
        };

        let pinned = self.pinned(us, king);
        // Where a piece may land, given checks and its own pin.
        let allowed = |from: Square| {
            if pinned & 1 << from != 0 {
                target & attacks::line(king, from)
            } else {
                target
            }
        };

        for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
            let mut from_bb = self.pieces(us, piece);
            while from_bb != 0 {
                let from = pop_lsb(&mut from_bb);
                let reach = match piece {
                    Piece::Knight => attacks::knight(from),
                    Piece::Bishop => attacks::bishop(from, occ),
                    Piece::Rook => attacks::rook(from, occ),
                    _ => attacks::bishop(from, occ) | attacks::rook(from, occ),
                };
                let mut to_bb = reach & allowed(from);
                while to_bb != 0 {
                    let to = pop_lsb(&mut to_bb);
                    list.push(from, to, capture_flag(theirs, to));
                }
            }
        }

        let (forward, start_rank) = match us {
            Color::White => (8i8, 1),
            Color::Black => (-8i8, 6),
        };
        let mut from_bb = self.pieces(us, Piece::Pawn);
        while from_bb != 0 {
            let from = pop_lsb(&mut from_bb);
            let allowed = allowed(from);

            let one = from.wrapping_add_signed(forward);
            if occ & 1 << one == 0 {
                if allowed & 1 << one != 0 {
                    list.push_pawn(from, one, Move::QUIET);
                }
                if from / 8 == start_rank {
                    let two = one.wrapping_add_signed(forward);
                    if occ & 1 << two == 0 && allowed & 1 << two != 0 {
                        list.push(from, two, Move::DOUBLE_PUSH);
                    }
                }
            }

            let mut to_bb = attacks::pawn(us, from) & theirs & allowed;
            while to_bb != 0 {
                list.push_pawn(from, pop_lsb(&mut to_bb), Move::CAPTURE);
            }
        }

        // En passant takes two pawns off one rank at once, which can expose the
        // king in a way the pin logic misses. It is rare, so test it directly.
        if let Some(ep) = self.ep() {
            let captured = 1u64 << (ep ^ 8);
            let mut from_bb = attacks::pawn(them, ep) & self.pieces(us, Piece::Pawn);
            while from_bb != 0 {
                let from = pop_lsb(&mut from_bb);
                let after = occ ^ 1 << from ^ captured ^ 1 << ep;
                if self.attackers(king, them, after) & !captured == 0 {
                    list.push(from, ep, Move::EN_PASSANT);
                }
            }
        }
    }

    /// Our pieces that shield our king from an enemy slider.
    fn pinned(&self, us: Color, king: Square) -> Bitboard {
        let them = us.flip();
        let queens = self.pieces(them, Piece::Queen);
        let mut snipers = attacks::bishop(king, 0) & (self.pieces(them, Piece::Bishop) | queens)
            | attacks::rook(king, 0) & (self.pieces(them, Piece::Rook) | queens);
        let mut pinned = 0;
        while snipers != 0 {
            let blockers = attacks::between(king, pop_lsb(&mut snipers)) & self.occupied();
            if blockers.count_ones() == 1 {
                pinned |= blockers & self.color(us);
            }
        }
        pinned
    }

    /// Castling. The caller has already ruled out being in check.
    fn castling_moves(&self, list: &mut MoveList, king: Square, occ: Bitboard) {
        let them = self.side().flip();
        let (king_side, queen_side) = match self.side() {
            Color::White => (WK, WQ),
            Color::Black => (BK, BQ),
        };
        let safe = |sq: Square| self.attackers(sq, them, occ) == 0;
        if self.castling() & king_side != 0
            && occ & 0b11 << (king + 1) == 0
            && safe(king + 1)
            && safe(king + 2)
        {
            list.push(king, king + 2, Move::CASTLE_KING);
        }
        // The b-file square must be empty but, unlike c and d, may be attacked.
        if self.castling() & queen_side != 0
            && occ & 0b111 << (king - 3) == 0
            && safe(king - 1)
            && safe(king - 2)
        {
            list.push(king, king - 2, Move::CASTLE_QUEEN);
        }
    }
}

#[inline(always)]
fn capture_flag(theirs: Bitboard, to: Square) -> u16 {
    if theirs & 1 << to != 0 {
        Move::CAPTURE
    } else {
        Move::QUIET
    }
}
