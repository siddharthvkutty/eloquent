//! Gen 0's chess judgment, written by hand: count material, then add a bonus or
//! penalty for where each piece stands. The learned network will replace this
//! file; it is the baseline the network has to beat.
//!
//! Values are in centipawns (100 = one pawn). Apart from the endgame pawn table,
//! they are Tomasz Michniewski's "simplified evaluation function":
//! https://www.chessprogramming.org/Simplified_Evaluation_Function

use crate::types::*;
use crate::Board;

/// Pawn, knight, bishop, rook, queen, king. A king is never traded.
pub const VALUE: [i32; 6] = [100, 320, 330, 500, 900, 0];

/// How much each piece counts towards "this is still a middlegame".
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const FULL_PHASE: i32 = 24;

type Table = [i32; 64];

// Drawn as White sees the board: the first row is rank 8.
#[rustfmt::skip]
const PAWN: Table = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];
/// With few pieces left, what matters is how close a pawn is to promoting.
#[rustfmt::skip]
const PAWN_END: Table = [
     0,  0,  0,  0,  0,  0,  0,  0,
    90, 90, 90, 90, 90, 90, 90, 90,
    55, 55, 55, 55, 55, 55, 55, 55,
    30, 30, 30, 30, 30, 30, 30, 30,
    15, 15, 15, 15, 15, 15, 15, 15,
     5,  5,  5,  5,  5,  5,  5,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
];
#[rustfmt::skip]
const KNIGHT: Table = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
];
#[rustfmt::skip]
const BISHOP: Table = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
];
#[rustfmt::skip]
const ROOK: Table = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
];
#[rustfmt::skip]
const QUEEN: Table = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
];
/// In the middlegame a king hides behind its pawns...
#[rustfmt::skip]
const KING: Table = [
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20,
];
/// ...and in the endgame it should fight for the centre.
#[rustfmt::skip]
const KING_END: Table = [
   -50,-40,-30,-20,-20,-30,-40,-50,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -50,-30,-30,-30,-30,-30,-30,-50,
];

static MIDDLE: [Table; 6] = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING];
static END: [Table; 6] = [PAWN_END, KNIGHT, BISHOP, ROOK, QUEEN, KING_END];

/// Scores the position for the side to move: positive means it stands better.
pub fn evaluate(board: &Board) -> i32 {
    let (mut middle, mut end, mut phase) = (0, 0, 0);
    for color in [Color::White, Color::Black] {
        let sign = if color == board.side() { 1 } else { -1 };
        // The tables start at a8, so White's squares are flipped top to bottom.
        let flip = if color == Color::White { 56 } else { 0 };
        for piece in Piece::ALL {
            let p = piece as usize;
            let mut squares = board.pieces(color, piece);
            while squares != 0 {
                let sq = (pop_lsb(&mut squares) ^ flip) as usize;
                middle += sign * (VALUE[p] + MIDDLE[p][sq]);
                end += sign * (VALUE[p] + END[p][sq]);
                phase += PHASE[p];
            }
        }
    }
    // Slide smoothly from one set of tables to the other as pieces come off.
    let phase = phase.min(FULL_PHASE);
    (middle * phase + end * (FULL_PHASE - phase)) / FULL_PHASE
}
