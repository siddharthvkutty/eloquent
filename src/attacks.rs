//! Attack tables: "a piece on this square attacks which squares?"
//!
//! Knights, kings and pawns depend only on their square. Bishops and rooks also
//! depend on blockers, so they use *magic bitboards*: the relevant blockers are
//! multiplied by a constant that squeezes them into a small table index, turning
//! a loop along the board into one lookup. All tables are built at compile time.

use crate::magics::{BISHOP_MAGICS, ROOK_MAGICS};
use crate::types::{Bitboard, Color, Square};

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const KNIGHT_STEPS: [(i32, i32); 8] =
    [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING_STEPS: [(i32, i32); 8] =
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

const fn on_board(file: i32, rank: i32) -> bool {
    file >= 0 && file < 8 && rank >= 0 && rank < 8
}

/// Walks each ray until it leaves the board or hits a blocker. Slow, but
/// obviously right, so it is what the fast tables are built from and tested by.
pub const fn slow_slider(sq: usize, occ: Bitboard, rook: bool) -> Bitboard {
    let dirs = if rook { ROOK_DIRS } else { BISHOP_DIRS };
    let mut out = 0;
    let mut d = 0;
    while d < 4 {
        let (df, dr) = dirs[d];
        let mut f = sq as i32 % 8 + df;
        let mut r = sq as i32 / 8 + dr;
        while on_board(f, r) {
            let bit = 1u64 << (r * 8 + f);
            out |= bit;
            if occ & bit != 0 {
                break;
            }
            f += df;
            r += dr;
        }
        d += 1;
    }
    out
}

/// Squares where a blocker can change the attack set. The last square of a ray
/// never can, because the ray ends there anyway.
pub const fn relevant_blockers(sq: usize, rook: bool) -> Bitboard {
    let dirs = if rook { ROOK_DIRS } else { BISHOP_DIRS };
    let mut out = 0;
    let mut d = 0;
    while d < 4 {
        let (df, dr) = dirs[d];
        let mut f = sq as i32 % 8 + df;
        let mut r = sq as i32 / 8 + dr;
        while on_board(f + df, r + dr) {
            out |= 1u64 << (r * 8 + f);
            f += df;
            r += dr;
        }
        d += 1;
    }
    out
}

const fn step_table(steps: &[(i32, i32)]) -> [Bitboard; 64] {
    let mut table = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        let mut i = 0;
        while i < steps.len() {
            let f = sq as i32 % 8 + steps[i].0;
            let r = sq as i32 / 8 + steps[i].1;
            if on_board(f, r) {
                table[sq] |= 1u64 << (r * 8 + f);
            }
            i += 1;
        }
        sq += 1;
    }
    table
}

static KNIGHT: [Bitboard; 64] = step_table(&KNIGHT_STEPS);
static KING: [Bitboard; 64] = step_table(&KING_STEPS);
static PAWN: [[Bitboard; 64]; 2] =
    [step_table(&[(-1, 1), (1, 1)]), step_table(&[(-1, -1), (1, -1)])];

#[derive(Clone, Copy)]
struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: usize,
}

impl Magic {
    #[inline(always)]
    const fn index(&self, occ: Bitboard) -> usize {
        self.offset + ((occ & self.mask).wrapping_mul(self.magic) >> self.shift) as usize
    }
}

const fn build_magics(magics: &[u64; 64], rook: bool) -> [Magic; 64] {
    let mut out = [Magic { mask: 0, magic: 0, shift: 0, offset: 0 }; 64];
    let mut offset = 0;
    let mut sq = 0;
    while sq < 64 {
        let mask = relevant_blockers(sq, rook);
        out[sq] = Magic { mask, magic: magics[sq], shift: 64 - mask.count_ones(), offset };
        offset += 1 << mask.count_ones();
        sq += 1;
    }
    out
}

const fn build_table<const N: usize>(magics: &[Magic; 64], rook: bool) -> [Bitboard; N] {
    let mut table = [0; N];
    let mut sq = 0;
    while sq < 64 {
        let m = magics[sq];
        // Steps through every subset of the mask.
        let mut occ = 0u64;
        loop {
            table[m.index(occ)] = slow_slider(sq, occ, rook);
            occ = occ.wrapping_sub(m.mask) & m.mask;
            if occ == 0 {
                break;
            }
        }
        sq += 1;
    }
    table
}

const ROOK_INFO: [Magic; 64] = build_magics(&ROOK_MAGICS, true);
const BISHOP_INFO: [Magic; 64] = build_magics(&BISHOP_MAGICS, false);
static ROOK: [Magic; 64] = ROOK_INFO;
static BISHOP: [Magic; 64] = BISHOP_INFO;
#[allow(long_running_const_eval)]
static ROOK_TABLE: [Bitboard; 102_400] = build_table(&ROOK_INFO, true);
#[allow(long_running_const_eval)]
static BISHOP_TABLE: [Bitboard; 5_248] = build_table(&BISHOP_INFO, false);

/// `BETWEEN[a][b]`: squares strictly between two aligned squares.
/// `LINE[a][b]`: the whole line through both. Both are empty if not aligned.
const fn build_lines(whole_line: bool) -> [[Bitboard; 64]; 64] {
    let mut out = [[0; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let mut b = 0;
        while b < 64 {
            let (abit, bbit) = (1u64 << a, 1u64 << b);
            let mut kind = 0;
            while kind < 2 {
                let rook = kind == 1;
                if a != b && slow_slider(a, 0, rook) & bbit != 0 {
                    out[a][b] = if whole_line {
                        slow_slider(a, 0, rook) & slow_slider(b, 0, rook) | abit | bbit
                    } else {
                        slow_slider(a, bbit, rook) & slow_slider(b, abit, rook)
                    };
                }
                kind += 1;
            }
            b += 1;
        }
        a += 1;
    }
    out
}

#[allow(long_running_const_eval)]
static BETWEEN: [[Bitboard; 64]; 64] = build_lines(false);
#[allow(long_running_const_eval)]
static LINE: [[Bitboard; 64]; 64] = build_lines(true);

#[inline(always)]
pub fn knight(sq: Square) -> Bitboard {
    KNIGHT[sq as usize]
}

#[inline(always)]
pub fn king(sq: Square) -> Bitboard {
    KING[sq as usize]
}

#[inline(always)]
pub fn pawn(color: Color, sq: Square) -> Bitboard {
    PAWN[color as usize][sq as usize]
}

#[inline(always)]
pub fn rook(sq: Square, occ: Bitboard) -> Bitboard {
    ROOK_TABLE[ROOK[sq as usize].index(occ)]
}

#[inline(always)]
pub fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
    BISHOP_TABLE[BISHOP[sq as usize].index(occ)]
}

#[inline(always)]
pub fn between(a: Square, b: Square) -> Bitboard {
    BETWEEN[a as usize][b as usize]
}

#[inline(always)]
pub fn line(a: Square, b: Square) -> Bitboard {
    LINE[a as usize][b as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every square with every relevant blocker layout, plus noise on squares
    /// that should not matter.
    #[test]
    fn magic_lookups_match_ray_walking() {
        for sq in 0..64usize {
            for is_rook in [true, false] {
                let mask = relevant_blockers(sq, is_rook);
                let mut occ = 0u64;
                loop {
                    for full in [occ, occ | !mask] {
                        let fast = if is_rook { rook(sq as u8, full) } else { bishop(sq as u8, full) };
                        assert_eq!(fast, slow_slider(sq, full, is_rook));
                    }
                    occ = occ.wrapping_sub(mask) & mask;
                    if occ == 0 {
                        break;
                    }
                }
            }
        }
    }
}
