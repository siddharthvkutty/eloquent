//! Small vocabulary types shared by the whole engine.

use std::fmt;

/// A square index: a1 = 0, b1 = 1, ... h8 = 63.
pub type Square = u8;

/// A set of squares, one bit each. Bit 0 is a1, bit 63 is h8.
pub type Bitboard = u64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Color {
    White,
    Black,
}

impl Color {
    #[inline(always)]
    pub fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Piece {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl Piece {
    pub const ALL: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];

    pub fn to_char(self) -> char {
        ['p', 'n', 'b', 'r', 'q', 'k'][self as usize]
    }

    pub fn from_char(c: char) -> Option<Piece> {
        let c = c.to_ascii_lowercase();
        Piece::ALL.into_iter().find(|p| p.to_char() == c)
    }
}

pub fn square_name(sq: Square) -> String {
    format!("{}{}", (b'a' + sq % 8) as char, (b'1' + sq / 8) as char)
}

pub fn parse_square(s: &str) -> Option<Square> {
    match s.as_bytes() {
        [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some((r - b'1') * 8 + (f - b'a')),
        _ => None,
    }
}

/// Removes and returns the lowest square in a bitboard.
#[inline(always)]
pub fn pop_lsb(bb: &mut Bitboard) -> Square {
    let sq = bb.trailing_zeros() as Square;
    *bb &= *bb - 1;
    sq
}

/// A move packed into 16 bits: from (6), to (6), flag (4).
///
/// Staying this small matters later: the transposition table and the self-play
/// data both store millions of moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const CASTLE_KING: u16 = 2;
    pub const CASTLE_QUEEN: u16 = 3;
    /// Bit 2 marks a capture and bit 3 a promotion, so both are one-bit tests.
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    /// The low two bits of a promotion pick knight, bishop, rook or queen.
    pub const PROMOTION: u16 = 8;

    #[inline(always)]
    pub fn new(from: Square, to: Square, flag: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flag << 12)
    }

    #[inline(always)]
    pub fn from(self) -> Square {
        (self.0 & 63) as Square
    }

    #[inline(always)]
    pub fn to(self) -> Square {
        (self.0 >> 6 & 63) as Square
    }

    #[inline(always)]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.flag() & Self::CAPTURE != 0
    }

    #[inline(always)]
    pub fn promotion(self) -> Option<Piece> {
        if self.flag() & Self::PROMOTION == 0 {
            return None;
        }
        Some([Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen][(self.flag() & 3) as usize])
    }
}

/// UCI notation, e.g. `e2e4` or `e7e8q`.
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", square_name(self.from()), square_name(self.to()))?;
        match self.promotion() {
            Some(p) => write!(f, "{}", p.to_char()),
            None => Ok(()),
        }
    }
}
