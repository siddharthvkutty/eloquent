//! The position: where the pieces are, whose turn it is, and how a move changes it.

use std::fmt;

use crate::attacks;
use crate::movegen::MoveList;
use crate::types::*;
use crate::zobrist::KEYS;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Castling rights as bits: white king side, white queen side, then black.
pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

/// Rights that survive a move touching each square. A king or rook leaving home,
/// or a rook being captured there, removes the matching right.
const CASTLING_KEPT: [u8; 64] = {
    let mut kept = [15; 64];
    kept[0] = !WQ & 15;
    kept[4] = !(WK | WQ) & 15;
    kept[7] = !WK & 15;
    kept[56] = !BQ & 15;
    kept[60] = !(BK | BQ) & 15;
    kept[63] = !BK & 15;
    kept
};

/// A chess position.
///
/// Pieces are stored twice: bitboards answer "where are all the knights?" and the
/// `squares` array answers "what is on e4?". Making a move copies the whole
/// struct, so undoing one is just dropping the copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Board {
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
    squares: [Option<Piece>; 64],
    side: Color,
    castling: u8,
    /// Set only when an enemy pawn is placed to capture en passant, so positions
    /// that are really the same also hash the same.
    ep: Option<Square>,
    /// Half-moves since a capture or pawn move, for the fifty-move rule.
    halfmove: u16,
    fullmove: u16,
    hash: u64,
}

impl Board {
    pub fn start() -> Board {
        Board::from_fen(START_FEN).unwrap()
    }

    #[inline(always)]
    pub fn side(&self) -> Color {
        self.side
    }

    #[inline(always)]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline(always)]
    pub fn castling(&self) -> u8 {
        self.castling
    }

    #[inline(always)]
    pub fn ep(&self) -> Option<Square> {
        self.ep
    }

    #[inline(always)]
    pub fn halfmove(&self) -> u16 {
        self.halfmove
    }

    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    #[inline(always)]
    pub fn color(&self, color: Color) -> Bitboard {
        self.colors[color as usize]
    }

    #[inline(always)]
    pub fn pieces(&self, color: Color, piece: Piece) -> Bitboard {
        self.pieces[piece as usize] & self.colors[color as usize]
    }

    #[inline(always)]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.squares[sq as usize]
    }

    #[inline(always)]
    pub fn king(&self, color: Color) -> Square {
        self.pieces(color, Piece::King).trailing_zeros() as Square
    }

    /// Pieces of `by` that attack `sq`, given an occupancy. Works backwards: a
    /// knight attacks us exactly when a knight on our square would attack it.
    #[inline]
    pub fn attackers(&self, sq: Square, by: Color, occ: Bitboard) -> Bitboard {
        let p = &self.pieces;
        let queens = p[Piece::Queen as usize];
        (attacks::pawn(by.flip(), sq) & p[Piece::Pawn as usize]
            | attacks::knight(sq) & p[Piece::Knight as usize]
            | attacks::king(sq) & p[Piece::King as usize]
            | attacks::bishop(sq, occ) & (p[Piece::Bishop as usize] | queens)
            | attacks::rook(sq, occ) & (p[Piece::Rook as usize] | queens))
            & self.color(by)
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.attackers(self.king(self.side), self.side.flip(), self.occupied()) != 0
    }

    /// Adds or removes a piece (XOR does either) and keeps the hash in step.
    #[inline(always)]
    fn toggle(&mut self, color: Color, piece: Piece, sq: Square) {
        self.pieces[piece as usize] ^= 1 << sq;
        self.colors[color as usize] ^= 1 << sq;
        self.hash ^= KEYS.piece[color as usize][piece as usize][sq as usize];
    }

    #[inline(always)]
    fn put(&mut self, color: Color, piece: Piece, sq: Square) {
        self.toggle(color, piece, sq);
        self.squares[sq as usize] = Some(piece);
    }

    #[inline(always)]
    fn remove(&mut self, color: Color, piece: Piece, sq: Square) {
        self.toggle(color, piece, sq);
        self.squares[sq as usize] = None;
    }

    /// Returns the position after `m`, which must be legal here.
    pub fn make_move(&self, m: Move) -> Board {
        let mut b = *self;
        let (us, them) = (self.side, self.side.flip());
        let (from, to) = (m.from(), m.to());
        let piece = self.squares[from as usize].expect("no piece on the from square");

        if let Some(ep) = b.ep.take() {
            b.hash ^= KEYS.ep_file[ep as usize % 8];
        }
        b.halfmove += 1;

        if m.flag() == Move::EN_PASSANT {
            // The captured pawn sits beside us, not on the target square.
            b.remove(them, Piece::Pawn, to ^ 8);
        } else if m.is_capture() {
            let captured = self.squares[to as usize].expect("no piece to capture");
            b.remove(them, captured, to);
        }
        if m.is_capture() || piece == Piece::Pawn {
            b.halfmove = 0;
        }

        b.remove(us, piece, from);
        b.put(us, m.promotion().unwrap_or(piece), to);

        match m.flag() {
            Move::CASTLE_KING => {
                b.remove(us, Piece::Rook, to + 1);
                b.put(us, Piece::Rook, to - 1);
            }
            Move::CASTLE_QUEEN => {
                b.remove(us, Piece::Rook, to - 2);
                b.put(us, Piece::Rook, to + 1);
            }
            Move::DOUBLE_PUSH => b.set_ep((from + to) / 2, them),
            _ => {}
        }

        let kept = b.castling & CASTLING_KEPT[from as usize] & CASTLING_KEPT[to as usize];
        b.hash ^= KEYS.castling[b.castling as usize] ^ KEYS.castling[kept as usize];
        b.castling = kept;

        if us == Color::Black {
            b.fullmove += 1;
        }
        b.side = them;
        b.hash ^= KEYS.black_to_move;
        b
    }

    /// Passes the turn. Illegal in chess, but search uses it to ask "am I so far
    /// ahead that I could skip a move?". Must not be called while in check.
    pub fn make_null(&self) -> Board {
        let mut b = *self;
        if let Some(ep) = b.ep.take() {
            b.hash ^= KEYS.ep_file[ep as usize % 8];
        }
        // Stops repetition checks from looking back past the pass.
        b.halfmove = 0;
        b.side = b.side.flip();
        b.hash ^= KEYS.black_to_move;
        b
    }

    /// Whether `color` has anything besides pawns and the king.
    #[inline]
    pub fn has_pieces(&self, color: Color) -> bool {
        self.color(color)
            & !(self.pieces[Piece::Pawn as usize] | self.pieces[Piece::King as usize])
            != 0
    }

    /// Bare kings, or one lone knight or bishop: nobody can ever be mated.
    #[inline]
    pub fn insufficient_material(&self) -> bool {
        let minors = self.pieces[Piece::Knight as usize] | self.pieces[Piece::Bishop as usize];
        let kings = self.pieces[Piece::King as usize];
        self.occupied() == minors | kings && minors.count_ones() <= 1
    }

    /// Records an en passant square if `capturer` has a pawn that attacks it.
    fn set_ep(&mut self, ep: Square, capturer: Color) {
        if attacks::pawn(capturer.flip(), ep) & self.pieces(capturer, Piece::Pawn) != 0 {
            self.ep = Some(ep);
            self.hash ^= KEYS.ep_file[ep as usize % 8];
        }
    }

    /// Finds the legal move written in UCI notation, e.g. `e2e4`.
    pub fn parse_move(&self, uci: &str) -> Option<Move> {
        let mut moves = MoveList::new();
        self.legal_moves(&mut moves);
        moves.iter().copied().find(|m| m.to_string() == uci)
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(format!("FEN needs at least 4 fields: {fen:?}"));
        }
        let mut b = Board {
            pieces: [0; 6],
            colors: [0; 2],
            squares: [None; 64],
            side: Color::White,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        };

        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN needs 8 ranks".into());
        }
        for (i, row) in ranks.iter().enumerate() {
            let mut file = 0;
            for c in row.chars() {
                if let Some(skip @ 1..=8) = c.to_digit(10) {
                    file += skip as usize;
                } else {
                    let piece = Piece::from_char(c).ok_or(format!("bad piece {c:?}"))?;
                    if file > 7 {
                        return Err(format!("rank {} is too long", 8 - i));
                    }
                    let color = if c.is_ascii_uppercase() { Color::White } else { Color::Black };
                    b.put(color, piece, ((7 - i) * 8 + file) as Square);
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("rank {} does not have 8 squares", 8 - i));
            }
        }
        for color in [Color::White, Color::Black] {
            if b.pieces(color, Piece::King).count_ones() != 1 {
                return Err(format!("{color:?} must have exactly one king"));
            }
        }
        if b.pieces[Piece::Pawn as usize] & 0xFF00_0000_0000_00FF != 0 {
            return Err("pawn on the first or last rank".into());
        }

        match fields[1] {
            "w" => {}
            "b" => {
                b.side = Color::Black;
                b.hash ^= KEYS.black_to_move;
            }
            s => return Err(format!("bad side to move {s:?}")),
        }
        if b.attackers(b.king(b.side.flip()), b.side, b.occupied()) != 0 {
            return Err("the side that just moved is in check".into());
        }

        for c in fields[2].chars().filter(|&c| c != '-') {
            let (right, color, king, rook) = match c {
                'K' => (WK, Color::White, 4, 7),
                'Q' => (WQ, Color::White, 4, 0),
                'k' => (BK, Color::Black, 60, 63),
                'q' => (BQ, Color::Black, 60, 56),
                _ => return Err(format!("bad castling right {c:?}")),
            };
            // Ignore rights the piece placement rules out.
            if b.king(color) == king && b.pieces(color, Piece::Rook) & 1 << rook != 0 {
                b.castling |= right;
            }
        }
        b.hash ^= KEYS.castling[b.castling as usize];

        if fields[3] != "-" {
            let ep = parse_square(fields[3]).ok_or(format!("bad square {:?}", fields[3]))?;
            let (rank, origin) = match b.side {
                Color::White => (5, ep + 8 & 63),
                Color::Black => (2, ep.wrapping_sub(8) & 63),
            };
            let pushed = b.pieces(b.side.flip(), Piece::Pawn) & 1 << (ep ^ 8) != 0;
            if ep / 8 != rank || !pushed || b.occupied() & (1 << ep | 1 << origin) != 0 {
                return Err(format!("impossible en passant square {:?}", fields[3]));
            }
            b.set_ep(ep, b.side);
        }

        let number = |i: usize, default: u16| match fields.get(i) {
            Some(s) => s.parse::<u16>().map_err(|_| format!("bad move counter {s:?}")),
            None => Ok(default),
        };
        b.halfmove = number(4, 0)?;
        b.fullmove = number(5, 1)?;
        Ok(b)
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.char_at(rank * 8 + file) {
                    None => empty += 1,
                    Some(c) => {
                        if empty > 0 {
                            out += &empty.to_string();
                            empty = 0;
                        }
                        out.push(c);
                    }
                }
            }
            if empty > 0 {
                out += &empty.to_string();
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out += if self.side == Color::White { " w " } else { " b " };
        for (right, c) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
            if self.castling & right != 0 {
                out.push(c);
            }
        }
        if self.castling == 0 {
            out.push('-');
        }
        let ep = self.ep.map_or("-".into(), square_name);
        out + &format!(" {ep} {} {}", self.halfmove, self.fullmove)
    }

    /// FEN letter on a square: upper case for white.
    fn char_at(&self, sq: Square) -> Option<char> {
        let c = self.piece_at(sq)?.to_char();
        let white = self.color(Color::White) & 1 << sq != 0;
        Some(if white { c.to_ascii_uppercase() } else { c })
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                write!(f, " {}", self.char_at(rank * 8 + file).unwrap_or('.'))?;
            }
            writeln!(f)?;
        }
        writeln!(f, "\n   a b c d e f g h\n\n{}", self.to_fen())
    }
}
