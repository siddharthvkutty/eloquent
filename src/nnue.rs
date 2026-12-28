//! The learned evaluation: a small neural network that runs fast on a CPU
//! (NNUE, "efficiently updatable neural network").
//!
//! There are 768 inputs, one for each combination of side, piece type and square,
//! which are 1 if that piece is there and 0 if not. They feed 256 hidden values,
//! and those feed one output, the score.
//!
//! Two things make it fast. A move changes only a few inputs, so the hidden values
//! are adjusted instead of recomputed. And every number is a small integer instead
//! of a fraction, so the processor can handle many at once.
//!
//! The hidden values are kept twice, once as each side sees the board (its own
//! pieces first, its own pawns moving up). Both use the same weights, so whatever
//! the network learns as White it also knows as Black.

use crate::search::MATE_FOUND;
use crate::types::*;
use crate::zobrist::splitmix;
use crate::Board;

pub const HIDDEN: usize = 256;
const INPUTS: usize = 768;

/// A hidden value of 1.0 is stored as 255, and an output weight of 1.0 as 64.
const HIDDEN_ONE: i32 = 255;
const OUTPUT_ONE: i32 = 64;
/// An output of 1.0 means 400 centipawns.
const SCALE: i32 = 400;
/// The largest output weight for which weight * 255 still fits in 16 bits.
const MAX_OUTPUT_WEIGHT: i16 = 127;

/// The start of every network file. The digit changes if the layout ever does.
const MAGIC: &[u8; 8] = b"ELOQNET1";

type Hidden = [i16; HIDDEN];

/// The file holds the magic bytes, then these fields in order, little-endian.
#[derive(Clone, PartialEq, Debug)]
pub struct Network {
    /// How much each input adds to each hidden value.
    inputs: Vec<Hidden>,
    bias: Hidden,
    /// Weights for the hidden values of the side to move, then of the other side.
    output: [Hidden; 2],
    output_bias: i32,
}

/// The hidden values for one position, and the position they belong to.
#[derive(Clone)]
pub struct Accumulator {
    /// As seen by White, then by Black.
    hidden: [Hidden; 2],
    /// Which pieces have been counted: [color][piece type].
    pieces: [[Bitboard; 6]; 2],
}

impl Network {
    /// A network that knows nothing: small random weights. This is where the
    /// learning starts from.
    pub fn random(mut seed: u64) -> Network {
        // A random whole number from -range to range.
        let mut random = |range: u64| {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            (splitmix(seed) % (2 * range + 1)) as i16 - range as i16
        };
        Network {
            inputs: (0..INPUTS).map(|_| std::array::from_fn(|_| random(25))).collect(),
            bias: std::array::from_fn(|_| random(25)),
            output: std::array::from_fn(|_| std::array::from_fn(|_| random(6))),
            output_bias: 0,
        }
    }

    pub fn load(path: &str) -> Result<Network, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Network::from_bytes(&bytes).ok_or(format!("{path} is not a usable network file"))
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Network> {
        let body = bytes.strip_prefix(MAGIC)?;
        if body.len() != 2 * HIDDEN * (INPUTS + 3) + 4 {
            return None;
        }
        let (weights, output_bias) = body.split_at(body.len() - 4);
        let mut numbers = weights.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]));
        let mut row = || -> Hidden { std::array::from_fn(|_| numbers.next().unwrap()) };
        let network = Network {
            inputs: (0..INPUTS).map(|_| row()).collect(),
            bias: row(),
            output: [row(), row()],
            output_bias: i32::from_le_bytes(output_bias.try_into().unwrap()),
        };
        let fits = |w: &i16| (-MAX_OUTPUT_WEIGHT..=MAX_OUTPUT_WEIGHT).contains(w);
        network.output.as_flattened().iter().all(fits).then_some(network)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let rows = self.inputs.iter().chain([&self.bias]).chain(&self.output);
        let mut bytes = MAGIC.to_vec();
        bytes.extend(rows.flatten().flat_map(|w| w.to_le_bytes()));
        bytes.extend(self.output_bias.to_le_bytes());
        bytes
    }

    /// The accumulator of an empty board.
    pub fn empty(&self) -> Accumulator {
        Accumulator { hidden: [self.bias; 2], pieces: [[0; 6]; 2] }
    }

    /// Brings `acc` from whatever position it holds to `board`, by adding the
    /// pieces that appeared and subtracting those that left. Any starting point
    /// gives the right answer; a closer one gives it sooner.
    pub fn update(&self, acc: &mut Accumulator, board: &Board) {
        for color in [Color::White, Color::Black] {
            for piece in Piece::ALL {
                let now = board.pieces(color, piece);
                let before = std::mem::replace(&mut acc.pieces[color as usize][piece as usize], now);
                let (mut added, mut removed) = (now & !before, before & !now);
                while added != 0 {
                    let sq = pop_lsb(&mut added);
                    self.adjust(acc, color, piece, sq, |h, w| *h += w);
                }
                while removed != 0 {
                    let sq = pop_lsb(&mut removed);
                    self.adjust(acc, color, piece, sq, |h, w| *h -= w);
                }
            }
        }
    }

    #[inline(always)]
    fn adjust(
        &self,
        acc: &mut Accumulator,
        color: Color,
        piece: Piece,
        sq: Square,
        change: impl Fn(&mut i16, i16),
    ) {
        for viewer in [Color::White, Color::Black] {
            let theirs = (color != viewer) as usize;
            // Black sees the board upside down.
            let sq = if viewer == Color::White { sq } else { sq ^ 56 };
            let weights = &self.inputs[(theirs * 6 + piece as usize) * 64 + sq as usize];
            for (h, &w) in acc.hidden[viewer as usize].iter_mut().zip(weights) {
                change(h, w);
            }
        }
    }

    /// The score for the side to move, in centipawns.
    pub fn evaluate(&self, acc: &Accumulator, side: Color) -> i32 {
        let views = [&acc.hidden[side as usize], &acc.hidden[side.flip() as usize]];
        let mut sum = 0;
        for (hidden, weights) in views.into_iter().zip(&self.output) {
            for (&h, &w) in hidden.iter().zip(weights) {
                // Each hidden value is limited to 0..1 and then squared. Without
                // a bend like this the network could only add up piece values,
                // and never learn that one piece matters more next to another.
                let h = h.clamp(0, HIDDEN_ONE as i16);
                sum += (h * w) as i32 * h as i32;
            }
        }
        let output = sum / HIDDEN_ONE + self.output_bias;
        let score = output as i64 * SCALE as i64 / (HIDDEN_ONE * OUTPUT_ONE) as i64;
        // Never let an opinion pass for a forced mate.
        score.clamp(1 - MATE_FOUND as i64, MATE_FOUND as i64 - 1) as i32
    }
}
