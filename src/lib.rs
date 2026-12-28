//! ELOquent: a chess engine that learns from its own games.

pub mod attacks;
pub mod board;
mod magics;
pub mod movegen;
pub mod perft;
pub mod types;
mod zobrist;

pub use board::Board;
pub use movegen::MoveList;
pub use types::{Color, Move, Piece, Square};
