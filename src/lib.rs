//! ELOquent: a chess engine that learns from its own games.

pub mod attacks;
pub mod board;
pub mod eval;
pub mod game;
mod magics;
pub mod movegen;
pub mod nnue;
pub mod perft;
pub mod promotion;
pub mod search;
pub mod selfplay;
pub mod types;
pub mod uci;
mod zobrist;

pub use board::Board;
pub use game::Game;
pub use movegen::MoveList;
pub use types::{Color, Move, Piece, Square};
