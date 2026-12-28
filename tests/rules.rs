//! Checks the rules of chess against published perft counts:
//! https://www.chessprogramming.org/Perft_Results

use eloquent::board::START_FEN;
use eloquent::perft::perft;
use eloquent::{Board, MoveList};

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

/// (position, depth, expected count)
const PERFT: [(&str, u32, u64); 6] = [
    (START_FEN, 5, 4_865_609),
    (KIWIPETE, 4, 4_085_603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15_833_292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
];

#[test]
fn perft_matches_published_counts() {
    for (fen, depth, expected) in PERFT {
        assert_eq!(perft(&Board::from_fen(fen).unwrap(), depth), expected, "{fen}");
    }
}

/// Writing a position out and reading it back rebuilds everything from scratch,
/// so this also proves the incrementally updated hash never drifts.
#[test]
fn every_position_survives_a_fen_round_trip() {
    fn walk(board: &Board, depth: u32) {
        assert_eq!(Board::from_fen(&board.to_fen()).as_ref(), Ok(board));
        if depth > 0 {
            let mut moves = MoveList::new();
            board.legal_moves(&mut moves);
            for &m in moves.iter() {
                walk(&board.make_move(m), depth - 1);
            }
        }
    }
    for (fen, _, _) in PERFT {
        walk(&Board::from_fen(fen).unwrap(), 3);
    }
}

#[test]
fn move_order_does_not_change_the_hash() {
    let play = |moves: &str| {
        moves.split(' ').fold(Board::start(), |b, m| b.make_move(b.parse_move(m).unwrap()))
    };
    assert_eq!(play("g1f3 g8f6 b1c3").hash(), play("b1c3 g8f6 g1f3").hash());
    assert_ne!(play("g1f3").hash(), Board::start().hash());
}

#[test]
fn bad_fens_are_rejected() {
    for fen in [
        "",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
        "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - e4 0 1",
    ] {
        assert!(Board::from_fen(fen).is_err(), "{fen}");
    }
}
