//! Checks that search finds what it must, and gets the draw rules right.

use std::time::Duration;

use eloquent::eval::evaluate;
use eloquent::game::Outcome;
use eloquent::search::{Limits, Report, Searcher, MATE, MATE_FOUND};
use eloquent::{Board, Game};

fn game(fen: &str, moves: &str) -> Game {
    let mut game = Game::new(Board::from_fen(fen).unwrap());
    for m in moves.split_whitespace() {
        game.play(game.board.parse_move(m).unwrap());
    }
    game
}

fn search(game: &Game, depth: i32) -> Report {
    Searcher::new(8).search(game, Limits { depth: Some(depth), ..Limits::default() })
}

#[test]
fn finds_forced_mates_and_counts_them_exactly() {
    for (fen, depth, plies) in [
        // Back rank, mate in 1.
        ("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", 3, 1),
        // The rook ladder, mate in 2.
        ("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 6, 3),
        // Smothered mate, giving up the queen first: Qg8+ Rxg8, Nf7#.
        ("r6k/6pp/7N/8/2Q5/8/8/6K1 w - - 0 1", 6, 3),
    ] {
        assert_eq!(search(&game(fen, ""), depth).score, MATE - plies, "{fen}");
    }
}

/// Mirroring the board and swapping colours changes nothing for the side to move.
#[test]
fn evaluation_treats_both_colours_alike() {
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
    ] {
        let mut fields = fen.split(' ');
        let swap = |c: char| {
            if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }
        };
        let ranks: Vec<String> =
            fields.next().unwrap().rsplit('/').map(|r| r.chars().map(swap).collect()).collect();
        let side = if fields.next() == Some("w") { "b" } else { "w" };
        let mirrored = format!("{} {side} - - 0 1", ranks.join("/"));
        let (a, b) = (Board::from_fen(fen).unwrap(), Board::from_fen(&mirrored).unwrap());
        assert_eq!(evaluate(&a), evaluate(&b), "{fen}");
    }
}

#[test]
fn the_losing_side_takes_a_perpetual_check() {
    // White is a queen and rook down, but Qe8+ Kh7 Qh5+ repeats for ever.
    let report = search(&game("6k1/6p1/8/7Q/8/8/1q4PP/r5BK w - - 0 1", ""), 8);
    assert_eq!(report.score, 0);
}

#[test]
fn a_position_from_the_game_must_come_back_twice_to_be_a_draw() {
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let shuffle = "g1f3 g8f6 f3g1 f6g8 ";
    assert_eq!(game(start, shuffle).outcome(), None);
    assert_eq!(game(start, &shuffle.repeat(2)).outcome(), Some(Outcome::Repetition));
}

#[test]
fn fifty_move_rule_yields_only_to_checkmate() {
    // A rook up, but any move that does not mate is the hundredth.
    assert_eq!(search(&game("7k/8/8/8/8/8/R7/4K3 w - - 99 80", ""), 4).score, 0);
    // Here the hundredth is mate.
    assert_eq!(search(&game("6k1/5ppp/8/8/8/8/8/R3K3 w - - 99 80", ""), 4).score, MATE - 1);
}

#[test]
fn finished_games_have_no_best_move() {
    let mated = search(&game("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1", ""), 3);
    assert_eq!((mated.best, mated.score), (None, -MATE));
    let stalemate = search(&game("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", ""), 3);
    assert_eq!((stalemate.best, stalemate.score), (None, 0));
}

/// Plays king and rook against king to the end: this needs the search, the
/// transposition table's mate scores and the draw rules to agree.
#[test]
fn converts_a_won_endgame() {
    let mut game = game("8/8/8/4k3/8/8/8/R3K3 w - - 0 1", "");
    let mut searcher = Searcher::new(8);
    while game.outcome().is_none() {
        let limits = Limits { nodes: Some(100_000), ..Limits::default() };
        game.play(searcher.search(&game, limits).best.unwrap());
    }
    assert_eq!(game.outcome(), Some(Outcome::Checkmate));
}

#[test]
fn always_has_a_legal_move_and_respects_the_clock() {
    let ms = Duration::from_millis;
    for left in [0, 1, 40, 200, 1000, 60_000] {
        let limits = Limits::clock(ms(left), Duration::ZERO, None);
        assert!(limits.hard.unwrap() <= ms(left.max(1)), "{left} ms left");
    }
    let game = Game::new(Board::start());
    let report = Searcher::new(8).search(&game, Limits::move_time(ms(0)));
    assert!(report.best.is_some() && report.score.abs() < MATE_FOUND);
}
