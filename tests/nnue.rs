//! Checks the network's arithmetic. What it has learned is tested by matches.
//! In test builds the search also compares one in 16 adjusted evaluations with
//! one computed from scratch, so `tests/selfplay.rs` covers the shortcut.

use eloquent::nnue::Network;
use eloquent::Board;

fn score(network: &Network, fen: &str) -> i32 {
    let board = Board::from_fen(fen).unwrap();
    let mut acc = network.empty();
    network.update(&mut acc, &board);
    network.evaluate(&acc, board.side())
}

#[test]
fn both_colours_get_the_same_judgment() {
    let network = Network::random(7);
    let white = score(&network, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w - - 0 1");
    let black = score(&network, "r3k2r/pppbbppp/2n2q1P/1P2p3/3pn3/BN2PNP1/P1PPQPB1/R3K2R b - - 0 1");
    assert_eq!(white, black);
    assert_ne!(white, score(&network, "4k3/8/8/8/8/8/8/4K2R w - - 0 1"));
}

#[test]
fn network_files_round_trip_and_bad_ones_are_rejected() {
    let network = Network::random(7);
    let mut bytes = network.to_bytes();
    assert_eq!(Network::from_bytes(&bytes), Some(network));
    assert_eq!(Network::from_bytes(&bytes[..bytes.len() - 1]), None);
    assert_eq!(Network::from_bytes(b""), None);
    // An output weight too large for the 16-bit arithmetic.
    let last_weight = bytes.len() - 6;
    bytes[last_weight..last_weight + 2].copy_from_slice(&128i16.to_le_bytes());
    assert_eq!(Network::from_bytes(&bytes), None);
}
