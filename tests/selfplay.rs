//! Checks the training data: a silent mistake here would teach the net nonsense.

use std::sync::Arc;

use eloquent::nnue::Network;
use eloquent::promotion::play_pair;
use eloquent::search::Searcher;
use eloquent::selfplay::play_game;

#[test]
fn games_repeat_from_their_seed_and_records_make_sense() {
    let mut searcher = Searcher::new(8);
    searcher.set_network(Some(Arc::new(Network::random(1))));
    let (first, _) = play_game(&mut searcher, 1);
    let (other, _) = play_game(&mut searcher, 2);
    assert_ne!(first, other);
    assert_eq!(first, play_game(&mut searcher, 1).0, "earlier games must not leak into later ones");

    for record in first.iter().chain(&other) {
        let occupied = u64::from_le_bytes(record[..8].try_into().unwrap());
        let count = occupied.count_ones() as usize;
        let codes: Vec<u8> = (0..32).map(|i| record[8 + i / 2] >> (i % 2 * 4) & 15).collect();
        for king in [5, 13] {
            assert_eq!(codes[..count].iter().filter(|&&c| c == king).count(), 1);
        }
        assert!(codes[count..].iter().all(|&c| c == 0));
        assert!(record[26] <= 2);
    }
}

/// Swapping sides has to cancel out exactly when both players are the same.
#[test]
fn a_network_draws_level_with_itself() {
    let network = Arc::new(Network::random(1));
    let [mut a, mut b] = [(); 2].map(|_| {
        let mut searcher = Searcher::new(8);
        searcher.set_network(Some(network.clone()));
        searcher
    });
    for seed in 1..=2 {
        assert_eq!(play_pair(&mut a, &mut b, seed), 2);
    }
}
