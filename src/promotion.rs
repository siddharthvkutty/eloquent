//! The promotion match: is a new network really stronger than the old one?
//!
//! They play until the answer is clear. After every pair of games a *sequential
//! probability ratio test* (SPRT) compares two claims, "it is no better" and "it
//! is `GOAL` Elo better", and stops once one of them is about 19 times more likely
//! than the other. Big differences are settled quickly and small ones take longer,
//! and either way the verdict is wrong only about 1 time in 20.
//!
//! Each random opening is played twice with the sides swapped, so nobody gains
//! from a lucky start, and the pair counts as a single result.

use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use crate::nnue::Network;
use crate::search::Searcher;
use crate::selfplay::{random_opening, random_seed, white_result, HASH_MB, LIMITS};
use crate::Color;

/// The improvement worth finding, in Elo. Smaller goals need many more games.
const GOAL: f64 = 10.0;
/// ln(0.95 / 0.05): where the evidence is strong enough for a 5% error rate.
const CERTAIN: f64 = 2.944;
/// The formulas below need a reasonable sample before they can be trusted.
const MIN_PAIRS: u64 = 50;
/// Give up here: if it is this hard to tell, there is not much to gain.
const MAX_PAIRS: u64 = 15_000;

/// How many pairs ended with the new network taking 0, 1, 2, 3 or 4 half-points.
#[derive(Clone, Copy, Default)]
struct Tally([u64; 5]);

impl Tally {
    fn pairs(&self) -> u64 {
        self.0.iter().sum()
    }

    /// Average score per game from 0 to 1, and how much it varies between pairs.
    fn mean_and_variance(&self) -> (f64, f64) {
        // A trace of every result keeps the variance above zero.
        let counts = self.0.map(|n| n as f64 + 1e-3);
        let total: f64 = counts.iter().sum();
        let average = |f: &dyn Fn(f64) -> f64| -> f64 {
            counts.iter().enumerate().map(|(i, n)| n * f(i as f64 / 4.0)).sum::<f64>() / total
        };
        let mean = average(&|score| score);
        (mean, average(&|score| (score - mean).powi(2)))
    }

    /// The log of how much more likely these results are if the new network is
    /// `GOAL` Elo better than if it is no better.
    fn evidence(&self) -> f64 {
        let (mean, variance) = self.mean_and_variance();
        let (same, better) = (0.5, expected_score(GOAL));
        self.pairs() as f64 * (better - same) * (2.0 * mean - same - better) / (2.0 * variance)
    }

    /// Some(true) to promote, Some(false) to reject, None to keep playing.
    fn verdict(&self) -> Option<bool> {
        let evidence = self.evidence();
        if self.pairs() < MIN_PAIRS {
            None
        } else if evidence >= CERTAIN {
            Some(true)
        } else if evidence <= -CERTAIN || self.pairs() >= MAX_PAIRS {
            Some(false)
        } else {
            None
        }
    }

    /// The Elo difference, with a 95% range. Stopping at a good moment flatters
    /// the winner a little, so treat it as an estimate.
    fn elo(&self) -> (f64, f64, f64) {
        let (mean, variance) = self.mean_and_variance();
        let margin = 1.96 * (variance / self.pairs() as f64).sqrt();
        (elo_from(mean), elo_from(mean - margin), elo_from(mean + margin))
    }
}

/// The definition of Elo: the average score a rating advantage should bring.
fn expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

fn elo_from(score: f64) -> f64 {
    // A perfect score would be infinitely many Elo, so stop at about 800.
    let score = score.clamp(0.01, 0.99);
    -400.0 * (1.0 / score - 1.0).log10()
}

/// Plays one opening from both sides. Returns the half-points `new` took, 0 to 4.
pub fn play_pair(new: &mut Searcher, old: &mut Searcher, seed: u64) -> usize {
    let mut points = 0;
    for new_side in [Color::White, Color::Black] {
        new.clear();
        old.clear();
        let mut game = random_opening(seed);
        let outcome = loop {
            if let Some(outcome) = game.outcome() {
                break outcome;
            }
            let player = if game.board.side() == new_side { &mut *new } else { &mut *old };
            game.play(player.search(&game, LIMITS).best.expect("the game is not over"));
        };
        let white = white_result(outcome, game.board.side());
        points += if new_side == Color::White { white } else { 2 - white } as usize;
    }
    points
}

/// Runs the match and returns whether `new` should replace `old`. None stands for
/// the hand-written evaluation, Gen 0.
pub fn run(new: Option<Network>, old: Option<Network>, threads: usize) -> bool {
    let promoted = play(new, old, threads, Tally::verdict);
    println!("{}", if promoted { "PROMOTED" } else { "REJECTED" });
    promoted
}

/// Plays a fixed number of games instead. There is no verdict, but the Elo is a
/// fair estimate because the result does not decide when to stop.
pub fn measure(new: Option<Network>, old: Option<Network>, games: u64, threads: usize) {
    play(new, old, threads, |tally| (tally.pairs() * 2 >= games).then_some(()));
}

/// Plays pairs of games until `finished` returns something.
fn play<T>(
    new: Option<Network>,
    old: Option<Network>,
    threads: usize,
    finished: impl Fn(&Tally) -> Option<T>,
) -> T {
    let networks = [new, old].map(|n| n.map(Arc::new));
    let (sender, receiver) = mpsc::channel();
    for _ in 0..threads {
        let (sender, networks) = (sender.clone(), networks.clone());
        thread::spawn(move || {
            let [mut new, mut old] = networks.map(|network| {
                let mut searcher = Searcher::new(HASH_MB);
                searcher.set_network(network);
                searcher
            });
            // Sending fails once the verdict is in and nobody listens any more.
            while sender.send(play_pair(&mut new, &mut old, random_seed())).is_ok() {}
        });
    }
    drop(sender);

    let mut tally = Tally::default();
    let mut last_print = Instant::now();
    for points in receiver {
        tally.0[points] += 1;
        let verdict = finished(&tally);
        if verdict.is_some() || last_print.elapsed() > Duration::from_secs(10) {
            last_print = Instant::now();
            let (elo, low, high) = tally.elo();
            println!(
                "{} games: score {:.1}%, {elo:+.0} Elo (95%: {low:+.0} to {high:+.0}), \
                 evidence {:+.2} of {CERTAIN}",
                tally.pairs() * 2,
                tally.mean_and_variance().0 * 100.0,
                tally.evidence(),
            );
        }
        if let Some(verdict) = verdict {
            return verdict;
        }
    }
    unreachable!("the players only stop after the verdict")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zobrist::splitmix;

    /// Simulates 1,000 matches where the true difference is known, and returns the
    /// share that ended in promotion.
    fn promotions(elo: f64) -> f64 {
        let mut state = 0u64;
        // 30% of games drawn; the rest split to give the right average score.
        let win = expected_score(elo) - 0.15;
        let mut half_points = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let x = splitmix(state) as f64 / u64::MAX as f64;
            if x < win { 2 } else if x < win + 0.3 { 1 } else { 0 }
        };
        let promoted = (0..1000).filter(|_| {
            let mut tally = Tally::default();
            loop {
                tally.0[half_points() + half_points()] += 1;
                if let Some(verdict) = tally.verdict() {
                    break verdict;
                }
            }
        });
        promoted.count() as f64 / 1000.0
    }

    #[test]
    fn verdicts_are_wrong_about_one_time_in_twenty() {
        let (equal, better) = (promotions(0.0), promotions(GOAL));
        assert!((0.02..0.07).contains(&equal), "promoted {equal} of equal networks");
        assert!((0.93..0.98).contains(&better), "promoted {better} of better networks");
        assert!(promotions(-GOAL) < 0.01);
        assert!(promotions(5.0 * GOAL) > 0.99);
    }
}
