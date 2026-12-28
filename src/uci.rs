//! UCI: the text protocol chess programs use to talk to engines. The GUI writes
//! commands like `position` and `go`; the engine answers with `bestmove`.
//!
//! The search runs on its own thread so that `stop` is heard while it thinks.

use std::io::BufRead;
use std::str::{FromStr, SplitWhitespace};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::nnue::Network;
use crate::search::{Limits, Searcher};
use crate::{Board, Color, Game};

const DEFAULT_HASH_MB: usize = 64;
const MAX_HASH_MB: usize = 4096;

/// The searcher is lent to the search thread and handed back when it finishes.
enum Engine {
    Idle(Box<Searcher>),
    Thinking { job: JoinHandle<Box<Searcher>>, infinite: bool },
}

impl Engine {
    fn wait(self, stop: &AtomicBool) -> Box<Searcher> {
        match self {
            Engine::Idle(searcher) => searcher,
            Engine::Thinking { job, infinite } => {
                // An infinite search would never finish by itself.
                if infinite {
                    stop.store(true, Ordering::Relaxed);
                }
                job.join().expect("the search thread panicked")
            }
        }
    }
}

pub fn run() {
    let mut searcher = Box::new(Searcher::new(DEFAULT_HASH_MB));
    searcher.verbose = true;
    let stop = searcher.stop.clone();
    let mut engine = Engine::Idle(searcher);
    let mut game = Game::new(Board::start());

    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let mut words = line.split_whitespace();
        match words.next() {
            Some("uci") => {
                println!("id name ELOquent {}", env!("CARGO_PKG_VERSION"));
                println!("id author Siddharth Kutty");
                println!("option name Hash type spin default {DEFAULT_HASH_MB} min 1 max {MAX_HASH_MB}");
                println!("option name EvalFile type string default <empty>");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("stop") => stop.store(true, Ordering::Relaxed),
            Some("quit") => {
                stop.store(true, Ordering::Relaxed);
                break;
            }
            Some("position") => match parse_position(words) {
                Ok(g) => game = g,
                Err(e) => println!("info string {e}"),
            },
            Some("ucinewgame") => {
                let mut searcher = engine.wait(&stop);
                searcher.clear();
                engine = Engine::Idle(searcher);
            }
            // Not part of the protocol: `trainer/check.py` uses it.
            Some("eval") => {
                let mut searcher = engine.wait(&stop);
                println!("info string eval cp {}", searcher.static_score(&game.board));
                engine = Engine::Idle(searcher);
            }
            Some("setoption") => {
                let mut searcher = engine.wait(&stop);
                let words: Vec<&str> = words.collect();
                if let Err(e) = set_option(&mut searcher, &words) {
                    println!("info string {e}");
                }
                engine = Engine::Idle(searcher);
            }
            Some("go") => {
                let (limits, infinite) = parse_go(words, game.board.side());
                let searcher = engine.wait(&stop);
                stop.store(false, Ordering::Relaxed);
                engine = start(searcher, game.clone(), limits, infinite);
            }
            // The protocol says to ignore anything unknown.
            _ => {}
        }
    }
    engine.wait(&stop);
}

/// `name <name> value <value>`
fn set_option(searcher: &mut Searcher, words: &[&str]) -> Result<(), String> {
    let ["name", name, "value", value @ ..] = words else {
        return Ok(());
    };
    // A file name may contain spaces.
    let value = value.join(" ");
    match name.to_ascii_lowercase().as_str() {
        "hash" => {
            let megabytes: usize = value.parse().map_err(|_| format!("bad hash size {value:?}"))?;
            searcher.set_hash(megabytes.clamp(1, MAX_HASH_MB));
        }
        "evalfile" if value.is_empty() || value == "<empty>" => searcher.set_network(None),
        "evalfile" => searcher.set_network(Some(Arc::new(Network::load(&value)?))),
        _ => {}
    }
    Ok(())
}

fn start(mut searcher: Box<Searcher>, game: Game, limits: Limits, infinite: bool) -> Engine {
    let stop: Arc<AtomicBool> = searcher.stop.clone();
    let job = thread::spawn(move || {
        let report = searcher.search(&game, limits);
        // The answer to `go infinite` may only be given after `stop`.
        while infinite && !stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
        }
        match report.best {
            Some(m) => println!("bestmove {m}"),
            None => println!("bestmove 0000"),
        }
        searcher
    });
    Engine::Thinking { job, infinite }
}

/// `startpos moves e2e4 ...` or `fen <fen> moves ...`
fn parse_position(words: SplitWhitespace) -> Result<Game, String> {
    let words: Vec<&str> = words.collect();
    let (setup, moves) = match words.iter().position(|&w| w == "moves") {
        Some(i) => (&words[..i], &words[i + 1..]),
        None => (&words[..], &[][..]),
    };
    let board = match setup {
        ["startpos"] => Board::start(),
        ["fen", fen @ ..] => Board::from_fen(&fen.join(" "))?,
        _ => return Err("expected startpos or fen".into()),
    };
    let mut game = Game::new(board);
    for uci in moves {
        game.play(game.board.parse_move(uci).ok_or(format!("illegal move {uci}"))?);
    }
    Ok(game)
}

/// Returns the limits and whether the search must wait for `stop`.
fn parse_go(mut words: SplitWhitespace, side: Color) -> (Limits, bool) {
    let (time_key, inc_key) = match side {
        Color::White => ("wtime", "winc"),
        Color::Black => ("btime", "binc"),
    };
    let mut limits = Limits::default();
    let (mut left, mut increment, mut moves_to_go) = (None, Duration::ZERO, None);
    while let Some(word) = words.next() {
        match word {
            "depth" => limits.depth = number(&mut words),
            "nodes" => limits.nodes = number(&mut words),
            "movetime" => limits.hard = millis(&mut words),
            "movestogo" => moves_to_go = number(&mut words),
            _ if word == time_key => left = millis(&mut words),
            _ if word == inc_key => increment = millis(&mut words).unwrap_or_default(),
            _ => {}
        }
    }
    if let Some(left) = left {
        let clock = Limits::clock(left, increment, moves_to_go);
        limits.soft = clock.soft;
        limits.hard = limits.hard.or(clock.hard);
    }
    let infinite = limits.depth.is_none() && limits.nodes.is_none() && limits.hard.is_none();
    (limits, infinite)
}

fn number<T: FromStr>(words: &mut SplitWhitespace) -> Option<T> {
    words.next()?.parse().ok()
}

/// Some GUIs send a negative clock when a player is out of time.
fn millis(words: &mut SplitWhitespace) -> Option<Duration> {
    number::<i64>(words).map(|ms| Duration::from_millis(ms.max(0) as u64))
}
