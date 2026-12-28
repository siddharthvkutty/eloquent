use std::io::Write;
use std::time::{Duration, Instant};

use eloquent::board::START_FEN;
use eloquent::nnue::Network;
use eloquent::perft::divide;
use eloquent::search::{uci_score, Limits, Searcher};
use eloquent::{promotion, selfplay, uci, Board, Color, Game};

const USAGE: &str = "usage: eloquent                      (UCI mode, for chess programs)
       eloquent play [white|black]   (play in the terminal)
       eloquent newnet <net> <seed>  (a network with random weights)
       eloquent selfplay <net> <file> <positions> [threads]
       eloquent measure <net> <other net> <games> [threads]
       eloquent match <new net> <old net> [threads]
                                     (exit code 0: promoted, 2: rejected;
                                      gen0 stands for the hand-written evaluation)
       eloquent show [fen]
       eloquent perft <depth> [fen]";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = run(&args) {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        None | Some("uci") => uci::run(),
        Some("play") => match args.get(1).map(String::as_str) {
            None | Some("white") => play(Color::White),
            Some("black") => play(Color::Black),
            _ => return Err(USAGE.into()),
        },
        Some("newnet") => {
            let path = args.get(1).ok_or(USAGE)?;
            let seed = args.get(2).and_then(|n| n.parse().ok()).ok_or(USAGE)?;
            // Refuses to replace a file, which could be a trained network.
            std::fs::File::create_new(path)
                .and_then(|mut file| file.write_all(&Network::random(seed).to_bytes()))
                .map_err(|e| format!("{path}: {e}"))?;
        }
        Some("selfplay") => {
            let (Some(net), Some(path)) = (args.get(1), args.get(2)) else {
                return Err(USAGE.into());
            };
            let target = args.get(3).and_then(|n| n.parse().ok()).ok_or(USAGE)?;
            selfplay::run(Network::load(net)?, path, target, threads(args.get(4))?)?;
        }
        Some("match") => {
            let (Some(new), Some(old)) = (args.get(1), args.get(2)) else {
                return Err(USAGE.into());
            };
            if !promotion::run(player(new)?, player(old)?, threads(args.get(3))?) {
                std::process::exit(2);
            }
        }
        Some("measure") => {
            let (Some(new), Some(old)) = (args.get(1), args.get(2)) else {
                return Err(USAGE.into());
            };
            let games = args.get(3).and_then(|n| n.parse().ok()).ok_or(USAGE)?;
            promotion::measure(player(new)?, player(old)?, games, threads(args.get(4))?);
        }
        Some("show") => print!("{}", board_from(&args[1..])?),
        Some("perft") => {
            let depth = args.get(1).and_then(|d| d.parse().ok()).filter(|&d| d > 0).ok_or(USAGE)?;
            let board = board_from(&args[2..])?;
            let start = Instant::now();
            let counts = divide(&board, depth);
            let seconds = start.elapsed().as_secs_f64();
            for (m, n) in &counts {
                println!("{m}: {n}");
            }
            let total: u64 = counts.iter().map(|(_, n)| n).sum();
            println!("\n{total} positions in {seconds:.2}s ({:.0}M/s)", total as f64 / seconds / 1e6);
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

/// A network file, or None for `gen0`, the hand-written evaluation.
fn player(name: &str) -> Result<Option<Network>, String> {
    match name {
        "gen0" => Ok(None),
        path => Network::load(path).map(Some),
    }
}

fn threads(arg: Option<&String>) -> Result<usize, String> {
    match arg {
        Some(n) => n.parse().ok().filter(|&n| n > 0).ok_or(USAGE.into()),
        // Leave the rest of the computer to whoever is using it.
        None => Ok(3),
    }
}

/// Accepts a FEN as one quoted argument or several; none means the start position.
fn board_from(args: &[String]) -> Result<Board, String> {
    if args.is_empty() {
        Board::from_fen(START_FEN)
    } else {
        Board::from_fen(&args.join(" "))
    }
}

/// A game against the engine, which thinks for one second per move.
fn play(human: Color) {
    let mut game = Game::new(Board::start());
    let mut searcher = Searcher::new(64);
    println!("Type moves like e2e4 or e7e8q. Type quit to stop.");
    loop {
        println!("\n{}", game.board);
        if let Some(outcome) = game.outcome() {
            println!("Game over: {outcome:?}");
            return;
        }
        if game.board.side() == human {
            print!("your move: ");
            std::io::stdout().flush().ok();
            let mut line = String::new();
            if !matches!(std::io::stdin().read_line(&mut line), Ok(1..)) || line.trim() == "quit" {
                return;
            }
            match game.board.parse_move(line.trim()) {
                Some(m) => game.play(m),
                None => println!("Not a legal move here."),
            }
        } else {
            let report = searcher.search(&game, Limits::move_time(Duration::from_secs(1)));
            let m = report.best.expect("the game is not over");
            println!("ELOquent plays {m} (depth {}, {})", report.depth, uci_score(report.score));
            game.play(m);
        }
    }
}
