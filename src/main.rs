use std::time::Instant;

use eloquent::board::START_FEN;
use eloquent::perft::divide;
use eloquent::{uci, Board};

const USAGE: &str = "usage: eloquent                      (UCI mode, for chess programs)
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

/// Accepts a FEN as one quoted argument or several; none means the start position.
fn board_from(args: &[String]) -> Result<Board, String> {
    if args.is_empty() {
        Board::from_fen(START_FEN)
    } else {
        Board::from_fen(&args.join(" "))
    }
}
