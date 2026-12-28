//! Zobrist hashing: every feature of a position gets a random 64-bit number, and
//! a position's hash is the XOR of its features. Because XOR undoes itself, a
//! move updates the hash with a few operations instead of a full rescan.

/// Scrambles a counter into a random-looking number.
pub(crate) const fn splitmix(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct Keys {
    pub piece: [[[u64; 64]; 6]; 2],
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
    pub black_to_move: u64,
}

const fn build() -> Keys {
    const STEP: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut seed = 0x454C_4F71_7565_6E74u64; // "ELOquent"
    let mut keys = Keys {
        piece: [[[0; 64]; 6]; 2],
        castling: [0; 16],
        ep_file: [0; 8],
        black_to_move: 0,
    };
    let mut i = 0;
    while i < 2 * 6 * 64 {
        seed = seed.wrapping_add(STEP);
        keys.piece[i / 384][i / 64 % 6][i % 64] = splitmix(seed);
        i += 1;
    }
    i = 0;
    while i < 16 {
        seed = seed.wrapping_add(STEP);
        keys.castling[i] = splitmix(seed);
        i += 1;
    }
    i = 0;
    while i < 8 {
        seed = seed.wrapping_add(STEP);
        keys.ep_file[i] = splitmix(seed);
        i += 1;
    }
    keys.black_to_move = splitmix(seed.wrapping_add(STEP));
    keys
}

pub static KEYS: Keys = build();
