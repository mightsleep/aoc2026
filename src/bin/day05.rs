//! Day 5: a search over BCD displays, with digit buttons as bit patterns.

/// States are four-digit displays in BCD, one nibble per digit, so a display
/// is also its own index into a 65536-bit set. Digit buttons then work on the
/// index, or on the whole set at once, and only the arithmetic ones need the
/// binary value.
const SET_WORDS: usize = 1 << 10;
type Set = [u64; SET_WORDS];
/// Words that can hold a valid display, 0x0000..=0x9999.
const LIVE_WORDS: usize = 0x9999 / 64 + 1;
/// Where a press that overflows the display is sent: not a valid BCD code,
/// so it sits past `LIVE_WORDS` and is never looked at.
const NOWHERE: u32 = 0xffff;

const fn make_bcd() -> [u16; 10_000] {
    let mut table = [0; 10_000];
    let mut value = 0;
    while value < 10_000 {
        let (d3, d2, d1, d0) = (value / 1000, value / 100 % 10, value / 10 % 10, value % 10);
        table[value] = (d3 << 12 | d2 << 8 | d1 << 4 | d0) as u16;
        value += 1;
    }
    table
}

static BCD: [u16; 10_000] = make_bcd();

fn bcd_or_nowhere(value: u32) -> u32 {
    BCD.get(value as usize)
        .map_or(NOWHERE, |&bcd| u32::from(bcd))
}

fn binary(bcd: u32) -> u32 {
    (bcd >> 12) * 1000 + (bcd >> 8 & 15) * 100 + (bcd >> 4 & 15) * 10 + (bcd & 15)
}

/// The displays found in the last round: as a set, and as a list of BCD
/// codes next to their binary values.
struct Frontier {
    set: Box<Set>,
    bcd: Vec<u16>,
    bin: Vec<u16>,
}

/// A button with everything that depends only on its label worked out.
#[derive(Clone, Copy)]
enum Press {
    /// Shift the digits up and put the new ones in.
    Append {
        shift: u32,
        digits: u32,
    },
    Multiply(u32),
    /// `floor(2^32 / d) + 1`: for x < 10^4, `x * this >> 32` is `x / d`.
    Divide(u64),
    Replace {
        from: usize,
        to: usize,
    },
    Octal,
    Backspace,
    /// A press that can never fit, such as appending five digits.
    Never,
}

impl Press {
    fn parse(token: &str) -> Self {
        match token {
            "[oct]" => return Self::Octal,
            "[bksp]" => return Self::Backspace,
            _ => {}
        }
        let label = &token[1..token.len() - 1];
        if let Some(value) = label.strip_prefix('*') {
            return Self::Multiply(value.parse().unwrap());
        }
        if let Some(value) = label.strip_prefix('/') {
            let divisor: u64 = value.parse().unwrap();
            assert!(divisor != 0, "division by zero");
            return Self::Divide((1 << 32) / divisor + 1);
        }
        if let Some((from, to)) = label.split_once("->") {
            let (from, to): (usize, usize) = (from.parse().unwrap(), to.parse().unwrap());
            assert!(
                from <= 9 && to <= 9,
                "BCD replacement needs one-digit values"
            );
            return Self::Replace { from, to };
        }
        match label.parse::<usize>().ok().and_then(|value| BCD.get(value)) {
            Some(&digits) => {
                let len = (digits | 1).ilog2() / 4 + 1;
                Self::Append {
                    shift: 4 * len,
                    digits: u32::from(digits),
                }
            }
            None => Self::Never,
        }
    }

    /// Presses the button on every display of the frontier and marks the
    /// results in `reached`. One call is one button, so the match is decided
    /// once, outside the loops.
    fn press_all(self, frontier: &Frontier, reached: &mut Set) {
        let mut mark = |next: u32| reached[next as usize >> 6] |= 1 << (next & 63);
        match self {
            Self::Append { shift, digits } => {
                for &x in &frontier.bcd {
                    let x = u32::from(x);
                    // Fits when the digits shifted out at the top are all zero.
                    mark(if x >> (16 - shift) == 0 {
                        x << shift | digits
                    } else {
                        NOWHERE
                    });
                }
            }
            Self::Multiply(factor) => {
                for &x in &frontier.bin {
                    mark(bcd_or_nowhere(u32::from(x).saturating_mul(factor)));
                }
            }
            Self::Divide(reciprocal) => {
                for &x in &frontier.bin {
                    mark(u32::from(BCD[((u64::from(x) * reciprocal) >> 32) as usize]));
                }
            }
            Self::Replace { from, to } => replace(&frontier.set, from, to, reached),
            Self::Octal => {
                for &x in &frontier.bin {
                    let x = u32::from(x);
                    // Three bits per octal digit become one nibble each: pdep
                    // by 0x7777, spelled out.
                    let octal = x & 7 | (x & 0o70) << 1 | (x & 0o700) << 2 | (x & 0o7000) << 3;
                    mark(if x < 0o10000 { octal } else { NOWHERE });
                }
            }
            Self::Backspace => {
                for &x in &frontier.bcd {
                    mark(u32::from(x) >> 4);
                }
            }
            Self::Never => {}
        }
    }
}

/// Replaces a digit in every display of `set` at once and ORs the result
/// into `reached`. In a set indexed by BCD code, "digit k is `from`" is a
/// regular pattern of bits, and changing that digit moves the pattern:
///
///   digit 0   one bit in every 16     shifted inside its word
///   digit 1   one 16-bit lane in 16   moved between four neighboring words
///   digit 2   one 4-word block in 16  moved inside a 64-word group
///   digit 3   one 64-word group       moved whole
///
/// Leading zeros are not digits, so when `from` is 0 the higher positions
/// skip the displays too short to have that digit; a lone 0 still counts.
fn replace(set: &Set, from: usize, to: usize, reached: &mut Set) {
    const LANES: u64 = 0x0001_0001_0001_0001;
    // Ten groups cover every valid display; the rest of the set is empty.
    const GROUPS: usize = 10;
    let mut moved = [0_u64; 64 * GROUPS];
    moved.copy_from_slice(&set[..64 * GROUPS]);
    // A display has a zero at digit k >= 1 only if a higher digit follows.
    let first = usize::from(from == 0);

    for word in &mut moved {
        let hit = *word & LANES << from;
        *word = *word & !hit | hit >> from << to;
    }
    for quad in moved.as_chunks_mut::<4>().0.iter_mut().skip(first) {
        let lane = quad[from / 4] & 0xffff << (16 * (from % 4));
        quad[from / 4] ^= lane;
        quad[to / 4] |= lane >> (16 * (from % 4)) << (16 * (to % 4));
    }
    for group in moved.as_chunks_mut::<64>().0.iter_mut().skip(first) {
        for k in 0..4 {
            let block = std::mem::take(&mut group[4 * from + k]);
            group[4 * to + k] |= block;
        }
    }
    if from != 0 {
        for k in 0..64 {
            let word = std::mem::take(&mut moved[64 * from + k]);
            moved[64 * to + k] |= word;
        }
    }

    for (reached, moved) in reached.iter_mut().zip(moved) {
        *reached |= moved;
    }
}

/// Decimal value of the BCD index whose bits above the low six are `word`.
fn word_base(word: usize) -> u32 {
    binary((word as u32) >> 2 << 8) + 40 * (word as u32 & 3)
}

/// Sum of the displays in the set, without visiting them one by one: every
/// bit of a BCD index has a fixed decimal weight. Six of them fall inside a
/// word and are counted through masks; the rest are the same for a whole word.
fn sum(set: &Set) -> u64 {
    const MASKS: [(u64, u64); 6] = [
        (0xaaaa_aaaa_aaaa_aaaa, 1),
        (0xcccc_cccc_cccc_cccc, 2),
        (0xf0f0_f0f0_f0f0_f0f0, 4),
        (0xff00_ff00_ff00_ff00, 8),
        (0xffff_0000_ffff_0000, 10),
        (0xffff_ffff_0000_0000, 20),
    ];
    set[..LIVE_WORDS]
        .iter()
        .enumerate()
        .map(|(index, &word)| {
            let inside: u64 = MASKS
                .iter()
                .map(|&(mask, weight)| weight * u64::from((word & mask).count_ones()))
                .sum();
            u64::from(word_base(index)) * u64::from(word.count_ones()) + inside
        })
        .sum()
}

fn solve(input: &[u8]) -> (u64, u64) {
    let presses: Vec<_> = std::str::from_utf8(input)
        .unwrap()
        .split_ascii_whitespace()
        .map(Press::parse)
        .collect();

    let mut seen: Box<Set> = Box::new([0; SET_WORDS]);
    let mut reached: Box<Set> = Box::new([0; SET_WORDS]);
    let mut frontier = Frontier {
        set: Box::new([0; SET_WORDS]),
        bcd: vec![0],
        bin: vec![0],
    };
    seen[0] = 1;
    frontier.set[0] = 1;
    let mut within_three = None;

    for round in 1.. {
        for &press in &presses {
            press.press_all(&frontier, &mut reached);
        }

        frontier.bcd.clear();
        frontier.bin.clear();
        for index in 0..LIVE_WORDS {
            let mut new = std::mem::take(&mut reached[index]) & !seen[index];
            seen[index] |= new;
            frontier.set[index] = new;
            let (code, value) = (64 * index as u32, word_base(index));
            while new != 0 {
                let bit = new.trailing_zeros();
                new &= new - 1;
                frontier.bcd.push((code + bit) as u16);
                // The low six bits are a digit and a partial tens digit.
                frontier
                    .bin
                    .push((value + (bit & 15) + 10 * (bit >> 4)) as u16);
            }
        }

        let finished = frontier.bcd.is_empty();
        if round == 3 || (finished && within_three.is_none()) {
            within_three = Some(sum(&seen));
        }
        if finished {
            return (within_three.unwrap(), sum(&seen));
        }
    }
    unreachable!()
}

fn main() {
    let (part1, part2) = solve(&aoc2026::input(5));
    println!("{part1}");
    println!("{part2}");
}

// The first solution, kept as an independent test oracle: a queue over binary
// values, converting to BCD and back inside the digit buttons.

#[cfg(test)]
const VALUES: usize = 10_000;
#[cfg(test)]
const WORDS: usize = VALUES.div_ceil(64);

#[cfg(test)]
struct Bits([u64; WORDS]);

#[cfg(test)]
impl Bits {
    fn new() -> Self {
        Self([0; WORDS])
    }

    fn contains(&self, value: usize) -> bool {
        self.0[value / 64] & (1_u64 << (value % 64)) != 0
    }

    fn insert(&mut self, value: usize) {
        self.0[value / 64] |= 1_u64 << (value % 64);
    }

    /// Sum set-bit indices without iterating over individual set bits.
    fn sum(&self) -> u64 {
        const MASKS: [u64; 6] = [
            0xaaaa_aaaa_aaaa_aaaa,
            0xcccc_cccc_cccc_cccc,
            0xf0f0_f0f0_f0f0_f0f0,
            0xff00_ff00_ff00_ff00,
            0xffff_0000_ffff_0000,
            0xffff_ffff_0000_0000,
        ];

        self.0
            .iter()
            .enumerate()
            .map(|(index, &word)| {
                let mut sum = (index * 64) as u64 * u64::from(word.count_ones());
                for (bit, mask) in MASKS.into_iter().enumerate() {
                    sum += (1_u64 << bit) * u64::from((word & mask).count_ones());
                }
                sum
            })
            .sum()
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum Button {
    Append(u32),
    Multiply(u32),
    Divide(u32),
    Replace(u8, u8),
    Octal,
    Backspace,
}

#[cfg(test)]
fn decimal_len(mut value: u32) -> u32 {
    let mut length = 1;
    while value >= 10 {
        value /= 10;
        length += 1;
    }
    length
}

#[cfg(test)]
fn to_bcd(mut value: u32) -> u64 {
    let mut bcd = 0;
    let mut shift = 0;
    while value != 0 {
        bcd |= u64::from(value % 10) << shift;
        value /= 10;
        shift += 4;
    }
    bcd
}

#[cfg(test)]
fn from_bcd(mut bcd: u64) -> u32 {
    let mut value = 0;
    let mut place = 1_u32;
    while bcd != 0 {
        value += (bcd & 0xf) as u32 * place;
        place *= 10;
        bcd >>= 4;
    }
    value
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn pdep_octal(value: u32) -> u64 {
    std::arch::x86_64::_pdep_u64(u64::from(value), 0x7777_7777_7777_7777)
}

#[cfg(test)]
fn octal_bcd(value: u32) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        // SAFETY: BMI2 was detected at runtime.
        return unsafe { pdep_octal(value) };
    }

    let mut bcd = 0;
    for index in 0..11 {
        bcd |= u64::from((value >> (3 * index)) & 7) << (4 * index);
    }
    bcd
}

#[cfg(test)]
impl Button {
    fn parse(token: &str) -> Self {
        match token {
            "[oct]" => return Self::Octal,
            "[bksp]" => return Self::Backspace,
            _ => {}
        }
        let label = &token[1..token.len() - 1];
        if let Some(value) = label.strip_prefix('*') {
            return Self::Multiply(value.parse().unwrap());
        }
        if let Some(value) = label.strip_prefix('/') {
            return Self::Divide(value.parse().unwrap());
        }
        if let Some((from, to)) = label.split_once("->") {
            let from = from.parse::<u8>().unwrap();
            let to = to.parse::<u8>().unwrap();
            assert!(
                from <= 9 && to <= 9,
                "BCD replacement needs one-digit values"
            );
            return Self::Replace(from, to);
        }
        Self::Append(label.parse().unwrap())
    }

    fn apply(self, value: u32) -> u32 {
        match self {
            Self::Append(suffix) => value * 10_u32.pow(decimal_len(suffix)) + suffix,
            Self::Multiply(factor) => value * factor,
            Self::Divide(divisor) => value / divisor,
            Self::Replace(from, to) => {
                let mut bcd = to_bcd(value);
                // Zero-nibble detection on bcd ^ splat(from). Padding is set
                // to 0xf so unused leading nibbles cannot produce false hits.
                let digits = (1_u64 << (4 * decimal_len(value))) - 1;
                let x = ((bcd ^ (0x1111_1111_1111_1111 * u64::from(from))) & digits) | !digits;
                let hit = !(((x & 0x7777_7777_7777_7777) + 0x7777_7777_7777_7777) | x)
                    & 0x8888_8888_8888_8888;
                bcd ^= (hit >> 3) * u64::from(from ^ to);
                from_bcd(bcd)
            }
            Self::Octal => from_bcd(octal_bcd(value)),
            Self::Backspace => value / 10,
        }
    }
}

#[cfg(test)]
fn solve_by_value(input: &[u8]) -> (u64, u64) {
    let buttons: Vec<_> = std::str::from_utf8(input)
        .unwrap()
        .split_ascii_whitespace()
        .map(Button::parse)
        .collect();

    let mut seen = Bits::new();
    let mut within_three = Bits::new();
    let mut depth = [0_u16; VALUES];
    let mut queue = Vec::with_capacity(VALUES);
    let mut head = 0;

    seen.insert(0);
    within_three.insert(0);
    queue.push(0_u16);

    while head < queue.len() {
        let value = usize::from(queue[head]);
        head += 1;
        let next_depth = depth[value] + 1;

        for &button in &buttons {
            let next = button.apply(value as u32);
            // On the real input, three presses stay below 10,000, so this cap
            // is valid for both parts. In part 2 an overflow is a no-op anyway.
            if next >= VALUES as u32 || seen.contains(next as usize) {
                continue;
            }

            let next = next as usize;
            seen.insert(next);
            depth[next] = next_depth;
            queue.push(next as u16);
            if next_depth <= 3 {
                within_three.insert(next);
            }
        }
    }

    (within_three.sum(), seen.sum())
}

#[cfg(test)]
mod tests {
    use super::{Button, solve, solve_by_value};

    /// Random button sets against the search over binary values. Both share
    /// the four-digit display, so part 1 is compared like with like.
    #[test]
    fn random_buttons_match_oracle() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..3000 {
            let mut input = String::new();
            for _ in 0..1 + next() % 7 {
                input += &match next() % 9 {
                    0 | 1 => format!("[{}] ", next() % 10),
                    2 => format!(
                        "[{}] ",
                        next() % [100, 1000, 100_000][(next() % 3) as usize]
                    ),
                    3 => format!("[*{}] ", next() % 13),
                    4 => format!("[/{}] ", 1 + next() % 12),
                    5 | 6 => format!("[{}->{}] ", next() % 10, next() % 10),
                    7 => "[oct] ".to_string(),
                    _ => "[bksp] ".to_string(),
                };
            }
            assert_eq!(
                solve(input.as_bytes()),
                solve_by_value(input.as_bytes()),
                "{input}"
            );
        }
    }

    /// The reciprocal used for `[/A]` is exact on every display.
    #[test]
    fn reciprocal_division_is_exact() {
        for divisor in (1..=20_000_u64).chain([65_535, 65_536, 1 << 20, u64::from(u32::MAX)]) {
            let reciprocal = (1 << 32) / divisor + 1;
            for value in 0..10_000_u64 {
                assert_eq!(
                    (value * reciprocal) >> 32,
                    value / divisor,
                    "{value} / {divisor}"
                );
            }
        }
    }

    #[test]
    fn examples() {
        assert_eq!(
            solve(b"[9] [*9] [/2] [1->9] [oct] [bksp]\n"),
            (4268, 35_332_647)
        );
    }

    #[test]
    fn digit_operations() {
        assert_eq!(Button::Append(3).apply(0), 3);
        assert_eq!(Button::Append(11).apply(0), 11);
        assert_eq!(Button::Backspace.apply(26), 2);
        assert_eq!(Button::Backspace.apply(0), 0);
        assert_eq!(Button::Octal.apply(123), 173);
        assert_eq!(Button::Octal.apply(173), 255);
        assert_eq!(Button::Replace(0, 8).apply(0), 8);
        assert_eq!(Button::Replace(1, 0).apply(101), 0);
        assert_eq!(Button::Replace(1, 0).apply(112), 2);
        assert_eq!(Button::Replace(0, 8).apply(101), 181);
    }

    #[test]
    fn swar_replacement_matches_naive_digits() {
        fn reference(mut value: u32, from: u32, to: u32) -> u32 {
            let mut result = 0;
            let mut place = 1;
            loop {
                let digit = value % 10;
                result += if digit == from { to } else { digit } * place;
                if value < 10 {
                    return result;
                }
                value /= 10;
                place *= 10;
            }
        }

        for value in 0..10_000 {
            for from in 0..=9 {
                for to in 0..=9 {
                    assert_eq!(
                        Button::Replace(from, to).apply(value),
                        reference(value, u32::from(from), u32::from(to)),
                        "value={value}, from={from}, to={to}"
                    );
                }
            }
        }
    }
}
