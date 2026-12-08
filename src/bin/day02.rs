//! Day 2: a nibble hash, `pshufb`, a shifted comparison, and a closed form.
//!
//! Part 1 telescopes. Moving from color p to color c covers c - p waypoints,
//! or 6 more when c <= p, so the total is the last color plus 6 for every
//! such wrap. Part 2 asks for the best order of the same instructions: all
//! but one of them can be made to wrap, which leaves a formula.

// h = (x ^ (x >> 1)) & 0xf maps r,o,y,g,b,v to B,8,5,4,3,D.
const INDEX_LUT: [u8; 16] = [
    0xff, 0xff, 0xff, 4, 3, 2, 0xff, 0xff, 1, 0xff, 0xff, 0, 0xff, 5, 0xff, 0xff,
];

fn color_index(byte: u8) -> u8 {
    let index = INDEX_LUT[usize::from((byte ^ (byte >> 1)) & 0x0f)];
    debug_assert_ne!(index, 0xff, "invalid color: {}", byte as char);
    index
}

fn program(input: &[u8]) -> &[u8] {
    let input = input.strip_suffix(b"\n").unwrap_or(input);
    input.strip_suffix(b"\r").unwrap_or(input)
}

/// What both parts need from one pass over the program.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tally {
    /// Instructions whose color is not past the color before them.
    wraps: u64,
    /// The lowest color index seen, less one, so that red wraps around to
    /// 255 and never wins: the lowest color that is not red.
    lowest: u8,
    /// The color the program ends on; red if it is empty.
    last: u8,
}

impl Tally {
    /// Before the first instruction: standing on the red waypoint.
    const START: Self = Self {
        wraps: 0,
        lowest: u8::MAX,
        last: 0,
    };

    fn scalar(mut self, program: &[u8]) -> Self {
        for &byte in program {
            let current = color_index(byte);
            self.wraps += u64::from(current <= self.last);
            self.lowest = self.lowest.min(current.wrapping_sub(1));
            self.last = current;
        }
        self
    }

    /// 32 instructions per step. Each one is compared with its predecessor
    /// by loading the same bytes again one position earlier, so a step does
    /// not depend on the step before it. Returns the tally and the rest.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn avx2(program: &[u8]) -> (Self, &[u8]) {
        use std::arch::x86_64::*;

        let Some((&first, _)) = program.split_first() else {
            return (Self::START, program);
        };
        // The first instruction has the red start as its predecessor.
        let mut tally = Self::START.scalar(&[first]);

        // SAFETY: INDEX_LUT is 16 bytes, exactly one 128-bit vector.
        let lut =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(INDEX_LUT.as_ptr().cast()) });
        let indices = |bytes: __m256i| {
            let hash = _mm256_xor_si256(bytes, _mm256_srli_epi16(bytes, 1));
            _mm256_shuffle_epi8(lut, _mm256_and_si256(hash, _mm256_set1_epi8(0x0f)))
        };
        let mut lowest = _mm256_set1_epi8(-1);
        let mut position = 1;
        // Windows of 33 bytes: the predecessors, then the same shifted by one.
        for window in program.windows(33).step_by(32) {
            // SAFETY: Both loads stay inside the 33-byte window.
            let (previous, current) = unsafe {
                (
                    indices(_mm256_loadu_si256(window.as_ptr().cast())),
                    indices(_mm256_loadu_si256(window[1..].as_ptr().cast())),
                )
            };
            let forward = _mm256_movemask_epi8(_mm256_cmpgt_epi8(current, previous)) as u32;
            tally.wraps += u64::from(forward.count_zeros());
            lowest = _mm256_min_epu8(lowest, _mm256_sub_epi8(current, _mm256_set1_epi8(1)));
            position += 32;
        }

        // SAFETY: A 256-bit vector is 32 bytes.
        let lowest: [u8; 32] = unsafe { std::mem::transmute(lowest) };
        tally.lowest = lowest.into_iter().fold(tally.lowest, u8::min);
        tally.last = color_index(program[position - 1]);
        (tally, &program[position..])
    }

    fn of(program: &[u8]) -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            // SAFETY: The required instruction sets were just detected.
            let (tally, rest) = unsafe { Self::avx2(program) };
            return tally.scalar(rest);
        }
        Self::START.scalar(program)
    }

    /// The index deltas telescope to last - initial, and initial is zero.
    fn part1(self) -> u64 {
        self.wraps * 6 + u64::from(self.last)
    }

    /// Reordered at will, n instructions cover at most 6 n. Reds wrap from
    /// the red start, and repeating a color wraps, but the first step to
    /// another color falls short of a full lap. Running the colors downhill
    /// after it makes every later step wrap, and ending on the lowest color c
    /// that is not red loses the least: 6 - c.
    fn part2(self, instructions: usize) -> u64 {
        let best = 6 * instructions as u64;
        match self.lowest {
            u8::MAX => best, // Nothing but red.
            lowest => best - (5 - u64::from(lowest)),
        }
    }
}

fn solve(input: &[u8]) -> (u64, u64) {
    let program = program(input);
    assert!(!program.is_empty(), "empty program");
    let tally = Tally::of(program);
    (tally.part1(), tally.part2(program.len()))
}

fn main() {
    let (part1, part2) = solve(&aoc2026::input(2));
    println!("{part1}");
    println!("{part2}");
}

#[cfg(test)]
mod tests {
    use super::{Tally, color_index, solve};

    #[test]
    fn examples() {
        let cases: &[(&[u8], u64)] = &[
            (b"obbvb", 16),
            (b"roygbv", 11),
            (b"vbgyor", 30),
            (b"vvvvvv", 35),
        ];
        for &(program, expected) in cases {
            assert_eq!(solve(program).0, expected);
        }
        assert_eq!(solve(b"obbvb\n").0, 16);
    }

    #[test]
    fn part2_examples() {
        let cases: &[(&[u8], u64)] = &[
            (b"rybryb", 32),
            (b"vrvbvg", 33),
            (b"groovyyoyo", 55),
            (b"roygbvroygbvroygbv", 103),
            (b"rrr", 18),
        ];
        for &(program, expected) in cases {
            assert_eq!(solve(program).1, expected);
        }
    }

    fn random_program(len: usize, colors: &[u8], state: &mut u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                colors[(*state % colors.len() as u64) as usize]
            })
            .collect()
    }

    /// Every length across several vector boundaries, random colors, and
    /// palettes that leave out red or the low colors. A periodic pattern
    /// would not do: it can hide a wrong predecessor at a boundary.
    #[test]
    fn vector_tally_matches_scalar() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for len in 0..300 {
            for colors in [&b"roygbv"[..], b"gbv", b"rv", b"r", b"yb"] {
                let program = random_program(len, colors, &mut state);
                assert_eq!(
                    Tally::of(&program),
                    Tally::START.scalar(&program),
                    "{}",
                    String::from_utf8_lossy(&program)
                );
            }
        }
    }

    /// Part 2 against every order of short programs.
    #[test]
    fn part2_matches_all_orders() {
        fn best(rest: &mut Vec<u8>, at: u8, so_far: u64) -> u64 {
            if rest.is_empty() {
                return so_far;
            }
            let mut most = 0;
            for i in 0..rest.len() {
                let color = rest.swap_remove(i);
                let index = color_index(color);
                let step = if index > at {
                    index - at
                } else {
                    index + 6 - at
                };
                most = most.max(best(rest, index, so_far + u64::from(step)));
                rest.push(color);
                let last = rest.len() - 1;
                rest.swap(i, last);
            }
            most
        }

        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        for len in 1..=7 {
            for colors in [&b"roygbv"[..], b"gbv", b"rv", b"r", b"yb", b"ro"] {
                for _ in 0..4 {
                    let program = random_program(len, colors, &mut state);
                    let expected = best(&mut program.clone(), 0, 0);
                    assert_eq!(
                        solve(&program).1,
                        expected,
                        "{}",
                        String::from_utf8_lossy(&program)
                    );
                }
            }
        }
    }

    #[test]
    fn color_mapping() {
        assert_eq!((*b"roygbv").map(color_index), [0, 1, 2, 3, 4, 5]);
    }
}
