//! Day 4: conflict lags, a sieve in a table, and bitsets for the long barcode.
//!
//! A period p fits a damaged barcode when no two known, different colors sit
//! a multiple of p apart. So the set of conflict lags decides everything: for
//! a barcode of at most eight colors it is seven bits and the answer is a
//! table lookup; for all barcodes joined it is tested lag by lag on bitsets.

// Bit d - 1 of each entry is set when p divides distance d (1..=7).
const MULTIPLES: [u8; 9] = [0, 0x7f, 0x2a, 0x24, 0x08, 0x10, 0x20, 0x40, 0];

const fn make_lut() -> [[u8; 128]; 9] {
    let mut lut = [[0_u8; 128]; 9];
    let mut len = 0;
    while len <= 8 {
        let mut conflicts = 0;
        while conflicts < 128 {
            let mut period = 1;
            while period <= len {
                if conflicts & MULTIPLES[period] == 0 {
                    lut[len][conflicts as usize] = period as u8;
                    break;
                }
                period += 1;
            }
            conflicts += 1;
        }
        len += 1;
    }
    lut
}

const LUT: [[u8; 128]; 9] = make_lut();

const LOW_BITS: u64 = 0x0101_0101_0101_0101;
const NEWLINES: u64 = LOW_BITS * b'\n' as u64;
/// Bit 6 is set in every color letter and clear in `?` and in a newline.
const KNOWN: u64 = LOW_BITS * 0x40;
/// Bits 2..=4 of the ASCII code already tell the six colors apart:
/// r, o, y, g, b, v read 100, 011, 110, 001, 000, 101.
const CODE: u64 = LOW_BITS * 0x1c;

/// Conflict lags of a barcode of at most eight colors packed into a word,
/// lowest byte first, zero beyond its end. Bit d - 1 is set when two known,
/// different colors sit d apart.
fn conflict_lags(barcode: u64) -> usize {
    let mut lags = 0;
    for d in 1..8 {
        let other = barcode >> (8 * d);
        // Adding 0x3c carries a nonzero code difference into bit 6.
        let differ = ((barcode ^ other) & CODE) + LOW_BITS * 0x3c;
        lags |= usize::from(barcode & other & differ & KNOWN != 0) << (d - 1);
    }
    lags
}

/// The same with all eight lags in one vector, lag d in lane d.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn conflict_lags_avx512(barcode: u64) -> usize {
    use std::arch::x86_64::*;

    let here = _mm512_set1_epi64(barcode as i64);
    let other = _mm512_srlv_epi64(here, _mm512_set_epi64(56, 48, 40, 32, 24, 16, 8, 0));
    let differ = _mm512_add_epi64(
        _mm512_and_si512(
            _mm512_xor_si512(here, other),
            _mm512_set1_epi64(CODE as i64),
        ),
        _mm512_set1_epi64((LOW_BITS * 0x3c) as i64),
    );
    let both = _mm512_and_si512(
        _mm512_and_si512(here, other),
        _mm512_set1_epi64(KNOWN as i64),
    );
    usize::from(_mm512_test_epi64_mask(both, differ) >> 1)
}

/// The eight low bits of the bytes of `word`, shifted down by `bit` first.
fn gather(word: u64, bit: u32) -> u64 {
    ((word >> bit) & LOW_BITS).wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// All barcodes joined end to end, as four bitsets indexed by position: the
/// known mask and the three code bits. Zero words follow the last bit.
struct Joined {
    len: usize,
    planes: [Vec<u64>; 4],
}

impl Joined {
    /// Whether two known, different colors sit `lag` apart anywhere.
    fn conflict(&self, lag: usize) -> bool {
        let (skip, shift) = (lag / 64, lag % 64);
        let [known, code @ ..] = &self.planes;
        (0..(self.len - lag).div_ceil(64)).any(|i| {
            let shifted = |plane: &[u64]| {
                // The double shift keeps a shift of zero well defined.
                plane[i + skip] >> shift | plane[i + skip + 1] << 1 << (63 - shift)
            };
            let differ = code
                .iter()
                .fold(0, |differ, plane| differ | (plane[i] ^ shifted(plane)));
            known[i] & shifted(known) & differ != 0
        })
    }

    /// Zero for an empty input. A period fits when no multiple of it is a
    /// conflict lag; a wrong one almost always fails at its first multiple.
    fn min_period(&self) -> usize {
        (1..=self.len)
            .find(|&period| {
                (period..self.len)
                    .step_by(period)
                    .all(|lag| !self.conflict(lag))
            })
            .unwrap_or(0)
    }
}

/// Builds `Joined` a few bits at a time, with the word being filled held in
/// registers instead of read back from memory for every barcode.
struct Writer {
    planes: [Vec<u64>; 4],
    filling: [u64; 4],
    index: usize,
    offset: usize,
}

impl Writer {
    fn new(capacity: usize) -> Self {
        let words = capacity / 64 + 3;
        Self {
            planes: std::array::from_fn(|_| vec![0; words]),
            filling: [0; 4],
            index: 0,
            offset: 0,
        }
    }

    /// Appends a barcode of `len <= 8` colors packed into a word.
    fn push(&mut self, barcode: u64, len: usize) {
        let bits = [6, 2, 3, 4].map(|bit| gather(barcode, bit));
        for (filling, bits) in self.filling.iter_mut().zip(bits) {
            *filling |= bits << self.offset;
        }
        self.offset += len;
        if self.offset >= 64 {
            self.offset -= 64;
            for ((plane, filling), bits) in self.planes.iter_mut().zip(&mut self.filling).zip(bits)
            {
                plane[self.index] = *filling;
                // What did not fit: the top `offset` of the `len` new bits.
                *filling = bits >> (len - self.offset);
            }
            self.index += 1;
        }
    }

    fn finish(mut self) -> Joined {
        for (plane, filling) in self.planes.iter_mut().zip(self.filling) {
            plane[self.index] = filling;
        }
        Joined {
            len: 64 * self.index + self.offset,
            planes: self.planes,
        }
    }
}

/// Bit i is set when byte i of the block is a newline.
fn newlines(block: &[u8; 64]) -> u64 {
    let low7 = LOW_BITS * 0x7f;
    let mut mask = 0;
    for (index, &bytes) in block.as_chunks::<8>().0.iter().enumerate() {
        let word = u64::from_le_bytes(bytes) ^ NEWLINES;
        // Exact zero-byte test, leaving bit 7 of every newline byte.
        let ends = !(((word & low7) + low7) | word | low7);
        mask |= gather(ends, 7) << (8 * index);
    }
    mask
}

/// One pass over the lines: sums the per-line periods for part 1 and joins
/// the barcodes for part 2. Newlines are found 64 bytes at a time, so the
/// position of a line never waits on the previous line's contents. `lags` is
/// the conflict kernel to use.
#[inline(always)]
fn sweep(input: &[u8], lags: impl Fn(u64) -> usize) -> (usize, Joined) {
    let mut total = 0;
    let mut writer = Writer::new(input.len());
    let mut line = |start: usize, end: usize| {
        let len = end - start;
        if len == 0 {
            return;
        }
        if len > 8 {
            // Too long for the table: search it the way part 2 is searched.
            let mut own = Writer::new(len);
            for piece in input[start..end].chunks(8) {
                let mut bytes = [0; 8];
                bytes[..piece.len()].copy_from_slice(piece);
                own.push(u64::from_le_bytes(bytes), piece.len());
                writer.push(u64::from_le_bytes(bytes), piece.len());
            }
            total += own.finish().min_period();
            return;
        }
        let barcode = match input[start..].first_chunk::<8>() {
            Some(&bytes) => u64::from_le_bytes(bytes),
            None => {
                let mut bytes = [0; 8];
                bytes[..len].copy_from_slice(&input[start..end]);
                u64::from_le_bytes(bytes)
            }
        };
        // Drop the newline and whatever follows it.
        let barcode = barcode & (!0 >> (64 - 8 * len));
        total += usize::from(LUT[len][lags(barcode)]);
        writer.push(barcode, len);
    };

    let mut start = 0;
    let (chunks, tail) = input.as_chunks::<64>();
    let mut last = [0; 64];
    last[..tail.len()].copy_from_slice(tail);
    for (index, chunk) in chunks.iter().chain(std::iter::once(&last)).enumerate() {
        let mut ends = newlines(chunk);
        while ends != 0 {
            let end = 64 * index + ends.trailing_zeros() as usize;
            ends &= ends - 1;
            line(start, end);
            start = end + 1;
        }
    }
    if start < input.len() {
        line(start, input.len());
    }
    (total, writer.finish())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sweep_avx512(input: &[u8]) -> (usize, Joined) {
    sweep(input, |barcode| conflict_lags_avx512(barcode))
}

fn solve(input: &[u8]) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        // SAFETY: The required instruction set was just detected.
        let (total, joined) = unsafe { sweep_avx512(input) };
        return (total, joined.min_period());
    }
    let (total, joined) = sweep(input, conflict_lags);
    (total, joined.min_period())
}

fn main() {
    let (part1, part2) = solve(&aoc2026::input(4));
    println!("{part1}");
    println!("{part2}");
}

// The first solutions, kept as independent test oracles: conflict lags and a
// direct search byte by byte, and every lag at once by bigint convolution.

#[cfg(test)]
fn color_bit(byte: u8) -> u8 {
    match byte {
        b'r' => 1,
        b'o' => 2,
        b'y' => 4,
        b'g' => 8,
        b'b' => 16,
        b'v' => 32,
        b'?' => 0,
        _ => unreachable!(),
    }
}

/// Distances 1..=7 become seven bits. One-hot colors make a different-color
/// test just an AND, provided both positions are known.
#[cfg(test)]
fn conflict_mask(barcode: &[u8]) -> u8 {
    debug_assert!((2..=8).contains(&barcode.len()));
    let mut colors = [0_u8; 8];
    for (index, &byte) in barcode.iter().enumerate() {
        colors[index] = color_bit(byte);
    }

    let mut distances = 0_u8;
    for distance in 1..barcode.len() {
        let mut conflict = false;
        for index in 0..barcode.len() - distance {
            let left = colors[index];
            let right = colors[index + distance];
            conflict |= left != 0 && right != 0 && left & right == 0;
        }
        distances |= u8::from(conflict) << (distance - 1);
    }
    distances
}

#[cfg(test)]
fn lut_period(barcode: &[u8]) -> usize {
    usize::from(LUT[barcode.len()][usize::from(conflict_mask(barcode))])
}

#[cfg(test)]
fn compatible(barcode: &[u8], period: usize) -> bool {
    (0..period).all(|start| {
        let mut seen = 0_u8;
        for &byte in barcode[start..].iter().step_by(period) {
            let color = color_bit(byte);
            if color != 0 {
                if seen != 0 && seen != color {
                    return false;
                }
                seen = color;
            }
        }
        true
    })
}

#[cfg(test)]
fn min_period(barcode: &[u8]) -> usize {
    (1..=barcode.len())
        .find(|&period| compatible(barcode, period))
        .expect("the full barcode length is always compatible")
}

/// Computes every autocorrelation lag with one integer multiplication. Sixteen
/// bits per coefficient leave enough headroom for all inputs shorter than 2^16.
#[cfg(test)]
fn autocorrelation(barcode: &[u8], color: Option<u8>) -> num_bigint::BigUint {
    let n = barcode.len();
    let mut forward = vec![0_u8; 2 * n];
    let mut reverse = vec![0_u8; 2 * n];

    for (index, &byte) in barcode.iter().enumerate() {
        let bit = color_bit(byte);
        let selected = color.map_or(bit != 0, |wanted| bit == wanted);
        if selected {
            forward[2 * index] = 1;
            reverse[2 * (n - 1 - index)] = 1;
        }
    }

    let forward = num_bigint::BigUint::from_bytes_le(&forward);
    let reverse = num_bigint::BigUint::from_bytes_le(&reverse);
    forward * reverse
}

#[cfg(test)]
fn coefficient(bytes: &[u8], index: usize) -> u16 {
    let low = bytes.get(2 * index).copied().unwrap_or(0);
    let high = bytes.get(2 * index + 1).copied().unwrap_or(0);
    u16::from_le_bytes([low, high])
}

#[cfg(test)]
fn min_period_kronecker(barcode: &[u8]) -> usize {
    assert!(!barcode.is_empty() && barcode.len() < 65_536);
    let mut same_color = num_bigint::BigUint::default();
    for color in [1, 2, 4, 8, 16, 32] {
        same_color += autocorrelation(barcode, Some(color));
    }

    // Packed subtraction is safe: every 16-bit field of the known-color
    // product is at least the corresponding sum over individual colors.
    let conflicts = autocorrelation(barcode, None) - same_color;
    let bytes = conflicts.to_bytes_le();
    let n = barcode.len();

    (1..=n)
        .find(|&period| {
            let mut distance = period;
            while distance < n {
                if coefficient(&bytes, n - 1 + distance) != 0 {
                    return false;
                }
                distance += period;
            }
            true
        })
        .expect("the full barcode length is always compatible")
}

#[cfg(test)]
mod tests {
    use super::{conflict_lags, lut_period, min_period, min_period_kronecker, solve, sweep};

    fn part1(input: &[u8]) -> usize {
        solve(input).0
    }

    fn part2(input: &[u8]) -> usize {
        solve(input).1
    }

    /// Random lists, some periodic underneath and some not, with barcodes up
    /// to twelve colors and every share of wildcards. Checks the dispatched
    /// kernel and the portable one against the byte-by-byte search, and the
    /// joined barcode against the convolution as well.
    #[test]
    fn random_lists_match_oracles() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..2000 {
            let lines = 1 + next() % if case % 7 == 0 { 400 } else { 40 };
            let longest = if case % 11 == 0 { 12 } else { 8 };
            let wild = next() % 13;
            let period = 1 + next() % 9;
            let mut input = Vec::new();
            let mut position = 0;
            for _ in 0..lines {
                for _ in 0..1 + next() % longest {
                    position += 1;
                    let color = if case % 3 == 0 {
                        b"roygbv"[(position % period) as usize % 6]
                    } else {
                        b"roygbv"[(next() % 6) as usize]
                    };
                    input.push(if next() % 12 < wild { b'?' } else { color });
                }
                input.push(b'\n');
            }
            if case % 5 == 0 {
                input.pop(); // No newline after the last barcode.
            }

            let joined: Vec<u8> = input.iter().copied().filter(|&b| b != b'\n').collect();
            let expected = (
                input.split(|&b| b == b'\n').map(min_period_or_zero).sum(),
                min_period(&joined),
            );
            let text = String::from_utf8_lossy(&input);
            assert_eq!(solve(&input), expected, "{text}");
            let (total, portable) = sweep(&input, conflict_lags);
            assert_eq!((total, portable.min_period()), expected, "portable: {text}");
            assert_eq!(min_period_kronecker(&joined), expected.1, "{text}");
        }
    }

    fn min_period_or_zero(barcode: &[u8]) -> usize {
        if barcode.is_empty() {
            0
        } else {
            min_period(barcode)
        }
    }

    #[test]
    fn empty_lines_and_inputs() {
        assert_eq!(solve(b""), (0, 0));
        assert_eq!(solve(b"\n\nrg\n\n"), (2, 2));
        assert_eq!(solve(b"rgbrgbrgbr"), (3, 3));
    }

    #[test]
    fn part1_example() {
        assert_eq!(
            part1(b"rgbrgbrgbr\n?rv\no??v???y\n??bg?v??\n??b?????\n???\n"),
            16
        );
    }

    #[test]
    fn part2_example() {
        let input = b"rro??\n?g\n?g???\n??r?????\n??g?\n??\nyy?v?o\n???v\nb?g??\n?y??v?or\n????r?o\n??\n?????\n?r??v?r\n";
        assert_eq!(part2(input), 16);
    }

    #[test]
    fn kronecker_matches_generic_solver() {
        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        for len in 1..=64 {
            for _ in 0..20 {
                let barcode: Vec<u8> = (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        b"roygbv?"[(state % 7) as usize]
                    })
                    .collect();
                assert_eq!(
                    min_period_kronecker(&barcode),
                    min_period(&barcode),
                    "{barcode:?}"
                );
            }
        }
    }

    #[test]
    fn lut_matches_generic_solver() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for len in 2..=8 {
            for _ in 0..500 {
                let barcode: Vec<u8> = (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        b"roygbv?"[(state % 7) as usize]
                    })
                    .collect();
                assert_eq!(lut_period(&barcode), min_period(&barcode), "{barcode:?}");
            }
        }
    }
}
