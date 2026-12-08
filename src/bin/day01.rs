//! Day 1: one-hot bit-sliced counters and a popcount-gated binary descent.

const WORDS: usize = 16; // 1024 bits, enough for every three-digit ID.
type Mask = [u64; WORDS];

/// Counters go up to 2^LEVELS - 1.
const LEVELS: usize = 8;
/// The counters of 64 IDs, stored vertically: bit i of `slice[j]` is bit j of
/// the count of the i-th ID. All levels of one ID share a cache line.
type Slice = [u64; LEVELS];

/// One ID per `DDD\n` record.
fn parse(input: &[u8]) -> Vec<u32> {
    let (records, remainder) = input.as_chunks::<4>();
    assert!(remainder.is_empty(), "expected DDD\\n records");
    let mut ids = Vec::with_capacity(records.len());
    let mut rest = records;

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: The required instruction set was just detected.
        rest = unsafe { parse_avx2(records, &mut ids) };
    }

    ids.extend(rest.iter().map(|record| {
        debug_assert_eq!(record[3], b'\n');
        u32::from(record[0] - b'0') * 100
            + u32::from(record[1] - b'0') * 10
            + u32::from(record[2] - b'0')
    }));
    ids
}

/// Eight records per vector: `vpmaddubsw` weighs the bytes 100, 10, 1, 0 and
/// adds them in pairs, `vpmaddwd` adds the pairs. Returns the records left.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn parse_avx2<'a>(records: &'a [[u8; 4]], ids: &mut Vec<u32>) -> &'a [[u8; 4]] {
    use std::arch::x86_64::*;

    let (blocks, rest) = records.as_chunks::<8>();
    let weights = _mm256_set1_epi32(i32::from_le_bytes([100, 10, 1, 0]));
    for block in blocks {
        // SAFETY: A block is 32 bytes, exactly one vector.
        let bytes = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
        let digits = _mm256_sub_epi8(bytes, _mm256_set1_epi8(b'0' as i8));
        let pairs = _mm256_maddubs_epi16(digits, weights);
        let values: [u32; 8] =
            unsafe { std::mem::transmute(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1))) };
        ids.extend_from_slice(&values);
    }
    rest
}

/// Increments one counter per ID by rippling a carry up the levels. The
/// carry survives as many levels as the counter has trailing ones.
fn count(ids: &[u32]) -> [Slice; WORDS] {
    let mut slices = [[0; LEVELS]; WORDS];
    for &id in ids {
        let id = id as usize;
        assert!(id < 1000, "expected a three-digit ID");
        let mut carry = 1_u64 << (id % 64);
        for level in &mut slices[id / 64] {
            let old = *level;
            *level = old ^ carry;
            carry &= old;
            if carry == 0 {
                break;
            }
        }
        assert!(carry == 0, "an ID occurs more than 255 times");
    }
    slices
}

/// The same, with the ripple done by an adder. Testing the ID's bit in all
/// eight levels at once reads its counter out as a mask m; the levels a carry
/// would flip are exactly the bits that differ between m and m + 1.
///
/// Measured no faster than the loop above on a Zen 5 laptop, where the
/// counters rarely carry past the second level, so it only runs in the tests.
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn count_avx512(ids: &[u32]) -> [Slice; WORDS] {
    use std::arch::x86_64::*;

    let mut slices = [[0; LEVELS]; WORDS];
    for &id in ids {
        let id = id as usize;
        let slice = slices[id / 64].as_mut_ptr();
        let bit = _mm512_set1_epi64(1 << (id % 64));
        // SAFETY: A slice is eight words, exactly one vector.
        unsafe {
            let levels = _mm512_loadu_si512(slice.cast());
            let counter = _mm512_test_epi64_mask(levels, bit);
            assert!(counter != 0xff, "an ID occurs more than 255 times");
            let flips = counter ^ (counter + 1);
            _mm512_storeu_si512(
                slice.cast(),
                _mm512_mask_xor_epi64(levels, flips, levels, bit),
            );
        }
    }
    slices
}

/// Turns the slices into one mask per level: bit `id` of plane `j` is bit `j`
/// of `counts[id]`. Empty top levels are dropped.
fn planes(slices: &[Slice; WORDS]) -> Vec<Mask> {
    let mut planes: Vec<Mask> = (0..LEVELS)
        .map(|level| std::array::from_fn(|word| slices[word][level]))
        .collect();
    while planes
        .last()
        .is_some_and(|plane| plane.iter().all(|&word| word == 0))
    {
        planes.pop();
    }
    planes
}

fn ids(mask: &Mask) -> impl Iterator<Item = usize> + '_ {
    mask.iter().enumerate().flat_map(|(index, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            if rest == 0 {
                return None;
            }
            let bit = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            Some(index * 64 + bit)
        })
    })
}

fn product(mask: &Mask) -> u64 {
    ids(mask).fold(1, |acc, id| acc * id as u64)
}

fn solve(planes: &[Mask], highest: bool) -> u64 {
    // Every observed ID has at least one non-zero bit in its counter.
    let mut candidates = [0; WORDS];
    for plane in planes {
        for (candidate, bits) in candidates.iter_mut().zip(plane) {
            *candidate |= bits;
        }
    }
    assert!(ids(&candidates).count() >= 3, "need three distinct IDs");

    let mut answer = 1;
    let mut needed = 3;

    // Prefer one bits for the highest counts and zero bits for the lowest.
    // The preferred branch is strictly more extreme than the other candidates.
    // Popcount decides whether to descend into it or commit it and take the rest.
    for plane in planes.iter().rev() {
        let mut preferred = [0; WORDS];
        let mut preferred_count = 0;
        for word in 0..WORDS {
            preferred[word] = if highest {
                candidates[word] & plane[word]
            } else {
                candidates[word] & !plane[word]
            };
            preferred_count += preferred[word].count_ones() as usize;
        }

        match preferred_count.cmp(&needed) {
            std::cmp::Ordering::Greater => candidates = preferred,
            std::cmp::Ordering::Equal => return answer * product(&preferred),
            std::cmp::Ordering::Less => {
                answer *= product(&preferred);
                needed -= preferred_count;
                for (candidate, chosen) in candidates.iter_mut().zip(preferred) {
                    *candidate &= !chosen;
                }
            }
        }
    }

    // The puzzle does not specify a tie-break at the cutoff. If all remaining
    // counters are equal, make the sketch deterministic: take the lowest IDs.
    answer
        * ids(&candidates)
            .take(needed)
            .fold(1, |acc, id| acc * id as u64)
}

fn both(input: &[u8]) -> (u64, u64) {
    let planes = planes(&count(&parse(input)));
    (solve(&planes, true), solve(&planes, false))
}

fn main() {
    let (part1, part2) = both(&aoc2026::input(1));
    println!("{part1}");
    println!("{part2}");
}

#[cfg(test)]
mod tests {
    use super::{both, count, parse};

    fn part1(input: &[u8]) -> u64 {
        both(input).0
    }

    fn part2(input: &[u8]) -> u64 {
        both(input).1
    }

    /// Parsing returns the IDs that were written, and both ways of counting
    /// agree with a plain histogram, bit for bit.
    #[test]
    fn counters_match_a_histogram() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for round in 0..50 {
            let mut text = String::new();
            let mut histogram = [0_u64; 1000];
            let mut written = Vec::new();
            for _ in 0..40 * round {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // A narrow range in some rounds, to drive counters high.
                let id = (state % if round % 3 == 0 { 20 } else { 1000 }) as usize;
                histogram[id] += 1;
                written.push(id as u32);
                text.push_str(&format!("{id:03}\n"));
            }
            let ids = parse(text.as_bytes());
            assert_eq!(ids, written);
            let slices = count(&ids);
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: The required instruction set was just detected.
                assert_eq!(unsafe { super::count_avx512(&ids) }, slices);
            }
            for (id, &expected) in histogram.iter().enumerate() {
                let counter: u64 = (0..super::LEVELS)
                    .map(|level| (slices[id / 64][level] >> (id % 64) & 1) << level)
                    .sum();
                assert_eq!(counter, expected, "ID {id}");
            }
        }
    }

    /// Six distinct IDs with counts 6, 5, 4, 3, 2, 1, so both extreme triples
    /// are unambiguous.
    #[test]
    fn extreme_triples() {
        let ids = [(57, 6), (43, 5), (76, 4), (78, 3), (45, 2), (55, 1)];
        let mut text = String::new();
        // Interleave the IDs so that equal ones are not adjacent.
        for round in 0..6 {
            for (id, n) in ids {
                if round < n {
                    text.push_str(&format!("{id:03}\n"));
                }
            }
        }
        assert_eq!(part1(text.as_bytes()), 57 * 43 * 76);
        assert_eq!(part2(text.as_bytes()), 55 * 45 * 78);
    }

    /// Counts 7 and 6 occupy a branch with only two IDs, so the descent must
    /// commit both and use the other branch to find the third one.
    #[test]
    fn popcount_gate_commits_a_small_branch() {
        let ids = [(57, 7), (43, 6), (76, 5), (78, 4), (45, 2), (55, 1)];
        let mut text = String::new();
        for round in 0..7 {
            for (id, n) in ids {
                if round < n {
                    text.push_str(&format!("{id:03}\n"));
                }
            }
        }
        assert_eq!(part1(text.as_bytes()), 57 * 43 * 76);
        assert_eq!(part2(text.as_bytes()), 55 * 45 * 78);
    }
}
