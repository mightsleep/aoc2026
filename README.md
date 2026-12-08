# aoc2026

My solutions to [Advent of Code 2026](https://adventofcode.com/2026) in Rust.

This is a toy repository. I use the puzzles to try bit-level and word-parallel
techniques where a hash map and a counter would be the usual answer, so the
code is not the shortest way to a star. Where a claim about speed appears, it
comes with a number and the machine it was measured on.

## Running

Puzzle inputs are not in the repository. The author of Advent of Code asks
that they are not redistributed. Save yours as `inputs/dayNN.txt`, or pass a
path:

```sh
cargo run --release --bin day01
cargo run --release --bin day01 -- path/to/input.txt
cargo test --release
```

The crate has no dependencies. The tests pull in `num-bigint`, for one of the
day 4 oracles.

## Days

| Day | Technique |
|-----|-----------|
| 1   | One-hot bit-sliced counters, popcount-gated descent |
| 2   | Nibble hash, byte shuffle, shifted comparison, a closed form |
| 3   | One sweep of shifted bitboards for both parts |
| 4   | Conflict lags, a sieve in a table, bitsets for the long barcode |
| 5   | Search over BCD displays, digit buttons as bit patterns |

**Day 1.** Every ID gets a counter stored vertically: bit *i* of level *j* is
bit *j* of the count of ID *i*. An increment is a carry rippling up the
levels, and it survives as many of them as the counter has trailing ones. The
three most and least frequent IDs come out of a descent through the levels
from the top, where a popcount decides whether to narrow the candidates or to
commit them. Nothing is ever sorted, and no count is ever read as a number.

**Day 2.** `(x ^ (x >> 1)) & 15` sends the six color letters to six distinct
nibbles, so a byte shuffle turns them into indices. Moving from color *p* to
color *c* covers *c* − *p* waypoints, or 6 more when *c* ≤ *p*; the sum
telescopes to the last color plus 6 per wrap, and a wrap is one comparison of
the program with itself shifted by a byte. Part 2 allows any order: all
instructions but one can be made to wrap, and the answer is
6 *n* − (6 − *c*) for the lowest color *c* that is not red.

**Day 3.** A tilted square with edge vector (*b*, *a*) is two copies of the
same edge, one displaced by the other edge. With `S = R >> b` for the rows
`R` of the board, the edge is `X = S[r] & R[r + a]`, its copy is
`Y = S[r + b] & R[r + a + b]`, and `X & (Y >> a)` has a bit for every square.
For a fixed *b* and a block of eight rows, `S` stays in registers while *a*
slides the other operand down the board, so the whole search runs on 7 kB.
The axis-aligned squares of part 1 are the pass with *b* = 0.

**Day 4.** A period *p* fits a damaged barcode when no two known, different
colors sit a multiple of *p* apart. Bits 2 to 4 of the ASCII code already tell
the six colors apart and bit 6 tells a color from `?`, so nothing is
translated. A barcode of up to eight colors is one word; its seven conflict
lags index a table that holds the answer, the sieve having been run at
compile time. All barcodes joined are four bitsets, tested lag by lag.

**Day 5.** A display is four BCD digits, which makes it its own index into a
65536-bit set. Appending a digit and backspace are shifts of the index, and
octal conversion deposits three bits into each nibble. Replacing a digit acts
on the whole set at once: "digit *k* equals *d*" is a regular pattern of bits,
and changing the digit moves the pattern. The sum of a set is taken without
visiting its members, since every index bit has a fixed decimal weight.

## Timings

Both parts of a day, parsing included, input already in memory. Minimum of
51 samples of a timing loop kept outside the repository, on an AMD Ryzen AI 5
340 (Zen 5, 256-bit datapath) with `cargo build --release` and no target
flags. The vector paths are chosen at run time.

| Day | With SIMD | Instruction set | Portable path |
|-----|-----------|-----------------|---------------|
| 1   | 1.9 µs    | AVX2 (parsing only) | 3.1 µs |
| 2   | 42 ns     | AVX2            | 0.6 µs        |
| 3   | 109 µs    | AVX-512 (VBMI2, VPOPCNTDQ) | 705 µs |
| 4   | 38 µs     | AVX-512F        | 46 µs         |
| 5   | 75 µs     | none            | 75 µs         |

Day 3 is the only one that leans on the vector path.

## Tests

The first working version of each day stays in the file under `#[cfg(test)]`
as an oracle for the faster one: tree pairs and three aligned masks for day 3,
a byte-by-byte search and a bigint convolution for day 4, a search over binary
values for day 5. The tests compare them on random inputs, and where a vector
path exists, against the portable one as well.

Three things I tried and measured slower: an adder on a mask register for the
day 1 carry (the levels a carry flips are the bits that differ between the
counter and the counter plus one), a table of every shift of every row for
day 3, and conflict tests in blocks of eight words for day 4. The first is
still in the file, for the tests only.
