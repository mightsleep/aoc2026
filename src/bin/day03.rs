//! Day 3: both parts as one sweep of shifted bitboards.
//!
//! An axis-aligned square is a tilted one with b = 0, so part 1 falls out of
//! the first pass of part 2.

/// Rows handled per step, and the zero padding below the board that lets a
/// step overrun the last row.
const BLOCK: usize = 8;

/// The board stored column-major by 64-bit word, `base[p * stride + r]` being
/// word p of row r, next to the same board shifted right by the current b.
/// Rows past the height and words past the width are zero. Both copies
/// together are 7 kB for a 141 x 141 board, so the whole search runs in L1.
struct Planes {
    width: usize,
    height: usize,
    stride: usize,
    base: Vec<u64>,
    shifted: Vec<u64>,
}

impl Planes {
    fn parse(input: &[u8]) -> Self {
        let width = input
            .iter()
            .position(|&byte| byte == b'\n')
            .unwrap_or(input.len());
        assert!(width != 0, "empty board");
        // Every line is `width` cells and a newline; the last newline may be missing.
        let lines = input.chunks(width + 1).map(|line| {
            assert!(line.len() >= width && line[width..].iter().all(|&byte| byte == b'\n'));
            &line[..width]
        });
        let height = lines.len();

        let stride = height + BLOCK;
        // A shift by up to width - 1 bits reaches that many words further.
        let mut base = vec![0_u64; 2 * width.div_ceil(64) * stride];
        for (r, line) in lines.enumerate() {
            let (chunks, tail) = line.as_chunks::<8>();
            for (index, &chunk) in chunks.iter().enumerate() {
                // '#' is odd and '.' is even: gather the eight low bits.
                let bits = (u64::from_le_bytes(chunk) & 0x0101_0101_0101_0101)
                    .wrapping_mul(0x0102_0408_1020_4080)
                    >> 56;
                base[index / 8 * stride + r] |= bits << (index % 8 * 8);
            }
            for (offset, &cell) in tail.iter().enumerate() {
                let column = chunks.len() * 8 + offset;
                base[column / 64 * stride + r] |= u64::from(cell & 1) << (column % 64);
            }
        }
        let shifted = base.clone();
        Self {
            width,
            height,
            stride,
            base,
            shifted,
        }
    }

    /// Moves `shifted` from `R >> b` to `R >> (b + 1)`.
    fn advance(&mut self) {
        // Lowest word first, so each one still sees the old word above it.
        // The topmost word is always zero and stays that way.
        for start in (0..self.shifted.len() - self.stride).step_by(self.stride) {
            let (word, above) = self.shifted[start..].split_at_mut(self.stride);
            for (word, &above) in word.iter_mut().zip(&*above) {
                *word = *word >> 1 | above << 63;
            }
        }
    }

    /// For the current b: every block of rows r.., every result word j, and
    /// the largest a for which that word of that block can hold a square.
    fn runs(&self, b: usize) -> impl Iterator<Item = (usize, usize, usize)> + use<> {
        let (w, h) = (self.width, self.height);
        (0..h.saturating_sub(b)).step_by(BLOCK).flat_map(move |r| {
            (0..w.div_ceil(64)).filter_map(move |j| {
                let bound = (w - b).saturating_sub(64 * j).min(h - b - r);
                (bound >= 2).then(|| (r, j, bound - 1))
            })
        })
    }

    /// The operands of one run, split where a crosses a multiple of 64.
    /// Yields the first a of the piece, whether the high word of the far edge
    /// is known to be zero, the fixed operands of the far
    /// edge, and the three sliding columns of rows, one window per a.
    #[inline(always)]
    fn pieces(
        &self,
        b: usize,
        (r, j, last): (usize, usize, usize),
        mut piece: impl FnMut(usize, bool, [&[u64]; 3], [&[u64]; 3]),
    ) {
        fn column(words: &[u64], stride: usize, p: usize, row: usize, len: usize) -> &[u64] {
            &words[p * stride + row..][..len]
        }
        let stride = self.stride;
        let mut a = 1;
        while a <= last {
            let q = a / 64;
            let end = last.min(64 * q + 63);
            let len = end - a + BLOCK;
            piece(
                a,
                // Word p of `R >> b` is zero once 64 p >= width - b.
                64 * (j + q + 1) >= self.width - b,
                [
                    column(&self.shifted, stride, j, r, BLOCK),
                    column(&self.shifted, stride, j + q, r + b, BLOCK),
                    column(&self.shifted, stride, j + q + 1, r + b, BLOCK),
                ],
                [
                    column(&self.base, stride, j, r + a, len),
                    column(&self.base, stride, j + q, r + a + b, len),
                    column(&self.base, stride, j + q + 1, r + a + b, len),
                ],
            );
            a = end + 1;
        }
    }

    /// Both parts. For an edge vector (rows, columns) = (b, a) with a >= 1,
    /// b >= 0, a square whose leftmost corner is (r + a, c) also has corners
    /// (r, c + b), (r + a + b, c + a) and (r + b, c + a + b). With S = R >> b,
    ///
    ///   X = S[r] & R[r + a]              the edge leaving the leftmost corner
    ///   Y = S[r + b] & R[r + a + b]      the same edge, b rows further down
    ///
    /// bit c of `X & (Y >> a)` is set exactly when that square exists. For a
    /// fixed b and block of rows, S stays in registers while a slides the
    /// other operand down the board one row at a time. Part 1 is b = 0.
    fn solve(mut self) -> (u64, u64) {
        let mut total = 0_u64;
        let mut aligned = 0_u64;
        for b in 0..self.width.min(self.height) {
            for run in self.runs(b) {
                self.pieces(b, run, |first, _, fixed, sliding| {
                    let [top, far_low, far_high] = fixed;
                    let [left, low, high] = sliding.map(|column| column.windows(BLOCK));
                    for (step, ((left, low), high)) in left.zip(low).zip(high).enumerate() {
                        let shift = ((first + step) % 64) as u32;
                        for lane in 0..BLOCK {
                            let x = top[lane] & left[lane];
                            let y_low = far_low[lane] & low[lane];
                            let y_high = far_high[lane] & high[lane];
                            // The double shift keeps a shift of zero defined.
                            let y = y_low >> shift | y_high << 1 << (63 - shift);
                            total += u64::from((x & y).count_ones());
                        }
                    }
                });
            }
            if b == 0 {
                aligned = total;
            }
            self.advance();
        }
        (aligned, total)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512vbmi2,avx512vpopcntdq")]
    unsafe fn solve_avx512(mut self) -> (u64, u64) {
        use std::arch::x86_64::*;

        // SAFETY: Every slice passed here holds at least BLOCK words.
        let load = |words: &[u64]| unsafe { _mm512_loadu_si512(words.as_ptr().cast()) };
        let mut total = _mm512_setzero_si512();
        let mut aligned = 0_u64;
        for b in 0..self.width.min(self.height) {
            for run in self.runs(b) {
                self.pieces(b, run, |first, narrow, fixed, sliding| {
                    let [top, far_low, far_high] = fixed.map(load);
                    let [left, low, high] = sliding.map(|column| column.windows(BLOCK));
                    let mut shift = _mm512_set1_epi64((first % 64) as i64);
                    let one = _mm512_set1_epi64(1);
                    if narrow {
                        for (left, low) in left.zip(low) {
                            let x = _mm512_and_si512(top, load(left));
                            let y_low = _mm512_and_si512(far_low, load(low));
                            let y = _mm512_srlv_epi64(y_low, shift);
                            total = _mm512_add_epi64(
                                total,
                                _mm512_popcnt_epi64(_mm512_and_si512(x, y)),
                            );
                            shift = _mm512_add_epi64(shift, one);
                        }
                    } else {
                        for ((left, low), high) in left.zip(low).zip(high) {
                            let x = _mm512_and_si512(top, load(left));
                            let y_low = _mm512_and_si512(far_low, load(low));
                            let y_high = _mm512_and_si512(far_high, load(high));
                            // vpshrdvq: the low 64 bits of (y_high:y_low) >> shift.
                            let y = _mm512_shrdv_epi64(y_low, y_high, shift);
                            total = _mm512_add_epi64(
                                total,
                                _mm512_popcnt_epi64(_mm512_and_si512(x, y)),
                            );
                            shift = _mm512_add_epi64(shift, one);
                        }
                    }
                });
            }
            if b == 0 {
                aligned = _mm512_reduce_add_epi64(total) as u64;
            }
            self.advance();
        }
        (aligned, _mm512_reduce_add_epi64(total) as u64)
    }
}

fn solve(input: &[u8]) -> (u64, u64) {
    let planes = Planes::parse(input);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vbmi2")
        && std::is_x86_feature_detected!("avx512vpopcntdq")
    {
        // SAFETY: The required instruction sets were just detected.
        return unsafe { planes.solve_avx512() };
    }
    planes.solve()
}

fn main() {
    let (part1, part2) = solve(&aoc2026::input(3));
    println!("{part1}");
    println!("{part2}");
}

// The first two solutions, kept as independent test oracles: three masks per
// tree for aligned squares, and tree pairs with a canonical edge for all.

#[cfg(test)]
const WORDS: usize = 3; // 192 bits; the puzzle grid is 141 × 141.

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct Mask([u64; WORDS]);

#[cfg(test)]
impl Mask {
    fn set(&mut self, index: usize) {
        self.0[index / 64] |= 1_u64 << (index % 64);
    }

    fn shr(self, shift: usize) -> Self {
        if shift >= WORDS * 64 {
            return Self::default();
        }

        let word_shift = shift / 64;
        let bit_shift = shift % 64;
        let mut result = [0; WORDS];
        for (index, out) in result.iter_mut().enumerate().take(WORDS - word_shift) {
            let source = index + word_shift;
            *out = self.0[source] >> bit_shift;
            if bit_shift != 0 && source + 1 < WORDS {
                *out |= self.0[source + 1] << (64 - bit_shift);
            }
        }
        Self(result)
    }

    fn and(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    fn popcount(self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }
}

#[cfg(test)]
struct Board {
    width: usize,
    height: usize,
    rows: Vec<Mask>,
    columns: Vec<Mask>,
    /// Main diagonals, indexed by `row + width - 1 - column`, keyed by row.
    diagonals: Vec<Mask>,
    /// Trees in reading order, which also makes every pair have `dr >= 0`.
    trees: Vec<(usize, usize)>,
}

#[cfg(test)]
impl Board {
    fn parse(input: &[u8]) -> Self {
        let lines: Vec<_> = input
            .split(|&byte| byte == b'\n')
            .filter(|line| !line.is_empty())
            .collect();
        let height = lines.len();
        let width = lines.first().map_or(0, |line| line.len());
        assert!((1..=WORDS * 64).contains(&height));
        assert!((1..=WORDS * 64).contains(&width));
        assert!(lines.iter().all(|line| line.len() == width));

        let mut board = Self {
            width,
            height,
            rows: vec![Mask::default(); height],
            columns: vec![Mask::default(); width],
            diagonals: vec![Mask::default(); height + width - 1],
            trees: Vec::new(),
        };

        for (row, line) in lines.into_iter().enumerate() {
            for (column, &cell) in line.iter().enumerate() {
                if cell == b'#' {
                    board.rows[row].set(column);
                    board.columns[column].set(row);
                    board.diagonals[row + width - 1 - column].set(row);
                    board.trees.push((row, column));
                }
            }
        }
        board
    }

    fn has(&self, row: isize, column: isize) -> bool {
        if row < 0 || column < 0 || row >= self.height as isize || column >= self.width as isize {
            return false;
        }
        let column = column as usize;
        self.rows[row as usize].0[column / 64] & (1_u64 << (column % 64)) != 0
    }
}

#[cfg(test)]
fn part1(board: &Board) -> u64 {
    board
        .trees
        .iter()
        .map(|&(row, column)| {
            // Align all three masks by candidate side length s: bit s - 1
            // records the three other corners at (row,column+s),
            // (row+s,column), and (row+s,column+s).
            let right = board.rows[row].shr(column + 1);
            let below = board.columns[column].shr(row + 1);
            let down_right = board.diagonals[row + board.width - 1 - column].shr(row + 1);
            u64::from(right.and(below).and(down_right).popcount())
        })
        .sum()
}

/// Part 2 by tree pairs: the readable version, kept as the test oracle.
#[cfg(test)]
fn part2_pairs(board: &Board) -> u64 {
    let mut squares = 0_u64;

    for (index, &(row, column)) in board.trees.iter().enumerate() {
        for &(next_row, next_column) in &board.trees[index + 1..] {
            let b = next_row as isize - row as isize;
            let a = next_column as isize - column as isize;

            // a >= 1 and b >= 0 select only the edge from the topmost vertex
            // (the left one for a horizontal edge) to its right-hand neighbor.
            if a < 1 {
                continue;
            }

            // Rotate (dr,dc)=(b,a) clockwise to (a,-b), then test the two
            // remaining corners. Every square, including aligned ones, is seen once.
            let third = (row as isize + a, column as isize - b);
            let fourth = (next_row as isize + a, next_column as isize - b);
            squares += u64::from(board.has(third.0, third.1) && board.has(fourth.0, fourth.1));
        }
    }
    squares
}

#[cfg(test)]
mod tests {
    use super::{Board, Planes, part1, part2_pairs, solve};

    fn counts(input: &[u8]) -> (u64, u64) {
        let counts = solve(input);
        assert_eq!(Planes::parse(input).solve(), counts, "portable kernel");
        let board = Board::parse(input);
        assert_eq!((part1(&board), part2_pairs(&board)), counts, "oracles");
        counts
    }

    #[test]
    fn examples() {
        assert_eq!(counts(b"#...#\n.....\n.....\n.....\n#...#\n"), (1, 1));
        assert_eq!(counts(b".#..#\n.....\n.....\n.#..#\n.....\n").0, 1);
        assert_eq!(counts(b"....#\n....#\n.....\n"), (0, 0));
        assert_eq!(counts(b"#.#.#\n.....\n#.#.#\n.....\n#.#.#\n").0, 5);
        assert_eq!(counts(b"#####\n#####\n#####\n#####\n#####\n").0, 30);
        assert_eq!(counts(b"..#..\n.....\n#...#\n.....\n..#..\n"), (0, 1));
        assert_eq!(counts(b".#...\n....#\n.....\n#....\n...#.\n"), (0, 1));
        assert_eq!(
            counts(b"#######\n#######\n#######\n#######\n#######\n#######\n#######\n"),
            (91, 196)
        );
    }

    /// Boards wider and taller than one word, at several densities. `counts`
    /// checks the dispatched kernel against the portable one and both oracles.
    #[test]
    fn large_boards_match_oracles() {
        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        let sizes = [
            (1, 1),
            (5, 9),
            (64, 64),
            (65, 128),
            (129, 65),
            (150, 131),
            (97, 192),
            (63, 191),
            (192, 192),
        ];
        for (case, (height, width)) in sizes.into_iter().cycle().take(40).enumerate() {
            let percent = 5 + 15 * (case as u64 % 6);
            let mut input = Vec::new();
            for _ in 0..height {
                for _ in 0..width {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    input.push(if state % 100 < percent { b'#' } else { b'.' });
                }
                input.push(b'\n');
            }
            counts(&input);
        }
    }

    /// Independent enumeration by bounding-box span and rotation offset.
    fn reference(input: &[u8]) -> (u64, u64) {
        let lines: Vec<_> = input
            .split(|&byte| byte == b'\n')
            .filter(|line| !line.is_empty())
            .collect();
        let size = lines.len();
        let mut aligned = 0;
        let mut all = 0;

        for span in 1..size {
            for row in 0..size - span {
                for column in 0..size - span {
                    for offset in 0..span {
                        let corners = [
                            (row, column + offset),
                            (row + offset, column + span),
                            (row + span, column + span - offset),
                            (row + span - offset, column),
                        ];
                        if corners.iter().all(|&(r, c)| lines[r][c] == b'#') {
                            all += 1;
                            aligned += u64::from(offset == 0);
                        }
                    }
                }
            }
        }
        (aligned, all)
    }

    #[test]
    fn random_small_boards_match_reference() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for size in 1..=7 {
            for _ in 0..20 {
                let mut input = String::new();
                for _ in 0..size {
                    for _ in 0..size {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        input.push(if state & 3 == 0 { '#' } else { '.' });
                    }
                    input.push('\n');
                }
                assert_eq!(
                    counts(input.as_bytes()),
                    reference(input.as_bytes()),
                    "size {size}\n{input}"
                );
            }
        }
    }
}
