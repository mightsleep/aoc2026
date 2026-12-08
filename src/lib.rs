//! Shared plumbing for the daily binaries.

use std::path::PathBuf;

/// Reads the puzzle input for `day` as raw bytes.
///
/// The first command line argument names the file. Without one the input is
/// `inputs/dayNN.txt`, relative to the current directory.
///
/// # Panics
///
/// Panics if the file cannot be read. A daily binary has nothing useful to do
/// without its input.
pub fn input(day: u8) -> Vec<u8> {
    let path = std::env::args_os().nth(1).map_or_else(
        || PathBuf::from(format!("inputs/day{day:02}.txt")),
        PathBuf::from,
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
