//! Standalone probe: compile `rolling.rs` inside a `#![no_std]` crate.
//!
//!   rustc --edition 2021 --crate-type lib --emit=metadata -o /dev/null \
//!     work/b05/src/nostd_check.rs
//!
//! Passing means the decision core needs no `std` item, which is the first
//! precondition for lifting it into `control-plane/core` (`#![no_std]`,
//! `#![forbid(unsafe_code)]`). It does **not** mean `cargo anneal verify` passed:
//! that needs cargo and was out of scope here.

#![no_std]
#![forbid(unsafe_code)]

#[path = "rolling.rs"]
mod rolling;
