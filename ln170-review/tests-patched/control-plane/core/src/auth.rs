//! API key admission and dispatch-time revocation guards.
//!
//! The HTTP layer calls [`key_admit`] at ingress and the scheduler re-checks
//! [`dispatch_gate`] against the live key record immediately before submitting
//! any batch to model hardware. Revocation therefore takes effect at the next
//! batch build: no new work enters the scheduler or FFI boundary after the
//! current batch has started.

/// Admit an API key only when it is active and not revoked.
///
/// A revoked key is rejected for all other flag combinations.
#[inline]
pub fn key_admit(key_active: bool, key_revoked: bool) -> bool {
    key_active & !key_revoked
}

/// Gate a scheduler dispatch against the live key record and sequence owner.
///
/// Returns `true` only when the token's user owns the sequence and the key is
/// still active and unrevoked. Callers must fail closed on `false`.
#[inline]
pub fn dispatch_gate(token_user: u32, seq_owner: u32, key_active: bool, key_revoked: bool) -> bool {
    (token_user == seq_owner) & key_active & !key_revoked
}
