//! HaloMesh control plane library.
//!
//! Security- and memory-critical decisions come from the formally verified
//! `halomesh_core` crate. This crate owns API-key storage, per-user radix
//! prefix caching, DRR continuous-batch admission, per-user suffix
//! speculation, metrics, audio routing, and the single HTTP front door.

pub mod checkpoint_publish;
pub mod ffi;
pub mod http;
pub mod keys;
pub mod metrics;
pub mod prefix;
#[cfg(feature = "private-completion-receipt")]
pub mod receipt;
pub mod scheduler;
pub mod session;
pub mod speculation;
pub mod template;
pub mod tokenizer;
pub mod trace_sink;
pub mod wire;
