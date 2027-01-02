use super::*;
use crate::prefix::IMAGE_TOKEN_ID as IMAGE;
use std::sync::mpsc::{self, Receiver, Sender};

const WAIT: Duration = Duration::from_secs(5);

#[derive(Debug, PartialEq)]
enum Event {
    Slice(u32, u64),
    Prefill(u32, Vec<u32>),
    Decode(u32),
    Cancel(u32),
    Purge(u64),
}

#[derive(Default)]
struct Trace {
    events: Vec<Event>,
    indices: HashMap<u32, u32>,
    ring: Vec<u32>,
    serial: u64,
    layer: u32,
    owner: Option<u32>,
}

struct Engine {
    trace: Mutex<Trace>,
    pause: u64,
    pause_on_stage: bool,
    pause_on_decode: bool,
    paused: Sender<()>,
    resume: Mutex<Receiver<()>>,
    ready_at: u32,
    status: i32,
    cancel_status: i32,
    skip_cursor: bool,
}

fn engine(pause: u64) -> (Engine, Receiver<()>, Sender<()>) {
    let (paused, wait) = mpsc::channel();
    let (go, resume) = mpsc::channel();
    (
        Engine {
            trace: Mutex::default(),
            pause,
            pause_on_stage: false,
            pause_on_decode: false,
            paused,
            resume: Mutex::new(resume),
            ready_at: 32,
            status: 0,
            cancel_status: 0,
            skip_cursor: false,
        },
        wait,
        go,
    )
}

impl Engine {
    fn wait_for_release(&self) -> bool {
        self.paused.send(()).is_ok()
            && self
                .resume
                .lock()
                .is_ok_and(|rx| rx.recv_timeout(WAIT).is_ok())
    }

    fn trace(&self) -> std::sync::MutexGuard<'_, Trace> {
        self.trace.lock().unwrap_or_else(|e| e.into_inner())
    }
}

// SAFETY: each test drops the backend (and joins the worker) before Engine.
// The worker is the sole caller and owns all pointers for the duration of each call.
unsafe extern "C" fn slice(ctx: *mut c_void, id: u32, cursor: *mut u64, ready: *mut u32) -> i32 {
    let e = unsafe { &*ctx.cast::<Engine>() };
    let mut t = e.trace();
    let input = unsafe { *cursor };
    t.events.push(Event::Slice(id, input));
    t.serial += 1;
    t.layer += 1;
    t.owner = Some(id);
    if t.serial == e.pause && !e.wait_for_release() {
        return 9;
    }
    unsafe {
        *cursor = t.serial + u64::from(e.skip_cursor);
        *ready = u32::from(t.layer == e.ready_at);
    }
    e.status
}

unsafe extern "C" fn stage(ctx: *mut c_void, _: u32, tokens: *const u32, n: u32) -> i32 {
    let e = unsafe { &*ctx.cast::<Engine>() };
    if e.pause_on_stage && !e.wait_for_release() {
        return 9;
    }
    e.trace().ring = unsafe { std::slice::from_raw_parts(tokens, n as usize) }.to_vec();
    0
}

unsafe extern "C" fn step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    data: *mut c_void,
) -> i32 {
    let e = unsafe { &*ctx.cast::<Engine>() };
    let b = unsafe { &*batch };
    let mut t = e.trace();
    let Some(slots) = b.slots.get(..b.n_slots as usize) else {
        return 9;
    };
    for (i, s) in slots.iter().enumerate() {
        match s.kind {
            HM_STEP_KIND_CANCEL => {
                t.events.push(Event::Cancel(s.seq_id));
                if t.owner == Some(s.seq_id) {
                    t.owner = None;
                    t.layer = 0;
                }
                if e.cancel_status != 0 {
                    return e.cancel_status;
                }
                continue;
            }
            HM_STEP_KIND_PREFILL => {
                let start = s.token_offset as usize;
                let tokens: &[u32] = if b.flags & HM_BATCH_FLAG_PREFILL_RING != 0 {
                    &t.ring
                } else {
                    &b.inline_tokens
                };
                let Some(chunk) = tokens.get(start..start + s.token_count as usize) else {
                    return 9;
                };
                let chunk = chunk.to_vec();
                if chunk.contains(&IMAGE) {
                    t.owner = None;
                    t.layer = 0;
                }
                t.events.push(Event::Prefill(s.seq_id, chunk));
            }
            HM_STEP_KIND_DECODE => {
                if e.pause_on_decode
                    && t.indices.get(&s.seq_id) == Some(&1)
                    && !e.wait_for_release()
                {
                    return 9;
                }
                t.events.push(Event::Decode(s.seq_id))
            }
            _ => return 9,
        }
        if s.flags & HM_STEP_FLAG_EMIT == 0 {
            continue;
        }
        let index = t.indices.entry(s.seq_id).or_default();
        let event = HmTokenEvent {
            seq_id: s.seq_id,
            token_id: 7,
            index: *index,
            flags: 0,
            step_id: b.step_id,
            text: std::ptr::null(),
            text_len: 0,
            slot_index: i as u32,
        };
        *index += 1;
        if unsafe { cb(data, &event) } != 0 {
            return 9;
        }
    }
    0
}

unsafe extern "C" fn bind(_: *mut c_void, _: u32, _: u64, _: *const HmRuntimeImage, _: u32) -> i32 {
    0
}

unsafe extern "C" fn purge(ctx: *mut c_void, scope: u64) -> i32 {
    let e = unsafe { &*ctx.cast::<Engine>() };
    let mut t = e.trace();
    t.events.push(Event::Purge(scope));
    t.layer = 0;
    t.owner = None;
    0
}

fn backend(e: &Engine, mixed: bool) -> Arc<FfiBackend> {
    Arc::new(
        unsafe { FfiBackend::new(std::ptr::from_ref(e).cast_mut().cast(), step) }
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: mixed.then_some(stage),
                ..Default::default()
            })
            .with_set_seq_images_scoped(bind)
            .with_purge_scope(purge)
            .with_vision_slice(slice)
            .with_mixed_batch(mixed),
    )
}

fn request(user: u32, tokens: &[u32], limit: u32) -> BatchRequest {
    let mut req = probe_request(user, user.into(), probe_image());
    req.input_tokens = tokens.to_vec();
    req.images = tokens
        .iter()
        .filter(|&&x| x == IMAGE)
        .map(|_| probe_image())
        .collect();
    req.max_tokens = limit;
    req
}

fn submit(b: &Arc<FfiBackend>, req: BatchRequest) -> Receiver<Result<BatchResult, BackendError>> {
    let (tx, rx) = mpsc::channel();
    Backend::submit_async(
        b.clone(),
        DispatchTicket { _private: () },
        Arc::new(req),
        Arc::new(ProbeSink),
        None,
        Box::new(move |out| {
            let _ = tx.send(out.result);
        }),
    )
    .unwrap();
    rx
}

#[test]
fn text_arriving_during_a_layer_decodes_between_layers() {
    for mixed in [false, true] {
        let (e, paused, resume) = engine(1);
        let b = backend(&e, mixed);
        let img = submit(&b, request(1, &[11, IMAGE, 12], 1));
        paused.recv_timeout(WAIT).unwrap();
        assert_eq!(b.fabric_gate.decode_active(), 1);
        let text = submit(&b, request(2, &[17], 48));
        resume.send(()).unwrap();
        assert_eq!(img.recv_timeout(WAIT).unwrap().unwrap().output_tokens, 1);
        assert_eq!(text.recv_timeout(WAIT).unwrap().unwrap().output_tokens, 48);
        drop(b);
        let events = e.trace.into_inner().unwrap().events;
        let mut serial = 0;
        let mut decoded = false;
        for event in &events {
            match event {
                Event::Slice(1, cursor) => {
                    assert_eq!(*cursor, serial);
                    assert!(serial == 0 || decoded, "{events:?}");
                    serial += 1;
                    decoded = false;
                }
                Event::Decode(2) => decoded = true,
                Event::Prefill(1, t) if t.contains(&IMAGE) => assert_eq!(serial, 32),
                _ => {}
            }
        }
        assert_eq!(serial, 32);
        assert!(events.contains(&Event::Prefill(1, vec![IMAGE])));
    }
}

fn queue_purge(b: &FfiBackend, user: u32) -> Receiver<PurgeAck> {
    let (tx, rx) = mpsc::channel();
    let (result, stale) = b.queue.push_purge_user(user, tx);
    assert!(result.is_ok());
    fail_jobs(stale, BackendError::Cancelled);
    rx
}

#[test]
fn purge_cancels_owner_before_rebinding_new_generation() {
    for turn in [5, 32] {
        let (e, paused, resume) = engine(turn);
        let b = backend(&e, true);
        let old = submit(&b, request(7, &[IMAGE], 1));
        paused.recv_timeout(WAIT).unwrap();
        let stale = submit(&b, request(7, &[IMAGE], 1));
        let ack = queue_purge(&b, 7);
        let new = submit(&b, request(7, &[IMAGE], 1));
        resume.send(()).unwrap();
        assert!(ack.recv_timeout(WAIT).unwrap().ok);
        for rx in [old, stale] {
            assert!(matches!(
                rx.recv_timeout(WAIT).unwrap(),
                Err(BackendError::Cancelled)
            ));
        }
        new.recv_timeout(WAIT).unwrap().unwrap();
        drop(b);
        let events = e.trace.into_inner().unwrap().events;
        let i = turn as usize;
        assert_eq!(
            &events[i..i + 4],
            &[
                Event::Cancel(1),
                Event::Purge(7),
                Event::Slice(2, 0),
                Event::Slice(2, turn + 1)
            ]
        );
        assert!(!events.contains(&Event::Prefill(1, vec![IMAGE])));
    }
}

#[test]
fn unrelated_purge_restarts_only_current_image_with_fresh_cursor() {
    let (e, paused, resume) = engine(9);
    let b = backend(&e, true);
    let owner = submit(&b, request(4, &[IMAGE], 1));
    paused.recv_timeout(WAIT).unwrap();
    let stale = submit(&b, request(9, &[IMAGE], 1));
    let ack = queue_purge(&b, 9);
    resume.send(()).unwrap();
    assert!(ack.recv_timeout(WAIT).unwrap().ok);
    assert!(matches!(
        stale.recv_timeout(WAIT).unwrap(),
        Err(BackendError::Cancelled)
    ));
    owner.recv_timeout(WAIT).unwrap().unwrap();
    drop(b);
    let events = e.trace.into_inner().unwrap().events;
    assert_eq!(
        &events[9..12],
        &[Event::Purge(9), Event::Slice(1, 0), Event::Slice(1, 10)]
    );
    assert_eq!(events[42], Event::Prefill(1, vec![IMAGE]));
}

#[test]
fn cancelled_owner_requires_acknowledgement_before_another_image() {
    for (turn, status) in [(3, 0), (32, 0), (3, 1)] {
        let (mut e, paused, resume) = engine(turn);
        e.cancel_status = status;
        let b = backend(&e, false);
        let req = request(1, &[IMAGE], 1);
        let cancel = req.cancel.clone();
        let owner = submit(&b, req);
        paused.recv_timeout(WAIT).unwrap();
        let next = submit(&b, request(2, &[IMAGE], 1));
        cancel.store(true, Ordering::Release);
        resume.send(()).unwrap();
        assert!(matches!(
            owner.recv_timeout(WAIT).unwrap(),
            Err(BackendError::Cancelled)
        ));
        assert_eq!(next.recv_timeout(WAIT).unwrap().is_ok(), status == 0);
        assert_eq!(b.is_available(), status == 0);
        drop(b);
        let events = e.trace.into_inner().unwrap().events;
        assert_eq!(events[turn as usize], Event::Cancel(1));
        if status == 0 {
            assert_eq!(events[turn as usize + 1], Event::Slice(2, 0));
        } else {
            assert_eq!(events.len(), turn as usize + 1);
        }
    }
}

#[test]
fn cache_hits_attach_separately_even_for_adjacent_placeholders_and_prefix_hints() {
    let (mut e, _, _) = engine(0);
    e.ready_at = 1;
    let b = backend(&e, true);
    let mut req = request(1, &[11, IMAGE, IMAGE, 12], 1);
    req.prefix = Some(PrefixAttach {
        matched_tokens: 3,
        page_ids: vec![7],
    });
    submit(&b, req).recv_timeout(WAIT).unwrap().unwrap();
    drop(b);
    assert_eq!(
        e.trace.into_inner().unwrap().events,
        vec![
            Event::Prefill(1, vec![11]),
            Event::Slice(1, 0),
            Event::Prefill(1, vec![IMAGE]),
            Event::Slice(1, 0),
            Event::Prefill(1, vec![IMAGE]),
            Event::Prefill(1, vec![12]),
            Event::Cancel(1)
        ]
    );
}

#[test]
fn competing_image_waits_for_owner_but_its_text_prefix_can_run() {
    let (e, paused, resume) = engine(1);
    let b = backend(&e, true);
    let owner = submit(&b, request(1, &[IMAGE], 1));
    paused.recv_timeout(WAIT).unwrap();
    let other = submit(&b, request(2, &[42, IMAGE], 1));
    resume.send(()).unwrap();
    owner.recv_timeout(WAIT).unwrap().unwrap();
    other.recv_timeout(WAIT).unwrap().unwrap();
    drop(b);
    let events = e.trace.into_inner().unwrap().events;
    assert_eq!(events[1], Event::Prefill(2, vec![42]));
    assert_eq!(
        &events[33..37],
        &[
            Event::Prefill(1, vec![IMAGE]),
            Event::Cancel(1),
            Event::Slice(2, 0),
            Event::Slice(2, 33)
        ]
    );
}

#[test]
fn rejected_or_malformed_slices_never_reach_prefill() {
    for (ready, skip, status, fatal) in [
        (32, false, 1, false),
        (32, false, 9, true),
        (32, true, 0, true),
        (2, false, 0, true),
        (33, false, 0, true),
    ] {
        let (mut e, _, _) = engine(0);
        e.ready_at = ready;
        e.skip_cursor = skip;
        e.status = status;
        let b = backend(&e, false);
        assert!(
            submit(&b, request(1, &[IMAGE], 1))
                .recv_timeout(WAIT)
                .unwrap()
                .is_err()
        );
        assert_eq!(b.is_available(), !fatal);
        drop(b);
        let events = e.trace.into_inner().unwrap().events;
        assert!(!events.iter().any(|ev| matches!(ev, Event::Prefill(..))));
        if !fatal {
            assert_eq!(events.last(), Some(&Event::Cancel(1)));
        }
    }
}

#[test]
fn invalid_placeholder_counts_fail_before_binding() {
    let (e, _, _) = engine(0);
    let b = backend(&e, false);
    for (tokens, images) in [(vec![IMAGE], vec![]), (vec![42], vec![probe_image()])] {
        let mut req = request(1, &tokens, 1);
        req.images = images;
        let result = Backend::submit_async(
            b.clone(),
            DispatchTicket { _private: () },
            Arc::new(req),
            Arc::new(ProbeSink),
            None,
            Box::new(|_| {}),
        );
        assert!(matches!(result, Err(BackendError::Rejected(_))));
    }
    assert!(b.worker.lock().unwrap().is_none());
}

#[test]
fn opt_in_requires_scoped_vision_and_slice_symbol() {
    let lib = DlLibrary::open("libc.so.6").unwrap();
    assert!(lib.vision_slice(None, false, false).unwrap().is_none());
    assert!(
        lib.vision_slice(Some("0".as_ref()), true, true)
            .unwrap()
            .is_none()
    );
    assert!(lib.vision_slice(Some("yes".as_ref()), true, true).is_err());
    for (scoped, shard) in [(false, true), (true, false)] {
        assert!(
            lib.vision_slice(Some("1".as_ref()), scoped, shard)
                .unwrap_err()
                .contains("requires")
        );
    }
    assert!(
        lib.vision_slice(Some("1".as_ref()), true, true)
            .unwrap_err()
            .contains("hm_engine_vision_slice")
    );
}

#[test]
fn stale_duplicate_and_cross_owner_updates_do_not_advance_serial() {
    let mut s = VisionSchedule::default();
    assert!(!s.advance(1, 0, 0));
    assert!(!s.advance(1, 1, 2));
    assert!(s.advance(1, 1, 0));
    assert!(!s.advance(1, 1, 0));
    assert!(!s.advance(2, 2, 0));
    assert!(s.advance(1, 2, 0));
    s.clear();
    assert!(!s.advance(1, 1, 1));
    assert!(s.advance(2, 3, 1));
    assert!(!s.advance(2, 4, 1));
}

#[test]
fn arriving_image_yields_to_existing_decode() {
    let (mut e, paused, resume) = engine(0);
    e.pause_on_decode = true;
    let b = backend(&e, true);
    let text = submit(&b, request(4, &[17], 48));
    paused.recv_timeout(WAIT).unwrap();
    let img = submit(&b, request(7, &[IMAGE], 1));
    resume.send(()).unwrap();
    img.recv_timeout(WAIT).unwrap().unwrap();
    text.recv_timeout(WAIT).unwrap().unwrap();
    drop(b);
    let events = e.trace.into_inner().unwrap().events;
    let first = events
        .iter()
        .position(|ev| *ev == Event::Slice(2, 0))
        .unwrap();
    assert_eq!(events[first - 1], Event::Decode(1));
    for i in 0..32 {
        assert_eq!(events[first + 2 * i], Event::Slice(2, i as u64));
        if i < 31 {
            assert_eq!(events[first + 2 * i + 1], Event::Decode(1));
        }
    }
}

#[test]
fn purge_during_ring_staging_prevents_ready_attachment() {
    let (mut e, paused, resume) = engine(0);
    e.ready_at = 1;
    e.pause_on_stage = true;
    let b = backend(&e, true);
    let img = submit(&b, request(5, &[IMAGE], 1));
    paused.recv_timeout(WAIT).unwrap();
    let ack = queue_purge(&b, 5);
    resume.send(()).unwrap();
    assert!(ack.recv_timeout(WAIT).unwrap().ok);
    assert!(matches!(
        img.recv_timeout(WAIT).unwrap(),
        Err(BackendError::Cancelled)
    ));
    drop(b);
    assert_eq!(
        e.trace.into_inner().unwrap().events,
        [Event::Slice(1, 0), Event::Cancel(1), Event::Purge(5)]
    );
}

#[test]
fn revoked_sink_cannot_continue_encoding() {
    struct Live(AtomicBool);
    impl TokenSink for Live {
        fn emit(&self, _: u32, _: &str, _: u32, _: u32) -> bool {
            self.authorized()
        }
        fn authorized(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }
    let (e, paused, resume) = engine(2);
    let b = backend(&e, true);
    let sink = Arc::new(Live(AtomicBool::new(true)));
    let (tx, rx) = mpsc::channel();
    Backend::submit_async(
        b.clone(),
        DispatchTicket { _private: () },
        Arc::new(request(1, &[IMAGE], 1)),
        sink.clone(),
        None,
        Box::new(move |out| {
            let _ = tx.send(out.result);
        }),
    )
    .unwrap();
    paused.recv_timeout(WAIT).unwrap();
    sink.0.store(false, Ordering::Release);
    resume.send(()).unwrap();
    assert!(matches!(
        rx.recv_timeout(WAIT).unwrap(),
        Err(BackendError::Cancelled)
    ));
    drop(b);
    assert_eq!(
        e.trace.into_inner().unwrap().events,
        [Event::Slice(1, 0), Event::Slice(1, 1), Event::Cancel(1)]
    );
}
