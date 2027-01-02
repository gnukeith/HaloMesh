use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void};
use std::mem::{offset_of, size_of};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use halomesh_control_plane::ocr::abi::{
    self, HmOcrCropInput, HmOcrCropStats, HmOcrLayoutModelInfo, HmOcrLayoutRegion,
    HmOcrLayoutVtable, HmOcrModelInfo, HmOcrReadiness,
};
use halomesh_control_plane::ocr::{
    NativeOcrConfig, NativeOcrEngine, NativeOcrSymbols, OcrCall, OcrCropRequest, OcrEngine,
    OcrEngineError, OcrExecution, OcrImage, OcrImageFormat, OcrParseRequest, OcrPrecision, OcrTask,
};

#[derive(Clone)]
struct MockRegion {
    text: Vec<u8>,
    tokens: Vec<i32>,
    stats: HmOcrCropStats,
    layout: HmOcrLayoutRegion,
}

struct MockResult {
    regions: Vec<MockRegion>,
}

struct MockEngine {
    _layout_present: bool,
}

#[derive(Clone)]
struct CapturedInput {
    struct_size: u32,
    task: c_int,
    format: c_int,
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: u32,
    max_new_tokens: u32,
    max_pixels_override: u32,
    flags: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegionMode {
    Default,
    Empty,
}

struct MockState {
    abi_version: u32,
    validate_status: c_int,
    open_status: c_int,
    info_status: c_int,
    parse_status: c_int,
    crop_status: c_int,
    purge_status: c_int,
    pacing_status: c_int,
    validate_info: HmOcrModelInfo,
    model_info: HmOcrModelInfo,
    last_cfg_layout_present: bool,
    last_engine_layout_present: bool,
    owners: Vec<u64>,
    last_timeout_ms: u32,
    parse_calls: usize,
    crop_calls: usize,
    crop_n: usize,
    purge_calls: usize,
    pacing_calls: Vec<(f32, u32)>,
    close_calls: usize,
    free_calls: usize,
    last_input: Option<CapturedInput>,
    region_mode: RegionMode,
    text_invalid_utf8: bool,
    negative_token: bool,
    generated_mismatch: bool,
    crop_empty: bool,
}

impl MockState {
    fn fresh() -> Self {
        let info = HmOcrModelInfo {
            file_size: 1_917_255_968,
            header_bytes: 78_488,
            payload_bytes: 1_917_177_472,
            total_tensors: 620,
            bf16_tensors: 620,
            preserved_tensors: 620,
            vision_layers: 27,
            vision_hidden: 1_152,
            llm_layers: 18,
            llm_hidden: 1_024,
            vocab_size: 103_424,
            min_pixels: 112_896,
            max_pixels: 1_003_520,
        };
        Self {
            abi_version: abi::HM_OCR_ABI_VERSION,
            validate_status: abi::HM_OCR_OK,
            open_status: abi::HM_OCR_OK,
            info_status: abi::HM_OCR_OK,
            parse_status: abi::HM_OCR_OK,
            crop_status: abi::HM_OCR_OK,
            purge_status: abi::HM_OCR_OK,
            pacing_status: abi::HM_OCR_OK,
            validate_info: info,
            model_info: info,
            last_cfg_layout_present: false,
            last_engine_layout_present: false,
            owners: Vec::new(),
            last_timeout_ms: 0,
            parse_calls: 0,
            crop_calls: 0,
            crop_n: 0,
            purge_calls: 0,
            pacing_calls: Vec::new(),
            close_calls: 0,
            free_calls: 0,
            last_input: None,
            region_mode: RegionMode::Default,
            text_invalid_utf8: false,
            negative_token: false,
            generated_mismatch: false,
            crop_empty: false,
        }
    }
}

thread_local! {
    static MOCK: RefCell<MockState> = RefCell::new(MockState::fresh());
}

fn with_mock<R>(f: impl FnOnce(&mut MockState) -> R) -> R {
    MOCK.with(|cell| f(&mut cell.borrow_mut()))
}

fn reset_mock() {
    with_mock(|state| *state = MockState::fresh());
}

fn default_region(
    reading_order: u32,
    class_id: u32,
    task: c_int,
    text: &[u8],
    tokens: &[i32],
) -> MockRegion {
    let stats = HmOcrCropStats {
        status: abi::HM_OCR_OK,
        resized_width: 28,
        resized_height: 28,
        grid_h: 2,
        grid_w: 2,
        visual_tokens: 2,
        prompt_tokens: 5,
        generated_tokens: tokens.len() as u32,
        spec_proposed: 0,
        spec_accepted: 0,
        spec_verify_steps: 0,
        hit_eos: 1,
        hit_max_tokens: 0,
        hit_repetition_guard: 0,
        _reserved: 0,
        vision_ms: 1.0,
        prefill_ms: 2.0,
        decode_ms: 3.0,
    };
    let layout = HmOcrLayoutRegion {
        reading_order,
        class_id,
        suggested_task: task,
        score: 0.8,
        bbox_xyxy: [1.0, 2.0, 3.0, 4.0],
        quad_xy: [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 1.0, 4.0],
        is_rectified: if reading_order == 0 { 1 } else { 0 },
        _reserved: [0; 3],
        rectified_rgb: std::ptr::null(),
        rectified_width: 0,
        rectified_height: 0,
        rectified_stride: 0,
    };
    MockRegion {
        text: text.to_vec(),
        tokens: tokens.to_vec(),
        stats,
        layout,
    }
}

fn make_parse_result() -> MockResult {
    let state_text_invalid = with_mock(|state| state.text_invalid_utf8);
    let state_negative = with_mock(|state| state.negative_token);
    let state_mismatch = with_mock(|state| state.generated_mismatch);
    let mode = with_mock(|state| state.region_mode);
    if mode == RegionMode::Empty {
        return MockResult {
            regions: Vec::new(),
        };
    }
    let text_a: Vec<u8> = if state_text_invalid {
        vec![0xFF, 0xFE]
    } else {
        b"first".to_vec()
    };
    let mut tokens_a = vec![1i32];
    if state_negative {
        tokens_a[0] = -1;
    }
    let mut region_a = default_region(0, 2, abi::HM_OCR_TASK_OCR, &text_a, &tokens_a);
    let mut region_b = default_region(1, 5, abi::HM_OCR_TASK_TABLE, b"second", &[2]);
    if state_mismatch {
        region_a.stats.generated_tokens = 9;
        region_b.stats.generated_tokens = 9;
    }
    // Return out of reading order; the adapter must sort.
    std::mem::swap(&mut region_a, &mut region_b);
    MockResult {
        regions: vec![region_b, region_a],
    }
}

fn make_crop_result() -> MockResult {
    let empty = with_mock(|state| state.crop_empty);
    if empty {
        return MockResult {
            regions: Vec::new(),
        };
    }
    let text_invalid = with_mock(|state| state.text_invalid_utf8);
    let negative = with_mock(|state| state.negative_token);
    let mismatch = with_mock(|state| state.generated_mismatch);
    let text: Vec<u8> = if text_invalid {
        vec![0xFF, 0xFE]
    } else {
        "crop text ✓".as_bytes().to_vec()
    };
    let tokens = if negative { vec![10, -1] } else { vec![10, 11] };
    let mut region = default_region(0, 0, abi::HM_OCR_TASK_OCR, &text, &tokens);
    region.stats.visual_tokens = 3;
    region.stats.prompt_tokens = 16;
    if mismatch {
        region.stats.generated_tokens = 5;
    }
    MockResult {
        regions: vec![region],
    }
}

fn capture_input(input: &HmOcrCropInput) -> CapturedInput {
    let data = if input.data.is_null() || input.data_len == 0 {
        Vec::new()
    } else {
        // SAFETY: mock test passes a live buffer with `data_len` bytes.
        unsafe { std::slice::from_raw_parts(input.data, input.data_len) }.to_vec()
    };
    CapturedInput {
        struct_size: input.struct_size,
        task: input.task,
        format: input.format,
        data,
        width: input.width,
        height: input.height,
        stride: input.stride_bytes,
        max_new_tokens: input.max_new_tokens,
        max_pixels_override: input.max_pixels_override,
        flags: input.flags,
    }
}

unsafe extern "C" fn mock_abi_version() -> u32 {
    with_mock(|state| state.abi_version)
}

unsafe extern "C" fn mock_status_string(_status: c_int) -> *const c_char {
    c"mock-status".as_ptr()
}

unsafe extern "C" fn mock_validate_model(
    _dir: *const c_char,
    info: *mut HmOcrModelInfo,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if info.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_mock(|state| {
        // SAFETY: caller supplied a valid out pointer.
        unsafe { *info = state.validate_info };
        state.validate_status
    })
}

unsafe extern "C" fn mock_open(
    cfg: *const abi::HmOcrConfig,
    out: *mut *mut abi::HmOcrEngine,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if cfg.is_null() || out.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    // SAFETY: caller supplied a valid config pointer.
    let cfg = unsafe { &*cfg };
    if cfg.abi_version != abi::HM_OCR_ABI_VERSION
        || cfg.struct_size != size_of::<abi::HmOcrConfig>() as u32
        || cfg.recognition_model_dir.is_null()
    {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_mock(|state| {
        state.last_cfg_layout_present = !cfg.layout.is_null();
        if state.open_status != abi::HM_OCR_OK {
            return state.open_status;
        }
        let layout_present = !cfg.layout.is_null();
        state.last_engine_layout_present = layout_present;
        let engine = Box::new(MockEngine {
            _layout_present: layout_present,
        });
        // SAFETY: out is valid; opaque pointer round-trips through mock_close.
        unsafe { *out = Box::into_raw(engine) as *mut abi::HmOcrEngine };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_close(engine: *mut abi::HmOcrEngine) {
    if engine.is_null() {
        return;
    }
    // SAFETY: pointer came from mock_open.
    let _ = unsafe { Box::from_raw(engine as *mut MockEngine) };
    with_mock(|state| state.close_calls += 1);
}

unsafe extern "C" fn mock_model_info(
    engine: *const abi::HmOcrEngine,
    out: *mut HmOcrModelInfo,
) -> c_int {
    if engine.is_null() || out.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_mock(|state| {
        if state.info_status != abi::HM_OCR_OK {
            return state.info_status;
        }
        // SAFETY: out is valid.
        unsafe { *out = state.model_info };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_set_pacing(
    _engine: *mut abi::HmOcrEngine,
    dram_cap_gbps: f32,
    active_dp_workers: u32,
) -> c_int {
    with_mock(|state| {
        state.pacing_calls.push((dram_cap_gbps, active_dp_workers));
        state.pacing_status
    })
}

unsafe extern "C" fn mock_recognize_crops(
    engine: *mut abi::HmOcrEngine,
    owner_id: u64,
    crops: *const HmOcrCropInput,
    n_crops: usize,
    timeout_ms: u32,
    out_result: *mut *mut abi::HmOcrResult,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if engine.is_null() || crops.is_null() || out_result.is_null() || owner_id == 0 || n_crops == 0
    {
        return abi::HM_OCR_ERR_INVALID;
    }
    // SAFETY: caller supplied valid crop array/out pointer.
    let input = unsafe { &*crops };
    let captured = capture_input(input);
    let result = Box::new(make_crop_result());
    with_mock(|state| {
        state.owners.push(owner_id);
        state.crop_calls += 1;
        state.crop_n = n_crops;
        state.last_timeout_ms = timeout_ms;
        state.last_input = Some(captured);
        if state.crop_status != abi::HM_OCR_OK {
            return state.crop_status;
        }
        // SAFETY: out_result is valid; opaque pointer round-trips through result helpers.
        unsafe { *out_result = Box::into_raw(result) as *mut abi::HmOcrResult };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_parse_page(
    engine: *mut abi::HmOcrEngine,
    owner_id: u64,
    page_image: *const HmOcrCropInput,
    timeout_ms: u32,
    out_result: *mut *mut abi::HmOcrResult,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if engine.is_null() || page_image.is_null() || out_result.is_null() || owner_id == 0 {
        return abi::HM_OCR_ERR_INVALID;
    }
    // SAFETY: caller supplied valid page/out pointers.
    let input = unsafe { &*page_image };
    let captured = capture_input(input);
    let result = Box::new(make_parse_result());
    with_mock(|state| {
        state.owners.push(owner_id);
        state.parse_calls += 1;
        state.last_timeout_ms = timeout_ms;
        state.last_input = Some(captured);
        if state.parse_status != abi::HM_OCR_OK {
            return state.parse_status;
        }
        // SAFETY: out_result is valid; opaque pointer round-trips through result helpers.
        unsafe { *out_result = Box::into_raw(result) as *mut abi::HmOcrResult };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_purge_owner(
    engine: *mut abi::HmOcrEngine,
    owner_id: u64,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if engine.is_null() || owner_id == 0 {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_mock(|state| {
        state.owners.push(owner_id);
        state.purge_calls += 1;
        state.purge_status
    })
}

unsafe fn result_ref<'a>(res: *const abi::HmOcrResult) -> Option<&'a MockResult> {
    if res.is_null() {
        None
    } else {
        // SAFETY: pointers round-trip from the mock result factory.
        Some(unsafe { &*(res as *const MockResult) })
    }
}

unsafe extern "C" fn mock_result_count(res: *const abi::HmOcrResult) -> usize {
    // SAFETY: res is either null or a mock result pointer.
    unsafe { result_ref(res) }.map_or(0, |result| result.regions.len())
}

unsafe extern "C" fn mock_result_text(
    res: *const abi::HmOcrResult,
    index: usize,
    out_utf8: *mut *const c_char,
    out_len: *mut usize,
) -> c_int {
    if out_utf8.is_null() || out_len.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    // SAFETY: result pointer from factory.
    let Some(result) = (unsafe { result_ref(res) }) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    let Some(region) = result.regions.get(index) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    // SAFETY: output pointers validated above; region text lives in the boxed result.
    unsafe {
        *out_utf8 = region.text.as_ptr() as *const c_char;
        *out_len = region.text.len();
    }
    abi::HM_OCR_OK
}

unsafe extern "C" fn mock_result_tokens(
    res: *const abi::HmOcrResult,
    index: usize,
    out_ids: *mut *const i32,
    out_count: *mut usize,
) -> c_int {
    if out_ids.is_null() || out_count.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    let Some(result) = (unsafe { result_ref(res) }) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    let Some(region) = result.regions.get(index) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    // SAFETY: output pointers validated; token vector lives in the boxed result.
    unsafe {
        *out_ids = region.tokens.as_ptr();
        *out_count = region.tokens.len();
    }
    abi::HM_OCR_OK
}

unsafe extern "C" fn mock_result_stats(
    res: *const abi::HmOcrResult,
    index: usize,
    out_stats: *mut HmOcrCropStats,
) -> c_int {
    if out_stats.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    let Some(result) = (unsafe { result_ref(res) }) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    let Some(region) = result.regions.get(index) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    // SAFETY: out_stats validated above.
    unsafe { *out_stats = region.stats };
    abi::HM_OCR_OK
}

unsafe extern "C" fn mock_result_region(
    res: *const abi::HmOcrResult,
    index: usize,
    out_region: *mut HmOcrLayoutRegion,
) -> c_int {
    if out_region.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    let Some(result) = (unsafe { result_ref(res) }) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    let Some(region) = result.regions.get(index) else {
        return abi::HM_OCR_ERR_INVALID;
    };
    // SAFETY: out_region validated above.
    unsafe { *out_region = region.layout };
    abi::HM_OCR_OK
}

unsafe extern "C" fn mock_result_free(res: *mut abi::HmOcrResult) {
    if res.is_null() {
        return;
    }
    // SAFETY: pointer came from Box::into_raw in mock_parse_page/mock_recognize_crops.
    let _ = unsafe { Box::from_raw(res as *mut MockResult) };
    with_mock(|state| state.free_calls += 1);
}

fn symbols() -> NativeOcrSymbols {
    NativeOcrSymbols {
        abi_version: mock_abi_version,
        status_string: mock_status_string,
        validate_model: mock_validate_model,
        open: mock_open,
        close: mock_close,
        model_info: mock_model_info,
        readiness: mock_readiness,
        set_pacing: mock_set_pacing,
        recognize_crops: mock_recognize_crops,
        parse_page: mock_parse_page,
        purge_owner: mock_purge_owner,
        result_count: mock_result_count,
        result_text: mock_result_text,
        result_tokens: mock_result_tokens,
        result_stats: mock_result_stats,
        result_region: mock_result_region,
        result_free: mock_result_free,
    }
}

unsafe extern "C" fn dummy_detect(
    _ctx: *mut c_void,
    _owner_id: u64,
    _rgb: *const u8,
    _width: u32,
    _height: u32,
    _stride_bytes: u32,
    _timeout_ms: u32,
    _out_regions: *mut *const HmOcrLayoutRegion,
    _out_count: *mut usize,
    _out_token: *mut *mut c_void,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    abi::HM_OCR_ERR_INVALID
}

unsafe extern "C" fn dummy_release(_ctx: *mut c_void, _token: *mut c_void) {}

unsafe extern "C" fn dummy_purge_owner(
    _ctx: *mut c_void,
    _owner_id: u64,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    abi::HM_OCR_OK
}

unsafe extern "C" fn mock_readiness(
    engine: *const abi::HmOcrEngine,
    out: *mut HmOcrReadiness,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if engine.is_null() || out.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_mock(|state| {
        // SAFETY: out is valid.
        unsafe {
            *out = HmOcrReadiness {
                abi_version: abi::HM_OCR_ABI_VERSION,
                struct_size: size_of::<HmOcrReadiness>() as u32,
                recognition_ready: 1,
                layout_attached: 1,
                layout_ready: 1,
                _reserved: 0,
                recognition: state.model_info,
                layout: HmOcrLayoutModelInfo {
                    file_size: 1_500_000_000,
                    header_bytes: 100_000,
                    payload_bytes: 1_499_900_000,
                    total_tensors: 931,
                    f32_tensors: 889,
                    i64_tensors: 42,
                    active_f32_tensors: 858,
                    dead_f32_tensors: 31,
                    input_height: 800,
                    input_width: 800,
                    num_classes: 25,
                    num_queries: 300,
                    num_coords: 10,
                },
            };
        }
        abi::HM_OCR_OK
    })
}

fn layout_vtable() -> HmOcrLayoutVtable {
    HmOcrLayoutVtable {
        abi_version: abi::HM_OCR_ABI_VERSION,
        struct_size: size_of::<HmOcrLayoutVtable>() as u32,
        ctx: std::ptr::null_mut(),
        detect_page: Some(dummy_detect),
        release_regions: Some(dummy_release),
        purge_owner: Some(dummy_purge_owner),
    }
}

fn config() -> NativeOcrConfig {
    NativeOcrConfig {
        recognition_model_dir: "/tmp/mock-model".to_owned(),
        dp_workers: 2,
        threads_per_worker: 4,
        ..Default::default()
    }
}

fn engine_with_layout(layout: Option<HmOcrLayoutVtable>) -> NativeOcrEngine {
    NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), layout).expect("mock engine")
}

fn parse_call() -> (AtomicBool, Instant) {
    (
        AtomicBool::new(false),
        Instant::now() + Duration::from_secs(10),
    )
}

#[test]
fn ffi_layout_matches_paired_header() {
    assert_eq!(abi::HM_OCR_ABI_VERSION, 1);
    assert_eq!(abi::HM_OCR_OK, 0);
    assert_eq!(abi::HM_OCR_ERR_INVALID, -1);
    assert_eq!(abi::HM_OCR_ERR_IO, -2);
    assert_eq!(abi::HM_OCR_ERR_WEIGHTS, -3);
    assert_eq!(abi::HM_OCR_ERR_MODEL, -4);
    assert_eq!(abi::HM_OCR_ERR_OOM, -5);
    assert_eq!(abi::HM_OCR_ERR_NUMERIC, -6);
    assert_eq!(abi::HM_OCR_ERR_TIMEOUT, -7);
    assert_eq!(abi::HM_OCR_ERR_CANCELLED, -8);
    assert_eq!(abi::HM_OCR_ERR_UNSUPPORTED, -9);
    assert_eq!(abi::HM_OCR_ERR_LAYOUT, -10);
    assert_eq!(abi::HM_OCR_ERR_BUSY, -11);
    assert_eq!(abi::HM_OCR_ERR_PURGE, -12);
    assert_eq!(abi::HM_OCR_TASK_OCR, 0);
    assert_eq!(abi::HM_OCR_TASK_SEAL, 5);
    assert_eq!(abi::HM_OCR_PIXFMT_RGB8, 0);
    assert_eq!(abi::HM_OCR_PIXFMT_ENCODED, 1);
    assert_eq!(abi::HM_OCR_SPOTTING_MAX_PIXELS, 1_605_632);
    assert_eq!(abi::HM_OCR_MAX_SPEC_DRAFT_K, 16);
    assert_eq!(abi::HM_OCR_FLAG_BATCH_DECODE, 1 << 3);

    assert_eq!(size_of::<HmOcrLayoutRegion>(), 96);
    assert_eq!(offset_of!(HmOcrLayoutRegion, reading_order), 0);
    assert_eq!(offset_of!(HmOcrLayoutRegion, class_id), 4);
    assert_eq!(offset_of!(HmOcrLayoutRegion, suggested_task), 8);
    assert_eq!(offset_of!(HmOcrLayoutRegion, score), 12);
    assert_eq!(offset_of!(HmOcrLayoutRegion, bbox_xyxy), 16);
    assert_eq!(offset_of!(HmOcrLayoutRegion, quad_xy), 32);
    assert_eq!(offset_of!(HmOcrLayoutRegion, is_rectified), 64);
    assert_eq!(offset_of!(HmOcrLayoutRegion, rectified_rgb), 72);
    assert_eq!(offset_of!(HmOcrLayoutRegion, rectified_width), 80);
    assert_eq!(offset_of!(HmOcrLayoutRegion, rectified_stride), 88);

    assert_eq!(size_of::<HmOcrLayoutVtable>(), 40);
    assert_eq!(offset_of!(HmOcrLayoutVtable, ctx), 8);
    assert_eq!(offset_of!(HmOcrLayoutVtable, detect_page), 16);
    assert_eq!(offset_of!(HmOcrLayoutVtable, release_regions), 24);
    assert_eq!(offset_of!(HmOcrLayoutVtable, purge_owner), 32);

    assert_eq!(size_of::<abi::HmOcrConfig>(), 64);
    assert_eq!(offset_of!(abi::HmOcrConfig, recognition_model_dir), 8);
    assert_eq!(offset_of!(abi::HmOcrConfig, dp_workers), 16);
    assert_eq!(offset_of!(abi::HmOcrConfig, max_in_flight_crops), 24);
    assert_eq!(offset_of!(abi::HmOcrConfig, min_pixels), 28);
    assert_eq!(offset_of!(abi::HmOcrConfig, flags), 44);
    assert_eq!(offset_of!(abi::HmOcrConfig, speculative_draft_k), 48);
    assert_eq!(offset_of!(abi::HmOcrConfig, dram_cap_gbps), 52);
    assert_eq!(offset_of!(abi::HmOcrConfig, layout), 56);

    assert_eq!(size_of::<HmOcrModelInfo>(), 64);
    assert_eq!(offset_of!(HmOcrModelInfo, file_size), 0);
    assert_eq!(offset_of!(HmOcrModelInfo, payload_bytes), 16);
    assert_eq!(offset_of!(HmOcrModelInfo, total_tensors), 24);
    assert_eq!(offset_of!(HmOcrModelInfo, bf16_tensors), 28);
    assert_eq!(offset_of!(HmOcrModelInfo, preserved_tensors), 32);
    assert_eq!(offset_of!(HmOcrModelInfo, max_pixels), 60);

    assert_eq!(size_of::<HmOcrLayoutModelInfo>(), 64);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, file_size), 0);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, payload_bytes), 16);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, total_tensors), 24);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, active_f32_tensors), 36);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, input_height), 44);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, num_classes), 52);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, num_queries), 56);
    assert_eq!(offset_of!(HmOcrLayoutModelInfo, num_coords), 60);

    assert_eq!(size_of::<HmOcrReadiness>(), 152);
    assert_eq!(offset_of!(HmOcrReadiness, abi_version), 0);
    assert_eq!(offset_of!(HmOcrReadiness, struct_size), 4);
    assert_eq!(offset_of!(HmOcrReadiness, recognition_ready), 8);
    assert_eq!(offset_of!(HmOcrReadiness, layout_attached), 12);
    assert_eq!(offset_of!(HmOcrReadiness, layout_ready), 16);
    assert_eq!(offset_of!(HmOcrReadiness, _reserved), 20);
    assert_eq!(offset_of!(HmOcrReadiness, recognition), 24);
    assert_eq!(offset_of!(HmOcrReadiness, layout), 88);

    assert_eq!(size_of::<HmOcrCropInput>(), 56);
    assert_eq!(offset_of!(HmOcrCropInput, struct_size), 0);
    assert_eq!(offset_of!(HmOcrCropInput, task), 4);
    assert_eq!(offset_of!(HmOcrCropInput, format), 8);
    assert_eq!(offset_of!(HmOcrCropInput, data), 16);
    assert_eq!(offset_of!(HmOcrCropInput, data_len), 24);
    assert_eq!(offset_of!(HmOcrCropInput, width), 32);
    assert_eq!(offset_of!(HmOcrCropInput, stride_bytes), 40);
    assert_eq!(offset_of!(HmOcrCropInput, max_pixels_override), 48);
    assert_eq!(offset_of!(HmOcrCropInput, flags), 52);

    assert_eq!(size_of::<HmOcrCropStats>(), 72);
    assert_eq!(offset_of!(HmOcrCropStats, status), 0);
    assert_eq!(offset_of!(HmOcrCropStats, visual_tokens), 20);
    assert_eq!(offset_of!(HmOcrCropStats, prompt_tokens), 24);
    assert_eq!(offset_of!(HmOcrCropStats, generated_tokens), 28);
    assert_eq!(offset_of!(HmOcrCropStats, spec_verify_steps), 40);
    assert_eq!(offset_of!(HmOcrCropStats, hit_eos), 44);
    assert_eq!(offset_of!(HmOcrCropStats, _reserved), 47);
    assert_eq!(offset_of!(HmOcrCropStats, vision_ms), 48);
    assert_eq!(offset_of!(HmOcrCropStats, prefill_ms), 56);
    assert_eq!(offset_of!(HmOcrCropStats, decode_ms), 64);
}

#[test]
fn native_adapter_status_and_layout_fail_closed() {
    reset_mock();
    let (cancel, deadline) = parse_call();
    let image = OcrImage {
        bytes: &[0x89, b'P', b'N', b'G'],
        format: OcrImageFormat::Png,
        width: 10,
        height: 20,
    };

    // No layout provider: page parse fails closed before touching C.
    let engine = engine_with_layout(None);
    let caps = engine.capabilities();
    assert!(caps.available);
    assert_eq!(caps.execution, OcrExecution::Cpu);
    assert_eq!(caps.layout_precision, OcrPrecision::F32);
    assert_eq!(caps.recognition_precision, OcrPrecision::Bf16);
    assert!(caps.native_weights);
    assert!(caps.purge_supported);
    assert!(!caps.layout_attached);
    let call = OcrCall {
        owner: 5,
        scope_hash: 9,
        request_id: 1,
        cancel: &cancel,
        deadline,
    };
    let request = OcrParseRequest {
        model: "native-ocr",
        task: OcrTask::Ocr,
        image,
        max_new_tokens: 8,
    };
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::LayoutUnavailable)
    );
    assert_eq!(with_mock(|state| state.parse_calls), 0);
    assert!(!with_mock(|state| state.last_cfg_layout_present));

    // Crop still works without a layout provider, with exact struct fields.
    let crop_request = OcrCropRequest {
        model: "native-ocr",
        task: OcrTask::Table,
        image,
        max_new_tokens: 7,
    };
    let crop = engine.recognize_crop(&call, &crop_request).expect("crop");
    assert_eq!(crop.text, "crop text ✓");
    assert_eq!(crop.token_ids, vec![10, 11]);
    assert_eq!(crop.usage.visual_tokens, 3);
    assert_eq!(crop.usage.input_tokens, 16);
    assert_eq!(crop.usage.output_tokens, 2);
    with_mock(|state| {
        assert_eq!(state.owners, vec![5]);
        assert_eq!(state.crop_calls, 1);
        assert_eq!(state.crop_n, 1);
        let input = state.last_input.clone().expect("captured input");
        assert_eq!(input.struct_size, 56);
        assert_eq!(input.task, abi::HM_OCR_TASK_TABLE);
        assert_eq!(input.format, abi::HM_OCR_PIXFMT_ENCODED);
        assert_eq!(input.data, image.bytes);
        assert_eq!((input.width, input.height), (0, 0));
        assert_eq!(input.stride, 0);
        assert_eq!(input.max_new_tokens, 7);
        assert_eq!(input.max_pixels_override, 0);
        assert_eq!(input.flags, 0);
        assert_eq!(state.free_calls, 1);
    });
    let spotting_request = OcrCropRequest {
        model: "native-ocr",
        task: OcrTask::Spotting,
        image,
        max_new_tokens: 8,
    };
    let _ = engine
        .recognize_crop(&call, &spotting_request)
        .expect("spotting");
    assert_eq!(
        with_mock(|state| state
            .last_input
            .as_ref()
            .map(|input| input.max_pixels_override)),
        Some(abi::HM_OCR_SPOTTING_MAX_PIXELS)
    );

    // Owner zero is rejected by the control-plane side before any C call.
    let crop_calls_before_zero = with_mock(|state| state.crop_calls);
    let zero_owner = OcrCall {
        owner: 0,
        scope_hash: call.scope_hash,
        request_id: call.request_id,
        cancel: call.cancel,
        deadline: call.deadline,
    };
    assert_eq!(
        engine.recognize_crop(&zero_owner, &crop_request),
        Err(OcrEngineError::InvalidRequest)
    );
    assert_eq!(with_mock(|state| state.crop_calls), crop_calls_before_zero);

    // Layout attached: C layout statuses fail closed, never falling back to crops.
    let engine = engine_with_layout(Some(layout_vtable()));
    assert!(engine.capabilities().layout_attached);
    assert!(with_mock(|state| state.last_cfg_layout_present));
    assert!(with_mock(|state| state.last_engine_layout_present));
    for status in [abi::HM_OCR_ERR_LAYOUT, abi::HM_OCR_ERR_UNSUPPORTED] {
        with_mock(|state| state.parse_status = status);
        assert_eq!(
            engine.parse_page(&call, &request),
            Err(OcrEngineError::LayoutUnavailable),
            "status {status}"
        );
    }
    let crop_calls_before = with_mock(|state| state.crop_calls);
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::LayoutUnavailable)
    );
    assert_eq!(with_mock(|state| state.crop_calls), crop_calls_before);
    assert_eq!(with_mock(|state| state.parse_calls), 3);

    with_mock(|state| state.parse_status = abi::HM_OCR_ERR_TIMEOUT);
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::Cancelled)
    );
    with_mock(|state| state.parse_status = abi::HM_OCR_ERR_CANCELLED);
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::Cancelled)
    );
    with_mock(|state| state.parse_status = abi::HM_OCR_ERR_NUMERIC);
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::Failed)
    );
    with_mock(|state| state.parse_status = abi::HM_OCR_ERR_IO);
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::Unavailable)
    );
    // Any nonzero status is an error, including positive values.
    with_mock(|state| state.parse_status = 9);
    assert_eq!(
        engine.parse_page(&call, &request),
        Err(OcrEngineError::Failed)
    );
    with_mock(|state| state.parse_status = abi::HM_OCR_OK);

    with_mock(|state| state.crop_status = 9);
    assert_eq!(
        engine.recognize_crop(&call, &crop_request),
        Err(OcrEngineError::Failed)
    );
    with_mock(|state| state.crop_status = abi::HM_OCR_ERR_UNSUPPORTED);
    assert_eq!(
        engine.recognize_crop(&call, &crop_request),
        Err(OcrEngineError::InvalidRequest)
    );
    with_mock(|state| state.crop_status = abi::HM_OCR_ERR_LAYOUT);
    assert_eq!(
        engine.recognize_crop(&call, &crop_request),
        Err(OcrEngineError::LayoutUnavailable)
    );
    with_mock(|state| state.crop_status = abi::HM_OCR_OK);

    // Purge: nonzero owner, exact ack, every nonzero status fails closed.
    let ack = engine.purge_owner(7, &[11, 13]).expect("purge");
    assert_eq!(ack.owner, 7);
    assert_eq!(ack.scopes, vec![11, 13]);
    assert!(ack.scrubbed);
    assert_eq!(
        engine.purge_owner(0, &[1]),
        Err(OcrEngineError::InvalidRequest)
    );
    with_mock(|state| state.purge_status = abi::HM_OCR_ERR_PURGE);
    assert_eq!(engine.purge_owner(7, &[11]), Err(OcrEngineError::Failed));
    with_mock(|state| state.purge_status = 2);
    assert_eq!(engine.purge_owner(7, &[11]), Err(OcrEngineError::Failed));
    with_mock(|state| state.purge_status = abi::HM_OCR_OK);

    // Pacing and model metadata.
    engine.set_pacing(2.5, 3).expect("pacing");
    assert_eq!(
        with_mock(|state| state.pacing_calls.clone()),
        vec![(2.5, 3)]
    );
    assert!(matches!(
        engine.set_pacing(f32::NAN, 0),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    assert_eq!(engine.model_info().total_tensors, 620);
    with_mock(|state| state.pacing_status = 4);
    assert!(matches!(
        engine.set_pacing(1.0, 1),
        Err(halomesh_control_plane::ocr::NativeOcrError::EngineStatus(4))
    ));

    let closes_before = with_mock(|state| state.close_calls);
    drop(engine);
    assert_eq!(with_mock(|state| state.close_calls), closes_before + 1);
}

#[test]
fn native_adapter_open_rejects_abi_model_and_config_violations() {
    reset_mock();
    with_mock(|state| state.abi_version = 2);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::AbiVersion {
            expected: 1,
            actual: 2
        })
    ));
    reset_mock();
    with_mock(|state| state.validate_status = abi::HM_OCR_ERR_MODEL);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::EngineStatus(
            -4
        ))
    ));
    reset_mock();
    with_mock(|state| state.validate_info.bf16_tensors = 619);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::ModelContract(
            _
        ))
    ));
    reset_mock();
    with_mock(|state| state.validate_info.preserved_tensors = 619);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::ModelContract(
            _
        ))
    ));
    reset_mock();
    with_mock(|state| state.open_status = abi::HM_OCR_ERR_WEIGHTS);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::Open(-3))
    ));
    reset_mock();
    with_mock(|state| state.info_status = abi::HM_OCR_ERR_BUSY);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::ModelInfo(-11))
    ));
    reset_mock();
    with_mock(|state| state.model_info.preserved_tensors = 0);
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::ModelContract(
            _
        ))
    ));

    let mut bad_layout = layout_vtable();
    bad_layout.detect_page = None;
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), Some(bad_layout)),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    let mut missing_purge = layout_vtable();
    missing_purge.purge_owner = None;
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", config(), Some(missing_purge)),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "bad\nmodel", config(), None),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    let mut bad_cfg = config();
    bad_cfg.recognition_model_dir.clear();
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", bad_cfg, None),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    let mut bad_cfg = config();
    bad_cfg.speculative_draft_k = 17;
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", bad_cfg, None),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    let mut bad_cfg = config();
    bad_cfg.flags = 1 << 30;
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", bad_cfg, None),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    reset_mock();
    let mut batch_cfg = config();
    batch_cfg.flags = abi::HM_OCR_FLAG_BATCH_DECODE;
    NativeOcrEngine::from_symbols(symbols(), "native-ocr", batch_cfg, None)
        .expect("batch decode flag matches halomesh_ocr.h");
    let mut conflicting = config();
    conflicting.flags = abi::HM_OCR_FLAG_BATCH_DECODE | abi::HM_OCR_FLAG_ENABLE_SPECULATIVE;
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", conflicting, None),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
    let mut bad_cfg = config();
    bad_cfg.dram_cap_gbps = f32::NAN;
    assert!(matches!(
        NativeOcrEngine::from_symbols(symbols(), "native-ocr", bad_cfg, None),
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            _
        ))
    ));
}

#[test]
fn native_adapter_extracts_page_and_rejects_bad_results() {
    reset_mock();
    let engine = engine_with_layout(Some(layout_vtable()));
    let (cancel, deadline) = parse_call();
    let call = OcrCall {
        owner: 12,
        scope_hash: 34,
        request_id: 56,
        cancel: &cancel,
        deadline,
    };
    let image = OcrImage {
        bytes: &[1, 2, 3, 4],
        format: OcrImageFormat::Png,
        width: 10,
        height: 10,
    };
    let request = OcrParseRequest {
        model: "native-ocr",
        task: OcrTask::Ocr,
        image,
        max_new_tokens: 8,
    };
    let page = engine.parse_page(&call, &request).expect("page");
    assert_eq!(page.regions.len(), 2);
    assert_eq!(page.regions[0].reading_order, 0);
    assert_eq!(page.regions[0].class_id, 2);
    assert_eq!(page.regions[0].suggested_task, OcrTask::Ocr);
    assert!(page.regions[0].is_rectified);
    assert_eq!(page.regions[0].text, "first");
    assert_eq!(page.regions[0].token_ids, vec![1]);
    assert_eq!(page.regions[1].reading_order, 1);
    assert_eq!(page.regions[1].suggested_task, OcrTask::Table);
    assert_eq!(page.regions[1].text, "second");
    assert_eq!(page.markdown, "first\n\nsecond");
    assert_eq!(page.usage.visual_tokens, 4);
    assert_eq!(page.usage.input_tokens, 10);
    assert_eq!(page.usage.output_tokens, 2);
    assert_eq!(with_mock(|state| state.free_calls), 1);

    // Empty page is valid layout output.
    with_mock(|state| state.region_mode = RegionMode::Empty);
    let page = engine.parse_page(&call, &request).expect("empty page");
    assert!(page.regions.is_empty());
    assert_eq!(page.markdown, "");
    assert_eq!(with_mock(|state| state.free_calls), 2);

    // Result shape validation fails closed and still frees the result.
    with_mock(|state| state.region_mode = RegionMode::Default);
    let mutators: [fn(&mut MockState); 3] = [
        |state| state.text_invalid_utf8 = true,
        |state| state.negative_token = true,
        |state| state.generated_mismatch = true,
    ];
    for configure in mutators {
        reset_mock();
        let engine = engine_with_layout(Some(layout_vtable()));
        let (cancel, deadline) = parse_call();
        let call = OcrCall {
            owner: 12,
            scope_hash: 34,
            request_id: 56,
            cancel: &cancel,
            deadline,
        };
        let request = OcrParseRequest {
            model: "native-ocr",
            task: OcrTask::Ocr,
            image,
            max_new_tokens: 8,
        };
        with_mock(configure);
        assert_eq!(
            engine.parse_page(&call, &request),
            Err(OcrEngineError::Failed)
        );
        assert_eq!(with_mock(|state| state.free_calls), 1);
    }

    reset_mock();
    let engine = engine_with_layout(Some(layout_vtable()));
    let crop_request = OcrCropRequest {
        model: "native-ocr",
        task: OcrTask::Ocr,
        image,
        max_new_tokens: 8,
    };
    let (cancel, deadline) = parse_call();
    let call = OcrCall {
        owner: 12,
        scope_hash: 34,
        request_id: 57,
        cancel: &cancel,
        deadline,
    };
    with_mock(|state| state.crop_empty = true);
    assert_eq!(
        engine.recognize_crop(&call, &crop_request),
        Err(OcrEngineError::Failed)
    );
    assert_eq!(with_mock(|state| state.free_calls), 1);
}
