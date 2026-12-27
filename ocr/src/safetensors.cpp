#include "safetensors.hpp"

namespace hm::ocr::st {

namespace {

hm::st::ParseOptions ocr_parse_options() {
    hm::st::ParseOptions opts{};
    opts.require_alignment = true;
    opts.check_overlap = true;
    opts.require_full_coverage = true;
    opts.require_nonempty = true;
    return opts;
}

hm_ocr_status_t map_status(hm::st::Status st) {
    switch (st) {
        case hm::st::Status::Ok: return HM_OCR_OK;
        case hm::st::Status::Io: return HM_OCR_ERR_IO;
        case hm::st::Status::Oom: return HM_OCR_ERR_OOM;
        case hm::st::Status::Numeric: return HM_OCR_ERR_NUMERIC;
        case hm::st::Status::Weights: return HM_OCR_ERR_WEIGHTS;
    }
    return HM_OCR_ERR_WEIGHTS;
}

} // namespace

hm_ocr_status_t read_header(std::string_view path, Header &out, std::string &err) {
    return map_status(hm::st::read_header_ex(path, out, ocr_parse_options(), err));
}

hm_ocr_status_t MappedFile::open(std::string_view path, bool mlock_pages, std::string &err) {
    return map_status(
        file_.open(path, ocr_parse_options(), mlock_pages, /*check_f32_finite=*/false, err));
}

} // namespace hm::ocr::st
