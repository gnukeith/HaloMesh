#include "safetensors.hpp"

namespace hm::layout {

namespace {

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

std::string format_shape(const std::vector<uint64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

} // namespace

void SafeTensorsFile::close() noexcept {
    tensors_.clear();
    file_.close();
    f32_count_ = 0;
    i64_count_ = 0;
}

hm_ocr_status_t SafeTensorsFile::open(std::string_view path, bool check_f32_finite,
                                      std::string &err) {
    close();
    hm::st::ParseOptions opts{};
    opts.min_file_size = 16;
    opts.allowed_dtypes = hm::st::kDtypeF32 | hm::st::kDtypeI64;
    opts.require_alignment = true;
    opts.check_overlap = true;
    opts.require_end_matches_payload = true;
    opts.require_nonempty = true;
    opts.strict_metadata_object = true;
    opts.json_max_depth = 64;

    const hm::st::Status st = file_.open(path, opts, /*mlock_pages=*/false, check_f32_finite, err);
    if (st != hm::st::Status::Ok) {
        close();
        return map_status(st);
    }

    const hm::st::Header &hdr = file_.header();
    tensors_.reserve(hdr.tensors.size() * 2 + 1);
    for (const auto &[name, info] : hdr.tensors) {
        TensorView tv;
        if (info.dtype == "F32") {
            tv.dtype = DType::F32;
            ++f32_count_;
        } else {
            tv.dtype = DType::I64;
            ++i64_count_;
        }
        tv.shape = info.shape;
        tv.begin = info.begin;
        tv.end = info.end;
        tv.elements = info.elements;
        tv.data = file_.raw_data(info);
        tensors_.emplace(name, std::move(tv));
    }
    return HM_OCR_OK;
}

const TensorView *SafeTensorsFile::find(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
}

hm_ocr_status_t SafeTensorsFile::require_f32(std::string_view name,
                                             const std::vector<uint64_t> &expected_shape,
                                             const TensorView **out,
                                             std::string &err) const {
    const TensorView *tv = find(name);
    if (!tv) {
        err = "missing required F32 tensor: " + std::string(name);
        return HM_OCR_ERR_WEIGHTS;
    }
    if (tv->dtype != DType::F32) {
        err = "tensor " + std::string(name) + " is not F32";
        return HM_OCR_ERR_WEIGHTS;
    }
    if (tv->shape != expected_shape) {
        err = "tensor shape mismatch for " + std::string(name) + ": got " + format_shape(tv->shape) +
              ", expected " + format_shape(expected_shape);
        return HM_OCR_ERR_WEIGHTS;
    }
    *out = tv;
    return HM_OCR_OK;
}

hm_ocr_status_t SafeTensorsFile::require_i64_scalar(std::string_view name,
                                                    const TensorView **out,
                                                    std::string &err) const {
    const TensorView *tv = find(name);
    if (!tv) {
        err = "missing I64 scalar tensor: " + std::string(name);
        return HM_OCR_ERR_WEIGHTS;
    }
    if (tv->dtype != DType::I64 || !tv->shape.empty() || tv->elements != 1) {
        err = "tensor " + std::string(name) + " is not an I64 scalar";
        return HM_OCR_ERR_WEIGHTS;
    }
    *out = tv;
    return HM_OCR_OK;
}

} // namespace hm::layout
