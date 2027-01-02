#include "test_common.hpp"
#include "tokenizer.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace hm::ocr;

void test_otsl_and_repetition() {
    // 2x2 table with colspan=2 header and escaped HTML characters.
    const std::string otsl =
        "<fcel>A & B<lcel><nl>"
        "<fcel>x<y<ecel><nl>";
    const std::string html = convert_otsl_to_html(otsl);
    HM_CHECK(html == "<table><tr><td colspan=\"2\">A &amp; B</td></tr>"
                     "<tr><td>x&lt;y</td><td></td></tr></table>");

    // 2x2 table with rowspan=2 in col 0.
    const std::string otsl2 =
        "<fcel>Head<fcel>R1<nl>"
        "<ucel><fcel>R2<nl>";
    HM_CHECK(convert_otsl_to_html(otsl2) ==
             "<table><tr><td rowspan=\"2\">Head</td><td>R1</td></tr>"
             "<tr><td>R2</td></tr></table>");

    // Repetition guard: trailing 2-gram repeated 12 times gets trimmed to 1 copy.
    std::vector<int32_t> rep = {10, 20, 30};
    for (int i = 0; i < 12; ++i) {
        rep.push_back(77);
        rep.push_back(88);
    }
    HM_CHECK(truncate_repetitive_tokens(rep, 16, 10));
    HM_CHECK(rep == (std::vector<int32_t>{10, 20, 30, 77, 88}));

    // Non-repetitive sequence stays untouched.
    std::vector<int32_t> clean = {1, 2, 3, 4, 5, 6, 7, 8};
    HM_CHECK(!truncate_repetitive_tokens(clean, 16, 10));
    HM_CHECK(clean.size() == 8u);
    std::cout << "[PASS] OTSL-to-HTML & repetition-guard tests\n";
}

void test_real_tokenizer_if_present() {
    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    if (!dir || dir[0] == '\0') {
        std::cout << "[SKIP] real tokenizer check (set HALOMESH_OCR_MODEL_DIR)\n";
        return;
    }
    Tokenizer tok;
    std::string err;
    hm_ocr_status_t st = tok.load(std::string(dir) + "/tokenizer.json", err);
    if (st != HM_OCR_OK) {
        std::cerr << "tokenizer load failed: " << err << "\n";
        std::abort();
    }
    HM_CHECK(tok.is_loaded());
    HM_CHECK(tok.merge_count() == 182926u);
    HM_CHECK(tok.special_ids().ecel == 101308);
    HM_CHECK(tok.special_ids().fcel == 101309);
    HM_CHECK(tok.special_ids().xcel == 101310);
    HM_CHECK(tok.special_ids().lcel == 101311);
    HM_CHECK(tok.special_ids().ucel == 101312);
    HM_CHECK(tok.special_ids().nl == 101313);

    // Exact 6 task prompt ID vectors verified in D1_ocr_roofline.py (with V=1 placeholder).
    struct Expect {
        hm_ocr_task_t task;
        const char *name;
        std::vector<int32_t> ids;
    };
    const Expect cases[] = {
        {HM_OCR_TASK_OCR, "ocr",
         {100273, 2969, 93963, 93919, 101305, 100295, 101306, 93972, 2497, 93963, 23, 92267, 93963, 23}},
        {HM_OCR_TASK_TABLE, "table",
         {100273, 2969, 93963, 93919, 101305, 100295, 101306, 2567, 93514, 93963, 23, 92267, 93963, 23}},
        {HM_OCR_TASK_FORMULA, "formula",
         {100273, 2969, 93963, 93919, 101305, 100295, 101306, 59352, 93514, 93963, 23, 92267, 93963, 23}},
        {HM_OCR_TASK_CHART, "chart",
         {100273, 2969, 93963, 93919, 101305, 100295, 101306, 17720, 93514, 93963, 23, 92267, 93963, 23}},
        {HM_OCR_TASK_SPOTTING, "spotting",
         {100273, 2969, 93963, 93919, 101305, 100295, 101306, 4844, 31422, 93963, 23, 92267, 93963, 23}},
        {HM_OCR_TASK_SEAL, "seal",
         {100273, 2969, 93963, 93919, 101305, 100295, 101306, 1244, 286, 93514, 93963, 23, 92267, 93963, 23}},
    };

    for (const auto &c : cases) {
        std::vector<int32_t> got;
        HM_CHECK(tok.build_task_prompt(c.task, 1, got, err) == HM_OCR_OK);
        if (got != c.ids) {
            std::cerr << "Prompt mismatch for " << c.name << ": got [";
            for (size_t i = 0; i < got.size(); ++i) std::cerr << (i ? "," : "") << got[i];
            std::cerr << "]\n";
            std::abort();
        }
    }

    // Verify visual token expansion count for V=144 (S = 144 + 13 = 157 for OCR).
    std::vector<int32_t> p144;
    HM_CHECK(tok.build_task_prompt(HM_OCR_TASK_OCR, 144, p144, err) == HM_OCR_OK);
    HM_CHECK(p144.size() == 157u);

    // Round-trip UTF-8 + CJK + LaTeX + byte-fallback emoji + OTSL special token preservation.
    const std::string sample = "Hello 2026! \\frac{a}{b} 中文テスト";
    const auto enc = tok.encode(sample);
    HM_CHECK(!enc.empty());
    HM_CHECK(tok.decode(enc, true) == sample);

    const std::vector<int32_t> otsl_ids = {101309, 2567, 101308, 101313};
    const std::string otsl_str = tok.decode(otsl_ids, false);
    HM_CHECK(otsl_str.find("<fcel>") != std::string::npos);
    HM_CHECK(otsl_str.find("<ecel>") != std::string::npos);
    HM_CHECK(otsl_str.find("<nl>") != std::string::npos);

    std::cout << "[PASS] real PaddleOCR-VL-1.8 tokenizer verified: all 6 exact prompt ID vectors, "
                 "182,926 merges, UTF-8/CJK roundtrip, and OTSL special preservation\n";
}

} // namespace

int main() {
    test_otsl_and_repetition();
    test_real_tokenizer_if_present();
    return 0;
}
