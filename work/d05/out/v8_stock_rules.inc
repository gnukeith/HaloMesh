// Derived from hip/linear.hip launch_gemm/launch_gemv. Conditions are
// verbatim; the two branch values are the template arguments read from
// the guarded launch lines at the offsets in out/manifest.txt.
struct StockRules { unsigned cols, lanes, waves, bands; };
static StockRules stock_rules(unsigned m, unsigned n, unsigned blocks) {
    StockRules r{};
    unsigned cols = gemm_cols(m, n);
    r.cols = cols;
    if (blocks < 32) r.lanes = 8; else r.lanes = 32;
    if (cols == 16) {
        if (blocks >= 64 && m <= 32) r.waves = 8; else r.waves = 4;
        if (m > 16) r.bands = 2; else r.bands = 1;
    }
    return r;
}
