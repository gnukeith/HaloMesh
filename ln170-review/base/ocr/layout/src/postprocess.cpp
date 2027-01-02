#include "postprocess.hpp"
#include "ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace hm::layout {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kMinDeformDenom = 0.15;
constexpr double kInlineFormulaOverlapThresh = 0.5;
constexpr double kBlockOverlapThresh = 0.7;

struct Pt2 {
    double x;
    double y;
};

double cross2(Pt2 o, Pt2 a, Pt2 b) noexcept {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

double poly_signed_area(const std::vector<Pt2> &pts) noexcept {
    if (pts.size() < 3u) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < pts.size(); ++i) {
        const Pt2 &a = pts[i];
        const Pt2 &b = pts[(i + 1u) % pts.size()];
        s += a.x * b.y - b.x * a.y;
    }
    return 0.5 * s;
}

bool seg_strict_intersect(Pt2 a, Pt2 b, Pt2 c, Pt2 d, Pt2 &hit) noexcept {
    const double r_x = b.x - a.x, r_y = b.y - a.y;
    const double s_x = d.x - c.x, s_y = d.y - c.y;
    const double denom = r_x * s_y - r_y * s_x;
    if (std::fabs(denom) < 1e-12) return false;
    const double qp_x = c.x - a.x, qp_y = c.y - a.y;
    const double t = (qp_x * s_y - qp_y * s_x) / denom;
    const double u = (qp_x * r_y - qp_y * r_x) / denom;
    if (t > 1e-9 && t < 1.0 - 1e-9 && u > 1e-9 && u < 1.0 - 1e-9) {
        hit = {a.x + t * r_x, a.y + t * r_y};
        return true;
    }
    return false;
}

struct Tri2 {
    Pt2 v[3]; // guaranteed CCW
};

void push_ccw_tri(std::vector<Tri2> &out, Pt2 a, Pt2 b, Pt2 c) {
    const double cr = cross2(a, b, c);
    if (std::fabs(cr) < 1e-12) return;
    if (cr > 0.0) out.push_back(Tri2{{a, b, c}});
    else out.push_back(Tri2{{a, c, b}});
}

// Decomposes any 4-point quad (convex, concave, or self-intersecting bowtie) into <= 2 CCW triangles.
std::vector<Tri2> decompose_quad(const float q[8]) {
    Pt2 p[4] = {{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}};
    std::vector<Tri2> tris;
    tris.reserve(2);

    Pt2 hit{};
    // Check opposite edge intersections (bowtie self-intersection).
    if (seg_strict_intersect(p[0], p[1], p[2], p[3], hit)) {
        push_ccw_tri(tris, p[0], hit, p[3]);
        push_ccw_tri(tris, hit, p[1], p[2]);
        return tris;
    }
    if (seg_strict_intersect(p[1], p[2], p[3], p[0], hit)) {
        push_ccw_tri(tris, p[0], p[1], hit);
        push_ccw_tri(tris, hit, p[2], p[3]);
        return tris;
    }

    // Simple quad: orient CCW.
    const double sa = 0.5 * ((p[0].x * p[1].y - p[1].x * p[0].y) +
                             (p[1].x * p[2].y - p[2].x * p[1].y) +
                             (p[2].x * p[3].y - p[3].x * p[2].y) +
                             (p[3].x * p[0].y - p[0].x * p[3].y));
    if (std::fabs(sa) < 1e-12) return tris;
    if (sa < 0.0) std::swap(p[1], p[3]);

    // If any vertex is reflex (cross < 0), split along the diagonal from that vertex.
    int reflex = -1;
    for (int i = 0; i < 4; ++i) {
        if (cross2(p[(i + 3) % 4], p[i], p[(i + 1) % 4]) < 0.0) {
            reflex = i;
            break;
        }
    }
    const int k = (reflex >= 0) ? reflex : 0;
    push_ccw_tri(tris, p[k], p[(k + 1) % 4], p[(k + 2) % 4]);
    push_ccw_tri(tris, p[k], p[(k + 2) % 4], p[(k + 3) % 4]);
    return tris;
}

// Sutherland-Hodgman intersection area of two CCW triangles.
double tri_intersection_area(const Tri2 &a, const Tri2 &b) {
    std::vector<Pt2> poly = {a.v[0], a.v[1], a.v[2]};
    std::vector<Pt2> next;
    next.reserve(8);
    for (int e = 0; e < 3; ++e) {
        if (poly.empty()) return 0.0;
        const Pt2 e0 = b.v[e];
        const Pt2 e1 = b.v[(e + 1) % 3];
        next.clear();
        const size_t n = poly.size();
        for (size_t i = 0; i < n; ++i) {
            const Pt2 cur = poly[i];
            const Pt2 nxt = poly[(i + 1u) % n];
            const double d_cur = cross2(e0, e1, cur);
            const double d_nxt = cross2(e0, e1, nxt);
            const bool in_cur = d_cur >= -1e-12;
            const bool in_nxt = d_nxt >= -1e-12;
            if (in_cur) next.push_back(cur);
            if (in_cur != in_nxt) {
                const double denom = d_cur - d_nxt;
                if (std::fabs(denom) > 1e-15) {
                    const double t = d_cur / denom;
                    next.push_back({cur.x + t * (nxt.x - cur.x), cur.y + t * (nxt.y - cur.y)});
                }
            }
        }
        poly.swap(next);
    }
    const double area = poly_signed_area(poly);
    return area > 0.0 ? area : 0.0;
}

void quad_aabb(const float q[8], double out[4]) noexcept {
    out[0] = out[2] = q[0];
    out[1] = out[3] = q[1];
    for (int i = 1; i < 4; ++i) {
        const double x = q[2 * i];
        const double y = q[2 * i + 1];
        if (x < out[0]) out[0] = x;
        if (x > out[2]) out[2] = x;
        if (y < out[1]) out[1] = y;
        if (y > out[3]) out[3] = y;
    }
}

// 3x3 matrix multiplication C = A * B.
std::array<double, 9> mat3_mul(const std::array<double, 9> &a, const std::array<double, 9> &b) noexcept {
    std::array<double, 9> c{};
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) {
            const double av = a[static_cast<size_t>(r * 3 + k)];
            for (int col = 0; col < 3; ++col) {
                c[static_cast<size_t>(r * 3 + col)] += av * b[static_cast<size_t>(k * 3 + col)];
            }
        }
    }
    return c;
}

bool mat3_inv(const std::array<double, 9> &m, std::array<double, 9> &inv) noexcept {
    const double a = m[0], b = m[1], c = m[2];
    const double d = m[3], e = m[4], f = m[5];
    const double g = m[6], h = m[7], i = m[8];
    const double c00 = e * i - f * h;
    const double c01 = -(d * i - f * g);
    const double c02 = d * h - e * g;
    const double det = a * c00 + b * c01 + c * c02;
    if (std::fabs(det) < 1e-15 || !std::isfinite(det)) return false;
    const double idet = 1.0 / det;
    inv[0] = c00 * idet;
    inv[1] = -(b * i - c * h) * idet;
    inv[2] = (b * f - c * e) * idet;
    inv[3] = c01 * idet;
    inv[4] = (a * i - c * g) * idet;
    inv[5] = -(a * f - c * d) * idet;
    inv[6] = c02 * idet;
    inv[7] = -(a * h - b * g) * idet;
    inv[8] = (a * e - b * d) * idet;
    return true;
}

Pt2 project_pt(const std::array<double, 9> &m, Pt2 p) noexcept {
    const double x = m[0] * p.x + m[1] * p.y + m[2];
    const double y = m[3] * p.x + m[4] * p.y + m[5];
    const double w = m[6] * p.x + m[7] * p.y + m[8];
    if (std::fabs(w) < 1e-12) return {0.0, 0.0};
    return {x / w, y / w};
}

// Rasterize a 4-point polygon into a boolean mask [h * w] via exact scanline parity.
void fill_quad_mask(const Pt2 poly[4], uint32_t w, uint32_t h, std::vector<uint8_t> &mask) {
    mask.assign(static_cast<size_t>(w) * h, 0u);
    double xs[4];
    for (uint32_t y = 0; y < h; ++y) {
        const double py = static_cast<double>(y) + 0.5;
        int n_inter = 0;
        for (int e = 0; e < 4; ++e) {
            const Pt2 a = poly[e];
            const Pt2 b = poly[(e + 1) % 4];
            if ((a.y <= py && b.y > py) || (b.y <= py && a.y > py)) {
                const double t = (py - a.y) / (b.y - a.y);
                xs[n_inter++] = a.x + t * (b.x - a.x);
            }
        }
        if (n_inter < 2) continue;
        for (int i = 1; i < n_inter; ++i) {
            const double v = xs[i];
            int j = i - 1;
            while (j >= 0 && xs[j] > v) {
                xs[j + 1] = xs[j];
                --j;
            }
            xs[j + 1] = v;
        }
        for (int k = 0; k + 1 < n_inter; k += 2) {
            const int x0 = std::max(0, static_cast<int>(std::floor(xs[k])));
            const int x1 = std::min(static_cast<int>(w) - 1, static_cast<int>(std::ceil(xs[k + 1])));
            for (int x = x0; x <= x1; ++x) {
                mask[static_cast<size_t>(y) * w + static_cast<size_t>(x)] = 1u;
            }
        }
    }
}

bool rectify_quad_crop(const uint8_t *src_rgb,
                       uint32_t src_w,
                       uint32_t src_h,
                       uint32_t src_stride,
                       const float quad_xy[8],
                       const std::array<double, 9> &homography,
                       std::vector<uint8_t> &out_rgb,
                       uint32_t &out_w,
                       uint32_t &out_h) {
    constexpr uint32_t kMinSize = 2u;
    constexpr double kMaxScale = 4.0;
    constexpr uint32_t kMaxCropDim = 8192u;

    Pt2 src[4] = {{quad_xy[0], quad_xy[1]}, {quad_xy[2], quad_xy[3]},
                  {quad_xy[4], quad_xy[5]}, {quad_xy[6], quad_xy[7]}};
    Pt2 warped[4];
    for (int i = 0; i < 4; ++i) warped[i] = project_pt(homography, src[i]);

    const double area_src = std::fabs(poly_signed_area({src[0], src[1], src[2], src[3]}));
    const double area_dst = std::fabs(poly_signed_area({warped[0], warped[1], warped[2], warped[3]}));
    double scale = (area_src > 0.0 && area_dst > 0.0) ? std::sqrt(area_src / area_dst) : 1.0;

    auto extent = [](const Pt2 pts[4]) -> std::pair<double, double> {
        double minx = pts[0].x, maxx = pts[0].x, miny = pts[0].y, maxy = pts[0].y;
        for (int i = 1; i < 4; ++i) {
            minx = std::min(minx, pts[i].x);
            maxx = std::max(maxx, pts[i].x);
            miny = std::min(miny, pts[i].y);
            maxy = std::max(maxy, pts[i].y);
        }
        return {maxx - minx, maxy - miny};
    };
    auto in_ext = extent(src);
    auto out_ext = extent(warped);
    double in_s[2] = {std::max(in_ext.first, 1.0), std::max(in_ext.second, 1.0)};
    double out_s[2] = {out_ext.first * scale, out_ext.second * scale};
    if (in_s[0] > in_s[1]) std::swap(in_s[0], in_s[1]);
    if (out_s[0] > out_s[1]) std::swap(out_s[0], out_s[1]);
    const double grow = std::max(out_s[0] / in_s[0], out_s[1] / in_s[1]);
    if (grow > kMaxScale && grow > 0.0) scale *= kMaxScale / grow;

    double minx = warped[0].x * scale, maxx = minx;
    double miny = warped[0].y * scale, maxy = miny;
    for (int i = 1; i < 4; ++i) {
        const double wx = warped[i].x * scale;
        const double wy = warped[i].y * scale;
        minx = std::min(minx, wx);
        maxx = std::max(maxx, wx);
        miny = std::min(miny, wy);
        maxy = std::max(maxy, wy);
    }
    const long rw = std::lround(maxx - minx);
    const long rh = std::lround(maxy - miny);
    if (rw < static_cast<long>(kMinSize) || rh < static_cast<long>(kMinSize) ||
        rw > static_cast<long>(kMaxCropDim) || rh > static_cast<long>(kMaxCropDim)) {
        return false;
    }

    const std::array<double, 9> tmat = {
        scale, 0.0, -minx,
        0.0, scale, -miny,
        0.0, 0.0, 1.0,
    };
    const std::array<double, 9> mat = mat3_mul(tmat, homography);
    std::array<double, 9> inv_mat{};
    if (!mat3_inv(mat, inv_mat)) return false;

    out_w = static_cast<uint32_t>(rw);
    out_h = static_cast<uint32_t>(rh);
    out_rgb.assign(static_cast<size_t>(out_w) * out_h * 3u, 255u);

    Pt2 crop_poly[4];
    for (int i = 0; i < 4; ++i) crop_poly[i] = project_pt(mat, src[i]);
    std::vector<uint8_t> mask;
    fill_quad_mask(crop_poly, out_w, out_h, mask);

    for (uint32_t y = 0; y < out_h; ++y) {
        for (uint32_t x = 0; x < out_w; ++x) {
            if (!mask[static_cast<size_t>(y) * out_w + x]) continue;
            const Pt2 sp = project_pt(inv_mat, {static_cast<double>(x), static_cast<double>(y)});
            const int x0 = static_cast<int>(std::floor(sp.x));
            const int y0 = static_cast<int>(std::floor(sp.y));
            const double fx = sp.x - x0;
            const double fy = sp.y - y0;
            auto sample_ch = [&](int sy, int sx, int c) -> double {
                if (sy < 0 || sy >= static_cast<int>(src_h) || sx < 0 || sx >= static_cast<int>(src_w)) {
                    return 255.0; // BORDER_CONSTANT white
                }
                return static_cast<double>(src_rgb[static_cast<size_t>(sy) * src_stride +
                                                   static_cast<size_t>(sx) * 3u + static_cast<size_t>(c)]);
            };
            uint8_t *dst = out_rgb.data() + (static_cast<size_t>(y) * out_w + x) * 3u;
            for (int c = 0; c < 3; ++c) {
                const double v00 = sample_ch(y0, x0, c);
                const double v01 = sample_ch(y0, x0 + 1, c);
                const double v10 = sample_ch(y0 + 1, x0, c);
                const double v11 = sample_ch(y0 + 1, x0 + 1, c);
                const double v = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) +
                                 fy * ((1.0 - fx) * v10 + fx * v11);
                dst[c] = static_cast<uint8_t>(std::clamp(std::lround(v), 0l, 255l));
            }
        }
    }
    return true;
}

bool rot90_quad_crop(const uint8_t *src_rgb,
                     uint32_t src_w,
                     uint32_t src_h,
                     uint32_t src_stride,
                     const float bbox_xyxy[4],
                     const float quad_xy[8],
                     int rot90_k,
                     std::vector<uint8_t> &out_rgb,
                     uint32_t &out_w,
                     uint32_t &out_h) {
    const int x0 = std::clamp(static_cast<int>(bbox_xyxy[0]), 0, static_cast<int>(src_w));
    const int y0 = std::clamp(static_cast<int>(bbox_xyxy[1]), 0, static_cast<int>(src_h));
    const int x1 = std::clamp(static_cast<int>(bbox_xyxy[2]), 0, static_cast<int>(src_w));
    const int y1 = std::clamp(static_cast<int>(bbox_xyxy[3]), 0, static_cast<int>(src_h));
    if (x1 <= x0 || y1 <= y0) return false;
    const uint32_t cw = static_cast<uint32_t>(x1 - x0);
    const uint32_t ch = static_cast<uint32_t>(y1 - y0);

    std::vector<uint8_t> crop(static_cast<size_t>(cw) * ch * 3u, 255u);
    Pt2 local_poly[4];
    for (int i = 0; i < 4; ++i) {
        local_poly[i] = {static_cast<double>(quad_xy[2 * i]) - x0,
                         static_cast<double>(quad_xy[2 * i + 1]) - y0};
    }
    std::vector<uint8_t> mask;
    fill_quad_mask(local_poly, cw, ch, mask);
    for (uint32_t y = 0; y < ch; ++y) {
        const uint8_t *srow = src_rgb + static_cast<size_t>(y0 + static_cast<int>(y)) * src_stride +
                              static_cast<size_t>(x0) * 3u;
        uint8_t *drow = crop.data() + static_cast<size_t>(y) * cw * 3u;
        for (uint32_t x = 0; x < cw; ++x) {
            if (mask[static_cast<size_t>(y) * cw + x]) {
                drow[x * 3u + 0u] = srow[x * 3u + 0u];
                drow[x * 3u + 1u] = srow[x * 3u + 1u];
                drow[x * 3u + 2u] = srow[x * 3u + 2u];
            }
        }
    }

    const int k = ((rot90_k % 4) + 4) % 4;
    if (k == 0) {
        out_w = cw;
        out_h = ch;
        out_rgb = std::move(crop);
        return true;
    }
    // Exact np.rot90(crop, k) pixel permutation (k=1 CCW 90 deg: (x, y) -> (y, cw - 1 - x)).
    out_w = (k % 2 == 1) ? ch : cw;
    out_h = (k % 2 == 1) ? cw : ch;
    out_rgb.resize(static_cast<size_t>(out_w) * out_h * 3u);
    for (uint32_t y = 0; y < ch; ++y) {
        for (uint32_t x = 0; x < cw; ++x) {
            uint32_t dx = x, dy = y;
            if (k == 1) { dx = y; dy = cw - 1u - x; }
            else if (k == 2) { dx = cw - 1u - x; dy = ch - 1u - y; }
            else if (k == 3) { dx = ch - 1u - y; dy = x; }
            const uint8_t *sp = crop.data() + (static_cast<size_t>(y) * cw + x) * 3u;
            uint8_t *dp = out_rgb.data() + (static_cast<size_t>(dy) * out_w + dx) * 3u;
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
        }
    }
    return true;
}

bool is_large_merge_class(uint32_t class_id) noexcept {
    // PaddleOCR-VL-1.8.yaml: large for chart(3), display_formula(5), doc_title(6),
    // inline_formula(15), paragraph_title(17); union for all other 20 classes.
    return class_id == 3u || class_id == 5u || class_id == 6u || class_id == 15u || class_id == 17u;
}

bool is_protected_overlap_class(uint32_t class_id) noexcept {
    // {"image"(14), "table"(21), "seal"(20), "chart"(3)}
    return class_id == 3u || class_id == 14u || class_id == 20u || class_id == 21u;
}

} // namespace

double quad_shoelace_area(const float q[8]) noexcept {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        s += static_cast<double>(q[2 * i]) * static_cast<double>(q[2 * j + 1]) -
             static_cast<double>(q[2 * j]) * static_cast<double>(q[2 * i + 1]);
    }
    return 0.5 * std::fabs(s);
}

double quad_valid_area(const float q[8]) noexcept {
    const auto tris = decompose_quad(q);
    double sum = 0.0;
    for (const auto &t : tris) {
        sum += 0.5 * std::fabs(cross2(t.v[0], t.v[1], t.v[2]));
    }
    return sum;
}

double quad_intersection_area(const float q1[8], const float q2[8]) noexcept {
    double a[4], b[4];
    quad_aabb(q1, a);
    quad_aabb(q2, b);
    if (a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1]) return 0.0;

    const auto t1 = decompose_quad(q1);
    const auto t2 = decompose_quad(q2);
    double total = 0.0;
    for (const auto &ta : t1) {
        for (const auto &tb : t2) {
            total += tri_intersection_area(ta, tb);
        }
    }
    return total;
}

std::vector<uint32_t> decode_reading_order(const std::vector<uint32_t> &query_indices,
                                           const float *rel_logits_full,
                                           const float *succ_logits_full,
                                           size_t num_queries) {
    const size_t k = query_indices.size();
    if (k <= 1u) return std::vector<uint32_t>(k, 0u);

    // Unique sorted query indices + inverse mapping.
    std::vector<uint32_t> unique_q = query_indices;
    std::sort(unique_q.begin(), unique_q.end());
    unique_q.erase(std::unique(unique_q.begin(), unique_q.end()), unique_q.end());

    const size_t n = unique_q.size();
    std::vector<size_t> inverse(k);
    for (size_t i = 0; i < k; ++i) {
        inverse[i] = static_cast<size_t>(
            std::lower_bound(unique_q.begin(), unique_q.end(), query_indices[i]) - unique_q.begin());
    }
    if (n <= 1u) return std::vector<uint32_t>(k, 0u);

    // Candidate successor edges in row-major (i, j) insertion order where succ > 0.
    struct Edge {
        size_t u;
        size_t v;
        double weight;
        bool alive;
    };
    std::vector<Edge> edges;
    for (size_t i = 0; i < n; ++i) {
        const size_t qi = unique_q[i];
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const size_t qj = unique_q[j];
            const float w = succ_logits_full[qi * num_queries + qj];
            if (w > 0.0f) {
                edges.push_back(Edge{i, j, static_cast<double>(w), true});
            }
        }
    }

    // Greedy DFS cycle removal (remove weakest edge in first DFS cycle).
    auto find_first_cycle = [&](std::vector<size_t> &cycle_edge_indices) -> bool {
        std::vector<std::vector<size_t>> adj(n);
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            if (edges[ei].alive) adj[edges[ei].u].push_back(ei);
        }
        std::vector<uint8_t> visited(n, 0), on_path(n, 0);
        std::vector<size_t> path_nodes;
        std::vector<size_t> path_edges; // edge leading into path_nodes[idx+1]

        std::function<bool(size_t)> dfs = [&](size_t u) -> bool {
            visited[u] = 1;
            on_path[u] = 1;
            path_nodes.push_back(u);
            for (size_t ei : adj[u]) {
                const size_t v = edges[ei].v;
                if (!visited[v]) {
                    path_edges.push_back(ei);
                    if (dfs(v)) return true;
                    path_edges.pop_back();
                } else if (on_path[v]) {
                    size_t start = 0;
                    while (start < path_nodes.size() && path_nodes[start] != v) ++start;
                    cycle_edge_indices.clear();
                    for (size_t p = start; p < path_edges.size(); ++p) {
                        cycle_edge_indices.push_back(path_edges[p]);
                    }
                    cycle_edge_indices.push_back(ei);
                    return true;
                }
            }
            path_nodes.pop_back();
            on_path[u] = 0;
            return false;
        };

        for (size_t node = 0; node < n; ++node) {
            if (!visited[node] && dfs(node)) return true;
        }
        return false;
    };

    std::vector<size_t> cyc_edges;
    while (find_first_cycle(cyc_edges)) {
        size_t weakest = cyc_edges[0];
        for (size_t idx = 1; idx < cyc_edges.size(); ++idx) {
            if (edges[cyc_edges[idx]].weight < edges[weakest].weight) {
                weakest = cyc_edges[idx];
            }
        }
        edges[weakest].alive = false;
    }

    // Undirected connected components via Union-Find.
    std::vector<size_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0u);
    auto uf_find = [&](size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (const auto &e : edges) {
        if (!e.alive) continue;
        const size_t ru = uf_find(e.u);
        const size_t rv = uf_find(e.v);
        if (ru != rv) parent[ru] = rv;
    }
    std::unordered_map<size_t, size_t> root_to_comp;
    std::vector<std::vector<size_t>> components;
    for (size_t i = 0; i < n; ++i) {
        const size_t r = uf_find(i);
        auto it = root_to_comp.find(r);
        if (it == root_to_comp.end()) {
            root_to_comp[r] = components.size();
            components.push_back({i});
        } else {
            components[it->second].push_back(i);
        }
    }

    // Numerically stable sigmoid of relative logits + column sum node_votes.
    std::vector<double> rel_scores(n * n, 0.0);
    std::vector<double> node_votes(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const size_t qi = unique_q[i];
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const size_t qj = unique_q[j];
            const double x = static_cast<double>(rel_logits_full[qi * num_queries + qj]);
            const double ax = std::fabs(x);
            const double ex = std::exp(-ax);
            const double s = (x >= 0.0) ? (1.0 / (1.0 + ex)) : (ex / (1.0 + ex));
            rel_scores[i * n + j] = s;
            node_votes[j] += s;
        }
    }

    // Kahn topological sort within each component using Borda count tie-breaking.
    struct CompOrder {
        double mean_vote;
        std::vector<size_t> nodes;
    };
    std::vector<CompOrder> comp_orders;
    comp_orders.reserve(components.size());

    for (auto &comp : components) {
        std::sort(comp.begin(), comp.end());
        double vote_sum = 0.0;
        for (size_t node : comp) vote_sum += node_votes[node];
        const double mean_vote = vote_sum / static_cast<double>(comp.size());

        if (comp.size() == 1u) {
            comp_orders.push_back(CompOrder{mean_vote, comp});
            continue;
        }

        const size_t m = comp.size();
        std::unordered_map<size_t, size_t> to_local;
        for (size_t idx = 0; idx < m; ++idx) to_local[comp[idx]] = idx;

        std::vector<std::vector<size_t>> local_adj(m);
        std::vector<size_t> in_deg(m, 0);
        for (const auto &e : edges) {
            if (!e.alive) continue;
            auto iu = to_local.find(e.u);
            auto iv = to_local.find(e.v);
            if (iu != to_local.end() && iv != to_local.end()) {
                local_adj[iu->second].push_back(iv->second);
                ++in_deg[iv->second];
            }
        }

        std::vector<size_t> candidates;
        for (size_t i = 0; i < m; ++i) {
            if (in_deg[i] == 0) candidates.push_back(i);
        }

        std::vector<size_t> local_order;
        local_order.reserve(m);
        std::vector<uint8_t> emitted(m, 0);
        while (!candidates.empty()) {
            size_t best_pos = 0;
            if (candidates.size() > 1u) {
                double best_score = -1.0;
                size_t best_node = std::numeric_limits<size_t>::max();
                for (size_t ci = 0; ci < candidates.size(); ++ci) {
                    const size_t c = candidates[ci];
                    const size_t gc = comp[c];
                    double score = 0.0;
                    for (size_t oj : candidates) {
                        if (oj != c) score += rel_scores[gc * n + comp[oj]];
                    }
                    if (score > best_score || (score == best_score && c < best_node)) {
                        best_score = score;
                        best_node = c;
                        best_pos = ci;
                    }
                }
            }
            const size_t best = candidates[best_pos];
            candidates.erase(candidates.begin() + static_cast<ptrdiff_t>(best_pos));
            local_order.push_back(best);
            emitted[best] = 1;
            for (size_t nb : local_adj[best]) {
                --in_deg[nb];
                if (in_deg[nb] == 0) candidates.push_back(nb);
            }
        }
        for (size_t i = 0; i < m; ++i) {
            if (!emitted[i]) local_order.push_back(i);
        }

        std::vector<size_t> global_order;
        global_order.reserve(m);
        for (size_t li : local_order) global_order.push_back(comp[li]);
        comp_orders.push_back(CompOrder{mean_vote, std::move(global_order)});
    }

    // Sort components by ascending mean node_votes (earliest first).
    std::stable_sort(comp_orders.begin(), comp_orders.end(), [](const CompOrder &a, const CompOrder &b) {
        return a.mean_vote < b.mean_vote;
    });

    std::vector<uint32_t> unique_ranks(n, 0);
    uint32_t rank = 0;
    for (const auto &co : comp_orders) {
        for (size_t node : co.nodes) unique_ranks[node] = rank++;
    }

    std::vector<uint32_t> out(k);
    for (size_t i = 0; i < k; ++i) out[i] = unique_ranks[inverse[i]];
    return out;
}

PageCorrectionPlan plan_page_correction(uint32_t page_w,
                                        uint32_t page_h,
                                        const std::array<float, 5> &warp_params,
                                        float conf_thresh,
                                        float min_roll,
                                        float min_shear,
                                        float min_keystone) noexcept {
    PageCorrectionPlan plan;
    const double roll = static_cast<double>(warp_params[0]);
    const double conf = static_cast<double>(warp_params[1]);
    const double shear = static_cast<double>(warp_params[2]);
    double kx = static_cast<double>(warp_params[3]);
    double ky = static_cast<double>(warp_params[4]);

    if (!std::isfinite(roll) || !std::isfinite(conf) || !std::isfinite(shear) ||
        !std::isfinite(kx) || !std::isfinite(ky) || page_w == 0 || page_h == 0) {
        return plan;
    }
    if (conf < static_cast<double>(conf_thresh)) return plan;

    const long n_q = std::lround(roll / 90.0);
    const int q = static_cast<int>(((n_q % 4) + 4) % 4);
    const double residual = roll - 90.0 * static_cast<double>(n_q);

    const double w = static_cast<double>(page_w);
    const double h = static_cast<double>(page_h);
    const double ks_deg = (180.0 / kPi) * std::max(std::atan(std::fabs(kx) * h / (2.0 * w)),
                                                   std::atan(std::fabs(ky) * w / (2.0 * h)));
    const bool significant = std::fabs(residual) >= static_cast<double>(min_roll) ||
                             std::fabs(shear) >= static_cast<double>(min_shear) ||
                             ks_deg >= static_cast<double>(min_keystone);

    if (significant) {
        const double side = std::max(w, h);
        std::array<double, 9> m = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (std::max(std::fabs(kx), std::fabs(ky)) <= 1.5) {
            const double half = 0.5 * (std::fabs(kx) + std::fabs(ky));
            if (1.0 - half < kMinDeformDenom && half > 1e-12) {
                const double s = (1.0 - kMinDeformDenom) / half;
                kx *= s;
                ky *= s;
            }
            m = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, kx / side, ky / side, 1.0};
        }
        {
            const double rad = roll * (kPi / 180.0);
            const double c = std::cos(rad);
            const double s = std::sin(rad);
            const std::array<double, 9> rmat = {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
            m = mat3_mul(rmat, m);
        }
        {
            const double t = std::tan(shear * (kPi / 180.0));
            const std::array<double, 9> umat = {1.0, t, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
            m = mat3_mul(umat, m);
        }

        const bool odd_quadrant = (q % 2) == 1;
        const double out_w = odd_quadrant ? h : w;
        const double out_h = odd_quadrant ? w : h;

        const std::array<double, 9> sq_in = {side / w, 0.0, 0.0, 0.0, side / h, 0.0, 0.0, 0.0, 1.0};
        const std::array<double, 9> sq_out_inv = {out_w / side, 0.0, 0.0, 0.0, out_h / side, 0.0, 0.0, 0.0, 1.0};
        const std::array<double, 9> ctr = {1.0, 0.0, -0.5 * side, 0.0, 1.0, -0.5 * side, 0.0, 0.0, 1.0};
        const std::array<double, 9> ctr_inv = {1.0, 0.0, 0.5 * side, 0.0, 1.0, 0.5 * side, 0.0, 0.0, 1.0};

        plan.homography = mat3_mul(sq_out_inv, mat3_mul(ctr_inv, mat3_mul(m, mat3_mul(ctr, sq_in))));
        plan.has_homography = true;
        return plan;
    }

    if (q != 0) {
        plan.rot90_k = (4 - q) % 4;
    }
    return plan;
}

PostprocessResult postprocess_layout(const ForwardOutput &fwd,
                                     const ModelConfig &cfg,
                                     const PostprocessOptions &opt,
                                     const uint8_t *src_rgb,
                                     uint32_t page_w,
                                     uint32_t page_h,
                                     uint32_t src_stride) {
    PostprocessResult res;
    res.warp_params.valid = fwd.has_warp_params ? 1u : 0u;
    if (fwd.has_warp_params) {
        res.warp_params.roll_deg = fwd.warp_params[0];
        res.warp_params.quadrant_conf = fwd.warp_params[1];
        res.warp_params.shear_deg = fwd.warp_params[2];
        res.warp_params.kx = fwd.warp_params[3];
        res.warp_params.ky = fwd.warp_params[4];
    }

    const size_t nq = cfg.num_queries;
    const size_t nc = cfg.num_labels;
    const size_t total = nq * nc;

    // 1. Flattened top-num_queries over query x class sigmoid scores.
    struct Cand {
        float score;
        uint32_t class_id;
        uint32_t query_idx;
        uint32_t order_rank;
        float quad_xy[8];
        float bbox_xyxy[4];
        double valid_area;
        double shoelace_area;
    };

    std::vector<std::pair<float, size_t>> scored(total);
    for (size_t idx = 0; idx < total; ++idx) {
        // Torch scores negative logits using the same reciprocal form as
        // positive logits. Rewriting the ratio can flip a threshold tie.
        scored[idx] = {ops::sigmoid_element_f32(fwd.logits[idx], idx, total), idx};
    }
    std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(nq), scored.end(),
                      [](const auto &a, const auto &b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    std::vector<Cand> cands;
    cands.reserve(nq);
    const float fw = static_cast<float>(page_w);
    const float fh = static_cast<float>(page_h);
    for (size_t i = 0; i < nq; ++i) {
        if (scored[i].first < opt.score_threshold) break;
        const size_t flat = scored[i].second;
        const uint32_t qidx = static_cast<uint32_t>(flat / nc);
        const uint32_t cid = static_cast<uint32_t>(flat % nc);
        const float *pb = fwd.pred_boxes.data() + static_cast<size_t>(qidx) * 10u;

        Cand c{};
        c.score = scored[i].first;
        c.class_id = cid;
        c.query_idx = qidx;
        const float cx = pb[0], cy = pb[1];
        float x0 = std::numeric_limits<float>::infinity();
        float y0 = std::numeric_limits<float>::infinity();
        float x1 = -std::numeric_limits<float>::infinity();
        float y1 = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < 4; ++k) {
            const float px = (cx + (pb[2 + 2 * k] - 0.5f)) * fw;
            const float py = (cy + (pb[3 + 2 * k] - 0.5f)) * fh;
            c.quad_xy[2 * k] = px;
            c.quad_xy[2 * k + 1] = py;
            if (px < x0) x0 = px;
            if (px > x1) x1 = px;
            if (py < y0) y0 = py;
            if (py > y1) y1 = py;
        }
        // Match LayoutAnalysisProcess.apply: boxes[:, 2:6] = np.round(boxes[:, 2:6]).astype(int)
        c.bbox_xyxy[0] = std::nearbyint(x0);
        c.bbox_xyxy[1] = std::nearbyint(y0);
        c.bbox_xyxy[2] = std::nearbyint(x1);
        c.bbox_xyxy[3] = std::nearbyint(y1);
        c.valid_area = quad_valid_area(c.quad_xy);
        c.shoelace_area = quad_shoelace_area(c.quad_xy);
        cands.push_back(c);
    }

    if (cands.empty()) return res;

    // 2. Decode D2RO/S2R reading order over kept queries BEFORE NMS/merging (matches LayoutAnalysisProcess).
    {
        std::vector<uint32_t> qis(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) qis[i] = cands[i].query_idx;
        auto ranks = decode_reading_order(qis, fwd.relative_order_logits.data(),
                                          fwd.successor_order_logits.data(), nq);
        for (size_t i = 0; i < cands.size(); ++i) cands[i].order_rank = ranks[i];
    }

    // 3. Quad NMS (iou_same=0.6, iou_diff=0.98).
    if (opt.enable_nms && cands.size() > 1u) {
        std::vector<size_t> idx(cands.size());
        std::iota(idx.begin(), idx.end(), 0u);
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return cands[a].score > cands[b].score;
        });
        std::vector<Cand> kept;
        std::vector<uint8_t> suppressed(cands.size(), 0);
        for (size_t ii = 0; ii < idx.size(); ++ii) {
            const size_t cur = idx[ii];
            if (suppressed[cur]) continue;
            kept.push_back(cands[cur]);
            for (size_t jj = ii + 1u; jj < idx.size(); ++jj) {
                const size_t nxt = idx[jj];
                if (suppressed[nxt]) continue;
                const double inter = quad_intersection_area(cands[cur].quad_xy, cands[nxt].quad_xy);
                const double uni = cands[cur].valid_area + cands[nxt].valid_area - inter;
                const double iou = (uni > 0.0) ? (inter / uni) : 0.0;
                const double thr = (cands[cur].class_id == cands[nxt].class_id) ? 0.6 : 0.98;
                if (iou >= thr) suppressed[nxt] = 1;
            }
        }
        cands.swap(kept);
    }

    // 4. Filter near-full-page "image" (class 14) boxes when len > 1.
    if (opt.enable_large_image_filter && cands.size() > 1u) {
        const double area_thres = (page_w > page_h) ? 0.82 : 0.93;
        const double img_area = static_cast<double>(page_w) * static_cast<double>(page_h);
        std::vector<Cand> kept;
        for (const auto &c : cands) {
            if (c.class_id == 14u && c.shoelace_area > area_thres * img_area) continue;
            kept.push_back(c);
        }
        if (!kept.empty()) cands.swap(kept);
    }

    // 5. Per-class containment merge ("large" classes absorb >=90% contained boxes).
    if (opt.enable_merge_bboxes && cands.size() > 1u) {
        std::vector<uint8_t> keep(cands.size(), 1u);
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].valid_area <= 0.0) continue;
            for (size_t j = 0; j < cands.size(); ++j) {
                if (i == j || !is_large_merge_class(cands[j].class_id)) continue;
                const double inter = quad_intersection_area(cands[i].quad_xy, cands[j].quad_xy);
                if (inter / cands[i].valid_area >= 0.9) {
                    keep[i] = 0u;
                    break;
                }
            }
        }
        std::vector<Cand> merged;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (keep[i]) merged.push_back(cands[i]);
        }
        cands.swap(merged);
    }

    // 6. Sort stably by D2RO reading order.
    std::stable_sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return a.order_rank < b.order_rank;
    });

    // 7. Unclip + clamp AABB to page bounds + drop degenerate boxes.
    {
        std::vector<Cand> valid;
        for (auto c : cands) {
            if (opt.unclip_ratio_w != 1.0f || opt.unclip_ratio_h != 1.0f) {
                const float bw = c.bbox_xyxy[2] - c.bbox_xyxy[0];
                const float bh = c.bbox_xyxy[3] - c.bbox_xyxy[1];
                const float mx = c.bbox_xyxy[0] + 0.5f * bw;
                const float my = c.bbox_xyxy[1] + 0.5f * bh;
                const float nw = bw * opt.unclip_ratio_w;
                const float nh = bh * opt.unclip_ratio_h;
                c.bbox_xyxy[0] = mx - 0.5f * nw;
                c.bbox_xyxy[1] = my - 0.5f * nh;
                c.bbox_xyxy[2] = mx + 0.5f * nw;
                c.bbox_xyxy[3] = my + 0.5f * nh;
            }
            c.bbox_xyxy[0] = std::floor(std::clamp(c.bbox_xyxy[0], 0.0f, fw));
            c.bbox_xyxy[1] = std::floor(std::clamp(c.bbox_xyxy[1], 0.0f, fh));
            c.bbox_xyxy[2] = std::floor(std::clamp(c.bbox_xyxy[2], 0.0f, fw));
            c.bbox_xyxy[3] = std::floor(std::clamp(c.bbox_xyxy[3], 0.0f, fh));
            if (c.bbox_xyxy[2] > c.bbox_xyxy[0] && c.bbox_xyxy[3] > c.bbox_xyxy[1]) {
                valid.push_back(c);
            }
        }
        cands.swap(valid);
    }

    // 8. PaddleX filter_boxes overlap pruning (matches layout_processors.py:737-813).
    if (opt.enable_filter_overlap && !cands.empty()) {
        std::vector<Cand> filtered;
        filtered.reserve(cands.size());
        for (const auto &c : cands) {
            if (c.class_id != 18u) filtered.push_back(c); // drop container "reference"
        }
        std::vector<uint8_t> dropped(filtered.size(), 0);
        for (size_t i = 0; i < filtered.size(); ++i) {
            const float bw = filtered[i].bbox_xyxy[2] - filtered[i].bbox_xyxy[0];
            const float bh = filtered[i].bbox_xyxy[3] - filtered[i].bbox_xyxy[1];
            if (bw < 6.0f || bh < 6.0f) dropped[i] = 1;
            for (size_t j = i + 1u; j < filtered.size(); ++j) {
                if (dropped[i] || dropped[j]) continue;
                const double small_a = std::min(filtered[i].valid_area, filtered[j].valid_area);
                const double ov = (small_a > 0.0)
                                      ? (quad_intersection_area(filtered[i].quad_xy, filtered[j].quad_xy) / small_a)
                                      : 0.0;
                const bool i_inf = (filtered[i].class_id == 15u);
                const bool j_inf = (filtered[j].class_id == 15u);
                if (i_inf || j_inf) {
                    if (ov > kInlineFormulaOverlapThresh) {
                        if (i_inf) dropped[i] = 1;
                        if (j_inf) dropped[j] = 1;
                    }
                    continue;
                }
                if (ov > kBlockOverlapThresh) {
                    const uint32_t ci = filtered[i].class_id;
                    const uint32_t cj = filtered[j].class_id;
                    if (ci != cj && (is_protected_overlap_class(ci) || is_protected_overlap_class(cj))) {
                        const bool has_table = (ci == 21u || cj == 21u);
                        const bool both_prot = is_protected_overlap_class(ci) && is_protected_overlap_class(cj);
                        if (!has_table || both_prot) continue;
                    }
                    if (filtered[i].shoelace_area >= filtered[j].shoelace_area) dropped[j] = 1;
                    else dropped[i] = 1;
                }
            }
        }
        std::vector<Cand> out_cands;
        for (size_t i = 0; i < filtered.size(); ++i) {
            if (!dropped[i]) out_cands.push_back(filtered[i]);
        }
        cands.swap(out_cands);
    }

    // 9. Optional deformation rectification plan & per-region crop warping.
    PageCorrectionPlan plan{};
    if (opt.enable_deform_rectify && fwd.has_warp_params && src_rgb != nullptr) {
        plan = plan_page_correction(page_w, page_h, fwd.warp_params,
                                    opt.deform_conf_thresh, opt.deform_min_roll,
                                    opt.deform_min_shear, opt.deform_min_keystone);
        res.warp_params.applied_homography = plan.has_homography ? 1u : 0u;
        res.warp_params.applied_rot90_k = static_cast<uint8_t>(plan.rot90_k);
    }

    const uint32_t stride = (src_stride == 0) ? (page_w * 3u) : src_stride;
    res.regions.reserve(cands.size());
    // Labels from the same query share a rank. Compact gaps left by filters.
    uint32_t final_order = 0, previous_rank = 0;
    for (const auto &c : cands) {
        if (!res.regions.empty() && c.order_rank != previous_rank) ++final_order;
        previous_rank = c.order_rank;
        DecodedRegion dr;
        dr.reading_order = final_order;
        dr.class_id = c.class_id;
        dr.suggested_task = hm_layout_suggested_task(
            c.class_id, opt.use_chart_recognition ? 1u : 0u, opt.use_seal_recognition ? 1u : 0u);
        dr.score = c.score;
        std::memcpy(dr.bbox_xyxy, c.bbox_xyxy, sizeof(dr.bbox_xyxy));
        std::memcpy(dr.quad_xy, c.quad_xy, sizeof(dr.quad_xy));

        if (plan.has_homography && src_rgb != nullptr) {
            if (rectify_quad_crop(src_rgb, page_w, page_h, stride, c.quad_xy, plan.homography,
                                  dr.rectified_rgb, dr.rectified_width, dr.rectified_height)) {
                dr.is_rectified = true;
            }
        } else if (plan.rot90_k != 0 && src_rgb != nullptr) {
            if (rot90_quad_crop(src_rgb, page_w, page_h, stride, c.bbox_xyxy, c.quad_xy, plan.rot90_k,
                                dr.rectified_rgb, dr.rectified_width, dr.rectified_height)) {
                dr.is_rectified = true;
            }
        }
        res.regions.push_back(std::move(dr));
    }

    return res;
}

bool validate_postprocess_finite(const PostprocessResult &post, std::string &err) {
    if (post.warp_params.valid) {
        const float wp[5] = {
            post.warp_params.roll_deg,
            post.warp_params.quadrant_conf,
            post.warp_params.shear_deg,
            post.warp_params.kx,
            post.warp_params.ky,
        };
        for (float v : wp) {
            if (!std::isfinite(v)) {
                err = "non-finite postprocess warp_params";
                return false;
            }
        }
    }
    for (const auto &r : post.regions) {
        if (!std::isfinite(r.score)) {
            err = "non-finite postprocess region score";
            return false;
        }
        for (float v : r.bbox_xyxy) {
            if (!std::isfinite(v)) {
                err = "non-finite postprocess bbox_xyxy";
                return false;
            }
        }
        for (float v : r.quad_xy) {
            if (!std::isfinite(v)) {
                err = "non-finite postprocess quad_xy";
                return false;
            }
        }
    }
    return true;
}

} // namespace hm::layout
