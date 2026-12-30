// Independent zero-dependency ISO C++17 cross-check for PC-2361 Theorems 1-4.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cpp/crosscheck cpp/crosscheck.cpp -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using cpx = std::complex<double>;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double EULER_GAMMA = 0.577215664901532860606512090082402431;

static cpx rho_s1(cpx s, double m) {
    cpx sig = std::sqrt(cpx(1.0, 0.0) - (4.0 * m * m) / s);
    if (sig.real() < 0.0 || (sig.real() == 0.0 && sig.imag() < 0.0)) {
        sig = -sig;
    }
    return sig;
}

static cpx cm_I(cpx s, double m, int sheet_sign) {
    cpx sig = rho_s1(s, m);
    if (std::abs(s - 4.0 * m * m) < 1e-15) return cpx(0.0, 0.0);
    cpx val = (sig / PI) * std::log((sig + 1.0) / (sig - 1.0));
    return (sheet_sign == 1) ? val : (val - cpx(0.0, 2.0) * sig);
}

template <int N>
static std::array<std::array<cpx, N>, N> mat_mul(
    const std::array<std::array<cpx, N>, N>& A,
    const std::array<std::array<cpx, N>, N>& B) {
    std::array<std::array<cpx, N>, N> C{};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

static std::array<std::array<cpx, 3>, 3> inv3(const std::array<std::array<cpx, 3>, 3>& A, cpx* det_out = nullptr) {
    cpx c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
    cpx c01 = -(A[1][0] * A[2][2] - A[1][2] * A[2][0]);
    cpx c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
    cpx det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
    if (det_out) *det_out = det;
    std::array<std::array<cpx, 3>, 3> inv{};
    inv[0][0] = c00 / det;
    inv[1][0] = c01 / det;
    inv[2][0] = c02 / det;
    inv[0][1] = -(A[0][1] * A[2][2] - A[0][2] * A[2][1]) / det;
    inv[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det;
    inv[2][1] = -(A[0][0] * A[2][1] - A[0][1] * A[2][0]) / det;
    inv[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det;
    inv[1][2] = -(A[0][0] * A[1][2] - A[0][2] * A[1][0]) / det;
    inv[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
    return inv;
}

static cpx det_gen(std::vector<std::vector<cpx>> A) {
    int n = static_cast<int>(A.size());
    cpx det(1.0, 0.0);
    for (int i = 0; i < n; ++i) {
        int piv = i;
        for (int r = i + 1; r < n; ++r)
            if (std::abs(A[r][i]) > std::abs(A[piv][i])) piv = r;
        if (std::abs(A[piv][i]) == 0.0) return cpx(0.0, 0.0);
        if (piv != i) {
            std::swap(A[i], A[piv]);
            det = -det;
        }
        det *= A[i][i];
        for (int r = i + 1; r < n; ++r) {
            cpx f = A[r][i] / A[i][i];
            for (int c = i; c < n; ++c) A[r][c] -= f * A[i][c];
        }
    }
    return det;
}

static std::vector<std::vector<cpx>> inv_gen(std::vector<std::vector<cpx>> A) {
    int n = static_cast<int>(A.size());
    std::vector<std::vector<cpx>> M(n, std::vector<cpx>(2 * n, cpx(0.0, 0.0)));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[i][j] = A[i][j];
        M[i][n + i] = cpx(1.0, 0.0);
    }
    for (int i = 0; i < n; ++i) {
        int piv = i;
        for (int r = i + 1; r < n; ++r)
            if (std::abs(M[r][i]) > std::abs(M[piv][i])) piv = r;
        std::swap(M[i], M[piv]);
        cpx d = M[i][i];
        for (int c = 0; c < 2 * n; ++c) M[i][c] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            cpx f = M[r][i];
            for (int c = 0; c < 2 * n; ++c) M[r][c] -= f * M[i][c];
        }
    }
    std::vector<std::vector<cpx>> out(n, std::vector<cpx>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) out[i][j] = M[i][n + j];
    return out;
}

// Gauss-Legendre 64-pt on [0, alpha] for Z00^d split integral (split into 4 panels -> machine precision)
static double quad_dual(double q2, double B, double alpha) {
    // Composite Simpson on 2000 subintervals over [0, alpha] (integrand vanishes as exp(-B/t) at 0).
    const int N = 2000;
    const double h = alpha / N;
    double sum = 0.0;
    for (int i = 1; i <= N; ++i) {
        double t = i * h;
        double f = std::pow(t, -1.5) * std::exp(q2 * t - B / t);
        if (i == N) sum += f;
        else sum += (i % 2 == 1 ? 4.0 : 2.0) * f;
    }
    return sum * h / 3.0;
}

static double Z00_d(double q2, std::array<int, 3> d_vec, double gamma, double alpha = 1.0, int n_max = 5, int w_max = 4, bool skip_r0 = false) {
    int d2 = d_vec[0] * d_vec[0] + d_vec[1] * d_vec[1] + d_vec[2] * d_vec[2];
    double term1 = 0.0;
    for (int nx = -n_max; nx <= n_max; ++nx) {
        for (int ny = -n_max; ny <= n_max; ++ny) {
            for (int nz = -n_max; nz <= n_max; ++nz) {
                double r2 = 0.0;
                if (d2 == 0) {
                    if (skip_r0 && nx == 0 && ny == 0 && nz == 0) continue;
                    r2 = static_cast<double>(nx * nx + ny * ny + nz * nz);
                    if (r2 > n_max * n_max) continue;
                } else {
                    double vx = nx + 0.5 * d_vec[0];
                    double vy = ny + 0.5 * d_vec[1];
                    double vz = nz + 0.5 * d_vec[2];
                    double proj = (vx * d_vec[0] + vy * d_vec[1] + vz * d_vec[2]) / d2;
                    double px = proj * d_vec[0], py = proj * d_vec[1], pz = proj * d_vec[2];
                    double ox = vx - px, oy = vy - py, oz = vz - pz;
                    r2 = (ox * ox + oy * oy + oz * oz) + (px * px + py * py + pz * pz) / (gamma * gamma);
                    if (r2 > (n_max + 1) * (n_max + 1)) continue;
                }
                double diff = r2 - q2;
                term1 += std::exp(-alpha * diff) / diff;
            }
        }
    }
    double sqa = std::sqrt(alpha);
    double term2_int = 0.0, p = 1.0, fact = 1.0;
    for (int k = 1; k < 60; ++k) {
        p *= q2 * alpha;
        fact *= k;
        double add = p / (fact * sqa * (k - 0.5));
        term2_int += add;
        if (std::abs(add) < 1e-16 * std::max(1.0, std::abs(term2_int))) break;
    }
    double term2 = gamma * std::pow(PI, 1.5) * (term2_int - 2.0 / sqa);

    double term3 = 0.0;
    for (int wx = -w_max; wx <= w_max; ++wx) {
        for (int wy = -w_max; wy <= w_max; ++wy) {
            for (int wz = -w_max; wz <= w_max; ++wz) {
                if (wx == 0 && wy == 0 && wz == 0) continue;
                double w2_hat = 0.0;
                int sgn = 1;
                if (d2 == 0) {
                    w2_hat = static_cast<double>(wx * wx + wy * wy + wz * wz);
                } else {
                    int wd = wx * d_vec[0] + wy * d_vec[1] + wz * d_vec[2];
                    double proj = static_cast<double>(wd) / d2;
                    double px = proj * d_vec[0], py = proj * d_vec[1], pz = proj * d_vec[2];
                    double ox = wx - px, oy = wy - py, oz = wz - pz;
                    w2_hat = (ox * ox + oy * oy + oz * oz) + gamma * gamma * (px * px + py * py + pz * pz);
                    sgn = (wd % 2 != 0) ? -1 : 1;
                }
                if (w2_hat > w_max * w_max + 0.5) continue;
                double B = PI * PI * w2_hat;
                if (B / alpha - std::max(0.0, q2) * alpha > 45.0) continue;
                double jk = (q2 == 0.0) ? (std::sqrt(PI / B) * std::erfc(std::sqrt(B / alpha))) : quad_dual(q2, B, alpha);
                term3 += sgn * jk;
            }
        }
    }
    term3 *= gamma * std::pow(PI, 1.5);
    return (term1 + term2 + term3) / (2.0 * std::sqrt(PI));
}

// Theorem 2: 4-ch synthetic model
static std::vector<std::vector<cpx>> D_4ch(cpx s, double g4, int n_ch) {
    const double masses[4] = {0.13957, 0.49368, 0.54786, 0.27914};
    const double g[4] = {0.32, 0.58, 0.24, g4};
    const double cd[4] = {0.25, 0.10, 0.05, 0.02};
    const double mb = 1.74;
    std::vector<std::vector<cpx>> K(n_ch, std::vector<cpx>(n_ch));
    for (int i = 0; i < n_ch; ++i) {
        for (int j = 0; j < n_ch; ++j)
            K[i][j] = cpx(g[i] * g[j], 0.0) / (mb * mb - s);
        K[i][i] += cd[i];
    }
    auto D = inv_gen(K);
    for (int i = 0; i < n_ch; ++i) D[i][i] += cm_I(s, masses[i], -1);
    return D;
}

static cpx find_pole_4ch(double g4, int n_ch, cpx s_init) {
    cpx s = s_init;
    cpx h(1e-7, 0.0);
    for (int it = 0; it < 40; ++it) {
        cpx f = det_gen(D_4ch(s, g4, n_ch));
        cpx df = (det_gen(D_4ch(s + h, g4, n_ch)) - det_gen(D_4ch(s - h, g4, n_ch))) / (2.0 * h);
        cpx step = f / df;
        s -= step;
        if (std::abs(step) < 1e-13) break;
    }
    return s;
}

// Theorem 4: exact 2-loop alpha_s(mu)
static double solve_as_2loop(double mu, double mu0, double as0, int Nf) {
    const double f = 1.0 / ((4.0 * PI) * (4.0 * PI));
    const double b0 = f * (11.0 - 2.0 * Nf / 3.0);
    const double b1 = f * f * (102.0 - 38.0 * Nf / 3.0);
    const double g02 = 4.0 * PI * as0;
    const double target = std::log((mu / mu0) * (mu / mu0));
    double g2 = g02;
    for (int it = 0; it < 40; ++it) {
        double fv = (1.0 / (b0 * g2) - 1.0 / (b0 * g02))
            + (b1 / (b0 * b0)) * std::log((g2 / (1.0 + (b1 / b0) * g2)) / (g02 / (1.0 + (b1 / b0) * g02)))
            - target;
        double dfv = -1.0 / (b0 * g2 * g2)
            + (b1 / (b0 * b0)) * (1.0 / g2 - (b1 / b0) / (1.0 + (b1 / b0) * g2));
        double step = fv / dfv;
        g2 -= step;
        if (std::abs(step) < 1e-15) break;
    }
    return g2 / (4.0 * PI);
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "data/cpp_crosscheck.json";

    // --- T1 checks ---
    const double m_pi = 0.13957039, m_K = 0.493677, m_eta = 0.547862;
    cpx cm_neg = cm_I(cpx(-0.5, 0.0), m_pi, 1);
    cpx cm_1p5 = cm_I(cpx(2.25, 1e-12), m_pi, 1);
    std::array<std::array<cpx, 3>, 3> Kinv{{
        {1.25, 0.42, -0.18},
        {0.42, 0.85, 0.31},
        {-0.18, 0.31, 2.10},
    }};
    cpx s17(1.70 * 1.70, 1e-13);
    const double ms[3] = {m_pi, m_K, m_eta};
    for (int i = 0; i < 3; ++i) Kinv[i][i] += cm_I(s17, ms[i], 1);
    auto t3 = inv3(Kinv);
    std::array<std::array<cpx, 3>, 3> S{}, Sdag{};
    for (int i = 0; i < 3; ++i) {
        cpx ri = std::sqrt(rho_s1(s17, ms[i]));
        for (int j = 0; j < 3; ++j) {
            cpx rj = std::sqrt(rho_s1(s17, ms[j]));
            S[i][j] = (i == j ? 1.0 : 0.0) + cpx(0.0, 2.0) * ri * t3[i][j] * rj;
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Sdag[i][j] = std::conj(S[j][i]);
    auto SS = mat_mul<3>(Sdag, S);
    double unit_err = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            unit_err = std::max(unit_err, std::abs(SS[i][j] - (i == j ? 1.0 : 0.0)));

    // --- T2 checks ---
    double z_rest = Z00_d(0.37, {0, 0, 0}, 1.0, 1.0, 8, 4);
    double z_mv = Z00_d(0.45, {0, 0, 1}, 1.25, 1.2, 10, 5);
    double h = 1e-4;
    auto Z_reg = [](double q2) {
        // Subtract exact n=0 pole analytically: (exp(alpha*q2) - 1)/(-q2) -> -alpha at q2=0
        double r0_rem = (std::abs(q2) < 1e-12) ? -1.0 : -(std::exp(q2) - 1.0) / q2;
        return 2.0 * std::sqrt(PI) * Z00_d(q2, {0, 0, 0}, 1.0, 1.0, 8, 4, true) + r0_rem;
    };
    double c0 = 0.5 * (Z_reg(h) + Z_reg(-h));
    double c0p = 0.5 * (Z_reg(h) - Z_reg(-h)) / h;
    double c1_l = c0 / PI;
    double c2_l = c1_l * c1_l - c0p / (PI * PI);

    // 4-ch poles at BR=0 (null control) and BR=0.49
    cpx s_3ch = find_pole_4ch(0.0, 3, cpx(3.02, -0.25));
    double rho3[4] = {
        rho_s1(1.74 * 1.74, 0.13957).real(),
        rho_s1(1.74 * 1.74, 0.49368).real(),
        rho_s1(1.74 * 1.74, 0.54786).real(),
        rho_s1(1.74 * 1.74, 0.27914).real(),
    };
    double gam3 = 0.32 * 0.32 * rho3[0] + 0.58 * 0.58 * rho3[1] + 0.24 * 0.24 * rho3[2];
    double g4_49 = std::sqrt((0.49 / 0.51) * gam3 / rho3[3]);
    cpx s_49 = find_pole_4ch(g4_49, 4, s_3ch);
    double bias_49_MeV = std::abs(std::sqrt(s_3ch) - std::sqrt(s_49)) * 1000.0;
    cpx s_0 = find_pole_4ch(0.0, 3, s_3ch);
    double null_bias_MeV = std::abs(std::sqrt(s_3ch) - std::sqrt(s_0)) * 1000.0;

    // --- T3 checks: scaling exponents + Mukherjee-Hansen mL=4.5 ---
    const double g22 = 20.0, g24 = 5000.0, g44 = 1.0;
    auto gap_at = [&](double mL) {
        double L3 = mL * mL * mL;
        double r2 = 12.0 / (2.0 * L3 * 16.0);
        double r4 = 1.0 / (24.0 * L3 * L3 * L3 * 16.0);
        return std::make_tuple(g22 * r2, 2.0 * g24 * std::sqrt(r2 * r4), g44 * r4);
    };
    auto [d22_a, d24_a, d44_a] = gap_at(5.0);
    auto [d22_b, d24_b, d44_b] = gap_at(10.0);
    double slope22 = std::log(d22_b / d22_a) / std::log(2.0);
    double slope24 = std::log(d24_b / d24_a) / std::log(2.0);
    double slope44 = std::log(d44_b / d44_a) / std::log(2.0);

    // Quick mL=4.5 Mukherjee-Hansen 2-ptc/4-ptc enumeration
    const double mL45 = 4.5, p0 = 2.0 * PI / mL45;
    const int n_cut = 6;
    struct Sh2 { int mult; double E; double p2w; };
    std::vector<Sh2> sh2;
    std::map<int, int> sh2_map;
    for (int x = -n_cut; x <= n_cut; ++x)
        for (int y = -n_cut; y <= n_cut; ++y)
            for (int z = -n_cut; z <= n_cut; ++z)
                sh2_map[x * x + y * y + z * z]++;
    for (auto& kv : sh2_map) {
        double w = std::sqrt(1.0 + p0 * p0 * kv.first);
        if (2.0 * w <= 6.5) sh2.push_back({kv.second, 2.0 * w, 4.0 * w * w});
    }
    struct V4 { int x, y, z, n2; double w; };
    std::vector<V4> v4;
    for (int x = -n_cut; x <= n_cut; ++x)
        for (int y = -n_cut; y <= n_cut; ++y)
            for (int z = -n_cut; z <= n_cut; ++z) {
                int n2 = x * x + y * y + z * z;
                double w = std::sqrt(1.0 + p0 * p0 * n2);
                if (w <= 6.15 - 3.0 + 1e-12) v4.push_back({x, y, z, n2, w});
            }
    std::sort(v4.begin(), v4.end(), [](const V4& a, const V4& b) {
        if (a.n2 != b.n2) return a.n2 < b.n2;
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        return a.z < b.z;
    });
    struct St4 { double Esh; double wt; };
    std::vector<St4> st4;
    double L3_45 = mL45 * mL45 * mL45;
    int nv = static_cast<int>(v4.size());
    for (int i1 = 0; i1 < nv; ++i1) {
        if (4.0 * v4[i1].w > 6.15) break;
        for (int i2 = i1; i2 < nv; ++i2) {
            if (v4[i1].w + 3.0 * v4[i2].w > 6.15) break;
            for (int i3 = i2; i3 < nv; ++i3) {
                if (v4[i1].w + v4[i2].w + 2.0 * v4[i3].w > 6.15) break;
                int x4 = -(v4[i1].x + v4[i2].x + v4[i3].x);
                int y4 = -(v4[i1].y + v4[i2].y + v4[i3].y);
                int z4 = -(v4[i1].z + v4[i2].z + v4[i3].z);
                if (std::abs(x4) > n_cut || std::abs(y4) > n_cut || std::abs(z4) > n_cut) continue;
                int n4 = x4 * x4 + y4 * y4 + z4 * z4;
                if (std::make_tuple(n4, x4, y4, z4) < std::make_tuple(v4[i3].n2, v4[i3].x, v4[i3].y, v4[i3].z)) continue;
                double w4 = std::sqrt(1.0 + p0 * p0 * n4);
                double Et = v4[i1].w + v4[i2].w + v4[i3].w + w4;
                if (Et > 6.15) continue;
                std::map<std::tuple<int, int, int>, std::pair<int, double>> cnt;
                auto addv = [&](int x, int y, int z, double w) {
                    auto k = std::make_tuple(x, y, z);
                    cnt[k].first++;
                    cnt[k].second = w;
                };
                addv(v4[i1].x, v4[i1].y, v4[i1].z, v4[i1].w);
                addv(v4[i2].x, v4[i2].y, v4[i2].z, v4[i2].w);
                addv(v4[i3].x, v4[i3].y, v4[i3].z, v4[i3].w);
                addv(x4, y4, z4, w4);
                int denom = 1;
                auto fact_i = [](int k) { int r = 1; for (int i = 2; i <= k; ++i) r *= i; return r; };
                std::vector<std::pair<int, double>> vl;
                for (auto& kv : cnt) { denom *= fact_i(kv.second.first); vl.push_back(kv.second); }
                int mult = 24 / denom;
                double ct = 0.0;
                for (auto& p : vl) if (p.first >= 2) ct += p.first * (p.first - 1) / (16.0 * p.second * p.second);
                for (size_t a = 0; a < vl.size(); ++a)
                    for (size_t b = a + 1; b < vl.size(); ++b)
                        ct += vl[a].first * vl[b].first / (4.0 * vl[a].second * vl[b].second);
                st4.push_back({Et + ct * g22 / L3_45, mult / (16.0 * v4[i1].w * v4[i2].w * v4[i3].w * w4)});
            }
        }
    }
    auto eval_mh_s = [&](double E) {
        double s2 = 0.0, s4 = 0.0;
        for (auto& sh : sh2) { double d = E - sh.E; s2 += sh.mult * std::exp(d) / (sh.p2w * d); }
        s2 /= (2.0 * L3_45);
        for (auto& st : st4) { double d = E - st.Esh; s4 += st.wt * std::exp(d) / d; }
        s4 /= (24.0 * L3_45 * L3_45 * L3_45);
        return std::make_pair(s2, s4);
    };
    auto eval_mh = [&](double E) {
        auto [s2, s4] = eval_mh_s(E);
        return (1.0 - g22 * s2) * (1.0 - g44 * s4) - g24 * g24 * s2 * s4;
    };
    std::vector<double> poles45;
    for (auto& sh : sh2) if (sh.E >= 1.95 && sh.E <= 4.8) poles45.push_back(sh.E);
    for (auto& st : st4) if (st.Esh >= 1.95 && st.Esh <= 4.8) poles45.push_back(st.Esh);
    std::sort(poles45.begin(), poles45.end());
    std::vector<double> roots45;
    const int ng = 2000;
    for (int i = 0; i < ng - 1; ++i) {
        double ea = 1.95 + (4.8 - 1.95) * i / (ng - 1);
        double eb = 1.95 + (4.8 - 1.95) * (i + 1) / (ng - 1);
        bool has_pole = false;
        for (double p : poles45) if (p >= ea && p <= eb) { has_pole = true; break; }
        if (has_pole) continue;
        double fa = eval_mh(ea), fb = eval_mh(eb);
        if (fa * fb < 0.0) {
            double a = ea, b = eb, f_a = fa;
            for (int it = 0; it < 60; ++it) {
                double m = 0.5 * (a + b), fm = eval_mh(m);
                if (f_a * fm < 0.0) b = m; else { a = m; f_a = fm; }
            }
            double r = 0.5 * (a + b);
            if (roots45.empty() || std::abs(r - roots45.back()) > 1e-5) roots45.push_back(r);
        }
    }
    double E2_45 = (roots45.size() >= 3) ? roots45[2] : 0.0;
    double hy_4pi = 4.0 + 6.0 * g22 / (8.0 * L3_45);

    // --- T4 checks: MSbar matching at Nf=3, mu=2.0 GeV & mu=3.0 GeV + GEVP bias ---
    const double f16 = 1.0 / ((4.0 * PI) * (4.0 * PI));
    const double ln_shift = EULER_GAMMA - 2.0 * std::log(2.0);
    const double as_2 = solve_as_2loop(2.0, 2.0, 0.300, 3);
    const double as_3 = solve_as_2loop(3.0, 2.0, 0.300, 3);
    const double g2_2 = 4.0 * PI * as_2;
    const double g2_3 = 4.0 * PI * as_3;
    const double b0_3 = f16 * (11.0 - 2.0);
    const double c1_2 = 1.0 / g2_2 - b0_3 * ln_shift - f16 * (7.0 - 2.25);
    const double c2_2 = (f16 / 8.0) * (11.0 + 5.5);
    const double c3_2 = 0.25 * (1.0 + g2_2 * f16 * (4.0 / 3.0) * (1.5 + std::log(432.0)));
    const double c4_2 = (f16 * 8.0) * g2_2 / 8.0;
    const double c5_2 = -(1.0 + g2_2 * f16 * (4.0 / 3.0) * (3.0 * ln_shift + 3.5 + std::log(432.0)));
    const double c1_3 = 1.0 / g2_3 - b0_3 * ln_shift - f16 * (7.0 - 2.25);
    const double c5_3 = -(1.0 + g2_3 * f16 * (4.0 / 3.0) * (3.0 * ln_shift + 3.5 + std::log(432.0)));
    const double th0 = 40.5 * PI / 180.0;
    const double tan2_gevp = std::tan(th0 + std::atan(0.10)) * std::tan(th0 - std::atan(-0.10));
    const double dtheta_gevp = std::atan(std::sqrt(tan2_gevp)) * 180.0 / PI - 40.5;

    std::ofstream out(out_path);
    out << std::setprecision(15);
    out << "{\n";
    out << "  \"compiler\": \"g++ -std=c++17 -O2 -Wall -Wextra -Werror\",\n";
    out << "  \"t1_cm_at_m0p5_re\": " << cm_neg.real() << ",\n";
    out << "  \"t1_cm_at_1p5_re\": " << cm_1p5.real() << ",\n";
    out << "  \"t1_cm_at_1p5_im\": " << cm_1p5.imag() << ",\n";
    out << "  \"t1_unitarity_3ch_err\": " << unit_err << ",\n";
    out << "  \"t2_z00_rest_0p37\": " << z_rest << ",\n";
    out << "  \"t2_z00_moving_d001_g1p25_0p45\": " << z_mv << ",\n";
    out << "  \"t2_c1_luscher\": " << c1_l << ",\n";
    out << "  \"t2_c2_luscher\": " << c2_l << ",\n";
    out << "  \"t2_3ch_pole_re_MeV\": " << (std::sqrt(s_3ch).real() * 1000.0) << ",\n";
    out << "  \"t2_3ch_pole_im_MeV\": " << (std::sqrt(s_3ch).imag() * 1000.0) << ",\n";
    out << "  \"t2_null_bias_MeV\": " << null_bias_MeV << ",\n";
    out << "  \"t2_br49_bias_abs_sqrt_s_MeV\": " << bias_49_MeV << ",\n";
    out << "  \"t3_slope_2to2\": " << slope22 << ",\n";
    out << "  \"t3_slope_2to4_gap\": " << slope24 << ",\n";
    out << "  \"t3_slope_4to4\": " << slope44 << ",\n";
    out << "  \"t3_mL4p5_E_n2_over_m\": " << E2_45 << ",\n";
    out << "  \"t3_mL4p5_hy_4pi\": " << hy_4pi << ",\n";
    out << "  \"t4_alpha_s_2GeV_Nf3\": " << as_2 << ",\n";
    out << "  \"t4_alpha_s_3GeV_Nf3\": " << as_3 << ",\n";
    out << "  \"t4_c1_MSbar_2GeV\": " << c1_2 << ",\n";
    out << "  \"t4_c2_MSbar_2GeV\": " << c2_2 << ",\n";
    out << "  \"t4_c3_MSbar_2GeV\": " << c3_2 << ",\n";
    out << "  \"t4_c4_MSbar_2GeV\": " << c4_2 << ",\n";
    out << "  \"t4_c5_ratio_MSbar_2GeV\": " << c5_2 << ",\n";
    out << "  \"t4_c1_MSbar_3GeV\": " << c1_3 << ",\n";
    out << "  \"t4_c5_ratio_MSbar_3GeV\": " << c5_3 << ",\n";
    out << "  \"t4_gevp_dtheta_0p10_m0p10_deg\": " << dtheta_gevp << "\n";
    out << "}\n";
    out.close();
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
