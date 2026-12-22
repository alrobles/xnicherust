#![allow(clippy::excessive_precision)]
//! Pure-Rust IEEE-754 special functions (`lgamma`, `lbeta`, `erfc`, `pnorm`,
//! `qnorm`, `pbeta`, `qbeta`) and `Xoshiro256**` PRNG. Zero `unsafe`, zero deps.

use crate::math_backend::{m_cos, m_exp, m_exp_m1, m_floor, m_ln, m_ln_1p, m_powf, m_sqrt};
use core::f64::consts::{FRAC_1_SQRT_2, LN_2, TAU};

pub(crate) const EPS_UNIT: f64 = 1.0e-12;
pub(crate) const EPS_OPEN: f64 = 1.0e-15;
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

#[inline]
pub fn sigmoid_clamped(v: f64) -> f64 {
    let u = 1.0 / (1.0 + m_exp(-v));
    u.clamp(EPS_UNIT, 1.0 - EPS_UNIT)
}

#[inline]
pub fn logit_clamped(u: f64) -> f64 {
    let uc = u.clamp(EPS_UNIT, 1.0 - EPS_UNIT);
    m_ln(uc / (1.0 - uc))
}

/// Natural logarithm of the Gamma function `ln(Gamma(x))` for `x > 0`.
pub fn lgamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 || !x.is_finite() {
        return f64::INFINITY;
    }
    if x < 0.5 {
        return lgamma_ge_half(x + 1.0) - m_ln(x);
    }
    if x >= 100.0 {
        let inv_x = 1.0 / x;
        let t = inv_x * inv_x;
        let asymp = (1.0 / 12.0)
            - t * ((1.0 / 360.0)
                - t * ((1.0 / 1260.0) - t * ((1.0 / 1680.0) - t * (1.0 / 1188.0))));
        return (x - 0.5) * m_ln(x) - x + HALF_LN_2PI + inv_x * asymp;
    }
    lgamma_ge_half(x)
}

fn lgamma_1p_small(u: f64) -> f64 {
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
    const COEFFS: [f64; 25] = [
        0.822_467_033_424_113_2,
        -0.400_685_634_386_531_4,
        0.270_580_808_427_784_55,
        -0.207_385_551_028_673_99,
        0.169_557_176_997_408_2,
        -0.144_049_896_768_846_12,
        0.125_509_669_524_743_04,
        -0.111_334_265_869_564_69,
        0.100_099_457_512_781_81,
        -0.090_954_017_145_829_04,
        0.083_353_840_546_109,
        -0.076_932_516_411_352_19,
        0.071_432_946_295_361_34,
        -0.066_668_705_882_420_47,
        0.062_500_951_197_367_26,
        -0.058_823_942_029_699_36,
        0.055_555_733_890_980_476,
        -0.052_631_648_604_327_32,
        0.050_000_024_808_862_75,
        -0.047_619_057_441_759_71,
        0.045_454_549_134_570_55,
        -0.043_478_262_270_600_8,
        0.041_666_667_229_231_316,
        -0.040_000_000_219_688_33,
        0.038_461_538_547_842_875,
    ];
    let mut poly = 0.0;
    for &c in COEFFS.iter().rev() {
        poly = poly * u + c;
    }
    u * (-EULER_GAMMA + u * poly)
}

fn lgamma_ge_half(x: f64) -> f64 {
    if (x - 1.0).abs() <= 0.25 {
        return lgamma_1p_small(x - 1.0);
    }
    if (x - 2.0).abs() <= 0.25 {
        let u = x - 2.0;
        return m_ln_1p(u) + lgamma_1p_small(u);
    }
    const LANCZOS_G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut ag = P[0];
    for (i, &pi) in P.iter().enumerate().skip(1) {
        ag += pi / (z + (i as f64));
    }
    let t = z + LANCZOS_G + 0.5;
    HALF_LN_2PI + m_ln(ag) + (z + 0.5) * m_ln(t) - t
}

/// Natural logarithm of the Beta function `ln B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b)`.
#[inline]
pub fn lbeta(a: f64, b: f64) -> f64 {
    lgamma(a) + lgamma(b) - lgamma(a + b)
}

/// Cody (1969) rational approximation to `erfc(x)` for all real `x` (`< 1e-15` rel error).
pub fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc_approx(-x);
    }
    if x > 26.6 {
        return 0.0;
    }
    if x <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_5,
            113.864_154_151_050_16,
            377.485_237_685_302,
            3_209.377_589_138_469_4,
            0.185_777_706_184_603_15,
        ];
        const B: [f64; 4] = [
            23.601_290_952_344_12,
            244.024_637_934_444_17,
            1_282.616_526_077_372_3,
            2_844.236_833_439_170_6,
        ];
        let x2 = x * x;
        let num = (((A[4] * x2 + A[0]) * x2 + A[1]) * x2 + A[2]) * x2 + A[3];
        let den = (((x2 + B[0]) * x2 + B[1]) * x2 + B[2]) * x2 + B[3];
        return 1.0 - x * (num / den);
    }
    if x <= 4.0 {
        const C: [f64; 9] = [
            0.564_188_496_988_670_1,
            8.883_149_794_388_376,
            66.119_190_637_141_63,
            298.635_138_197_400_1,
            881.952_221_241_769_1,
            1_712.047_612_634_070_6,
            2_051.078_377_826_071_5,
            1_230.339_354_797_997_2,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            15.744_926_110_709_835,
            117.693_950_891_312_5,
            537.181_101_862_009_9,
            1_621.389_574_566_690_2,
            3_290.799_235_733_459_6,
            4_362.619_090_143_247,
            3_439.367_674_143_721_6,
            1_230.339_354_803_749_4,
        ];
        let mut num = C[8];
        for &ci in &C[..8] {
            num = num * x + ci;
        }
        let mut den = 1.0;
        for &di in &D {
            den = den * x + di;
        }
        let y = m_floor(x * x * 16.0) / 16.0;
        let del = (x - y) * (x + y);
        return m_exp(-y * y) * m_exp(-del) * (num / den);
    }
    const P: [f64; 6] = [
        0.305_326_634_961_232_34,
        0.360_344_899_949_804_44,
        0.125_781_726_111_229_25,
        0.016_083_785_148_742_277,
        6.587_491_615_298_378e-4,
        0.016_315_387_137_302_098,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_4,
        0.527_905_102_951_428_4,
        0.060_518_341_312_441_32,
        0.002_335_204_976_268_692,
    ];
    let x2_inv = 1.0 / (x * x);
    let mut num = P[5];
    for &pi in &P[..5] {
        num = num * x2_inv + pi;
    }
    let mut den = 1.0;
    for &qi in &Q {
        den = den * x2_inv + qi;
    }
    let y = m_floor(x * x * 16.0) / 16.0;
    let del = (x - y) * (x + y);
    let frac = 0.564_189_583_547_756_3 - x2_inv * (num / den);
    m_exp(-y * y) * m_exp(-del) * (frac / x)
}

/// Standard normal CDF `Phi(z)`.
#[inline]
pub fn pnorm(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z >= 0.0 {
        1.0 - 0.5 * erfc_approx(z * FRAC_1_SQRT_2)
    } else {
        0.5 * erfc_approx(-z * FRAC_1_SQRT_2)
    }
}

/// Standard normal quantile `Phi^{-1}(u)` for `u in (0, 1)` (`< 1e-15` accuracy).
pub fn qnorm(u: f64) -> f64 {
    if u.is_nan() || !(0.0..=1.0).contains(&u) {
        return f64::NAN;
    }
    if u == 0.0 {
        return f64::NEG_INFINITY;
    }
    if u == 1.0 {
        return f64::INFINITY;
    }
    if (u - 0.5).abs() < 1.0e-16 {
        return 0.0;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let mut z = if u < 0.02425 {
        let q = m_sqrt(-2.0 * m_ln(u));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if u <= 0.97575 {
        let q = u - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = m_sqrt(-2.0 * m_ln(1.0 - u));
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley refinement step for full IEEE-754 precision
    let err = pnorm(z) - u;
    let pdf = INV_SQRT_2PI * m_exp(-0.5 * z * z);
    if pdf > 1.0e-300 {
        let step = err / pdf;
        z -= step / (1.0 + 0.5 * z * step);
    }
    z
}

fn betacf(x: f64, a: f64, b: f64) -> f64 {
    const MAX_IT: usize = 400;
    const EPS: f64 = 3.0e-15;
    const TINY: f64 = 1.0e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete Beta `I_x(a, b)` for `a > 0, b > 0`.
pub fn pbeta(x: f64, a: f64, b: f64) -> f64 {
    if x.is_nan() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if (a - 1.0).abs() < 1.0e-15 && (b - 1.0).abs() < 1.0e-15 {
        return x;
    }
    let lb = lbeta(a, b);
    let front = m_exp(a * m_ln(x) + b * m_ln_1p(-x) - lb);
    if x < (a + 1.0) / (a + b + 2.0) {
        (front * betacf(x, a, b) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - front * betacf(1.0 - x, b, a) / b).clamp(0.0, 1.0)
    }
}

/// Exact quantile `I_x(a, b) = u` for `u in [0, 1]` and `a, b > 0`.
pub fn qbeta(u: f64, a: f64, b: f64) -> f64 {
    if u.is_nan() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    if (a - 1.0).abs() < 1.0e-15 && (b - 1.0).abs() < 1.0e-15 {
        return u;
    }
    if (a - b).abs() < 1.0e-15 && (u - 0.5).abs() < 1.0e-16 {
        return 0.5;
    }
    if (a - 1.0).abs() < 1.0e-15 {
        return -m_exp_m1(m_ln_1p(-u) / b);
    }
    if (b - 1.0).abs() < 1.0e-15 {
        return m_exp(m_ln(u) / a);
    }
    if u > 0.5 {
        return 1.0 - qbeta(1.0 - u, b, a);
    }

    let lb = lbeta(a, b);
    let mut x = if a > 1.0 && b > 1.0 {
        let mu = a / (a + b);
        let sd = m_sqrt(a * b / ((a + b) * (a + b) * (a + b + 1.0)));
        let norm_g = mu + sd * qnorm(u);
        if norm_g > 0.0 && norm_g < 1.0 {
            norm_g
        } else {
            m_powf(u * a * m_exp(lb), 1.0 / a).clamp(1.0e-12, mu)
        }
    } else {
        let tail = m_powf(u * a * m_exp(lb), 1.0 / a);
        tail.clamp(1.0e-300, 0.5)
    };
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;

    for _ in 0..96 {
        let fx = pbeta(x, a, b) - u;
        if fx.abs() <= 1.0e-15 * u.max(1.0e-300) {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = (a - 1.0) * m_ln(x) + (b - 1.0) * m_ln_1p(-x) - lb;
        let next = if log_pdf > -680.0 {
            let pdf = m_exp(log_pdf);
            let d1 = fx / pdf;
            let d2_over_d1 = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
            let denom = 1.0 - 0.5 * d1 * d2_over_d1;
            if denom.abs() > 0.1 {
                x - d1 / denom
            } else {
                x - d1
            }
        } else if lo > 0.0 && hi / lo > 100.0 {
            m_sqrt(lo * hi)
        } else {
            0.5 * (lo + hi)
        };
        x = if next > lo && next < hi {
            next
        } else if lo > 0.0 && hi / lo > 100.0 {
            m_sqrt(lo * hi)
        } else if lo > 0.0 {
            0.5 * (lo + hi)
        } else {
            (0.5 * (lo + hi)).min(0.1 * hi).max(1.0e-300)
        };
        if (hi - lo) <= 1.0e-14 * x.max(1.0e-300) {
            break;
        }
    }
    x
}

/// Fast `Xoshiro256**` PRNG seeded via `SplitMix64`.
pub struct Xoshiro256ss {
    s: [u64; 4],
}

impl Xoshiro256ss {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut sm = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [sm(), sm(), sm(), sm()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let res = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        u.clamp(1.0e-15, 1.0 - 1.0e-15)
    }

    #[inline]
    pub fn standard_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        m_sqrt(-2.0 * m_ln(u1)) * m_cos(TAU * u2)
    }

    pub fn gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let g = self.gamma(alpha + 1.0);
            return g * m_powf(self.next_open01(), 1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / m_sqrt(9.0 * d);
        loop {
            let x = self.standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_open01();
            if u < 1.0 - 0.0331 * x * x * x * x {
                return d * v3;
            }
            if m_ln(u) < 0.5 * x * x + d * (1.0 - v3 + m_ln(v3)) {
                return d * v3;
            }
        }
    }

    #[inline]
    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        let ga = self.gamma(a);
        let gb = self.gamma(b);
        let s = ga + gb;
        if s > 0.0 {
            (ga / s).clamp(1.0e-15, 1.0 - 1.0e-15)
        } else {
            0.5
        }
    }

    #[inline]
    pub fn standard_logistic(&mut self) -> f64 {
        let u = self.next_open01();
        m_ln(u / (1.0 - u))
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn half_ln_2pi() -> f64 {
    HALF_LN_2PI
}

#[allow(dead_code)]
#[inline]
pub(crate) fn ln_2() -> f64 {
    LN_2
}
