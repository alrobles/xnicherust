//! Math backend: safe `std` `f64` intrinsics when `std` is enabled,
//! or C99 `libm` FFI wrappers in `#![no_std]` mode.

#[cfg(not(feature = "std"))]
unsafe extern "C" {
    fn cos(x: f64) -> f64;
    fn exp(x: f64) -> f64;
    fn expm1(x: f64) -> f64;
    fn floor(x: f64) -> f64;
    fn log(x: f64) -> f64;
    fn log1p(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
    fn sqrt(x: f64) -> f64;
    fn tanh(x: f64) -> f64;
}

#[inline]
pub(crate) fn m_exp(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.exp()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { exp(x) }
    }
}

#[inline]
pub(crate) fn m_ln(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.ln()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { log(x) }
    }
}

#[inline]
pub(crate) fn m_ln_1p(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.ln_1p()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { log1p(x) }
    }
}

#[inline]
pub(crate) fn m_exp_m1(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.exp_m1()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { expm1(x) }
    }
}

#[inline]
pub(crate) fn m_sqrt(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { sqrt(x) }
    }
}

#[inline]
pub(crate) fn m_powf(x: f64, y: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.powf(y)
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { pow(x, y) }
    }
}

#[inline]
pub(crate) fn m_tanh(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.tanh()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { tanh(x) }
    }
}

#[inline]
pub(crate) fn m_floor(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.floor()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { floor(x) }
    }
}

#[inline]
pub(crate) fn m_cos(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.cos()
    }
    #[cfg(not(feature = "std"))]
    {
        unsafe { cos(x) }
    }
}
