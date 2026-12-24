/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_math.h
 * @status complete
 * @issues None
 * @todo   None
 * @brief  deterministic sin, cos, atan2, sigmoid and Mish for the vocoder kernels
 * (vocoder_ops.cu) and their C references (cuda/fc_vocoder_ref.c)
 *
 * Built on encoder_math.h (its exp and IEEE-op macros), for the same reason: the CUDA
 * math library and libm differ, so a kernel calling sinf or atan2f cannot be bit-exact
 * against a C reference. Only IEEE add, mul, fma, div, sqrt and floor appear here, in a
 * fixed order; the host build needs -fno-fast-math -ffp-contract=off.
 *
 *   fc_vm_sincos_quarter(q, r)  sin and cos of (q + r) quarter turns, |r| <= 0.5: Taylor
 *                               to theta^19 / theta^20 on theta = r * pi/2 (|theta| <= pi/4).
 *   fc_vm_sincos_turns(x)       sin and cos of 2 pi x: x reduced mod 1 exactly, nearest
 *                               quarter turn split off exactly. Phases kept in turns
 *                               (sinegen) never meet a large radian argument.
 *   fc_vm_twiddle(m, n)         cos and sin of 2 pi m / n from integers: exact 0 / +-1 at
 *                               multiples of a quarter turn (DFT bins 0 and n/2 stay real).
 *   fc_vm_sincos(x), fc_vm_sin(x)  sin (and cos) of x radians: Cody-Waite reduction by pi/2 in two parts
 *                               (accurate for |x| <= 1e9; larger finite x gives 0, inf/NaN NaN).
 *   fc_vm_atan2(y, x)           atan of |y/x| or |x/y| (<= 1), two half-angle reductions
 *                               (u / (1 + sqrt(1 + u^2))), 11-term series, quadrant from the
 *                               signs (a -0 y gives -pi for x < 0, as C's atan2).
 *   fc_vm_tanh(x), fc_vm_tanhf(x)  tanh in double: expm1 series below |x| = 0.5, exp above.
 *   fc_vm_sigmoidf(x)           1 / (1 + exp(-x)), double, rounded once.
 *   fc_vm_mishf(x)              x tanh(softplus(x)) = x n / (n + 2), n = e^x (e^x + 2), in
 *                               double; x >= 20 returns x (as softplus's threshold).
 *   fc_vm_gelu_tanhf(x)         0.5 x (1 + tanh(u)) as x / (1 + e^(-2u)), double,
 *                               rounded once.
 * Accuracy against libm (cuda/tests/test_vocoder_math.c): sin, cos and atan2 within a few
 * double ulps; the float functions at most 1 float ulp from libm's double rounded to float.
 */
#ifndef FC_VOCODER_MATH_H
#define FC_VOCODER_MATH_H

#include "encoder_math.h"

#if defined(__CUDACC__) || defined(__CUDA__)
#define FC_VM_DSQRT(a) __dsqrt_rn(a)
#define FC_VM_SIGNBIT(a) (__double_as_longlong(a) < 0)
#else
#define FC_VM_DSQRT(a) sqrt(a)
static inline int fc_vm_signbit_host(double a) { int64_t u; memcpy(&u, &a, sizeof u); return u < 0; }
#define FC_VM_SIGNBIT(a) fc_vm_signbit_host(a)
#endif

#define FC_VM_PIO2 1.57079632679489661923              /* pi/2 rounded */
#define FC_VM_PIO2_HI 1.57079632673412561417e+00       /* pi/2, 33 high bits (fdlibm pio2_1) */
#define FC_VM_PIO2_LO 6.07710050650619224932e-11       /* pi/2 - FC_VM_PIO2_HI (pio2_1t) */
#define FC_VM_PI_HI 3.14159265358979311600e+00         /* pi rounded */
#define FC_VM_PI_LO 1.22464679914735317720e-16         /* pi - FC_VM_PI_HI */
#define FC_VM_PIO2_RLO 6.12323399573676588614e-17      /* pi/2 - FC_VM_PIO2 */
#define FC_VM_2_OVER_PI 0.63661977236758134308
#ifndef FC_VM_ATAN_HALVINGS
#define FC_VM_ATAN_HALVINGS 2   /* test_vocoder_math.c red 1: 0 */
#endif

/* sin(theta) and cos(theta), |theta| <= pi/4: Horner in theta^2 over the Taylor terms. */
FC_EM_FN void fc_vm_sincos_small(double t, double *s, double *c)
{
    double t2 = FC_EM_DMUL(t, t);
    /* sin: t (1 - t^2/3! + ... - t^18/19!) */
    double ps = -1.0 / 121645100408832000.0;            /* -1/19! */
    ps = FC_EM_DFMA(ps, t2, 1.0 / 355687428096000.0);   /* 1/17! */
    ps = FC_EM_DFMA(ps, t2, -1.0 / 1307674368000.0);
    ps = FC_EM_DFMA(ps, t2, 1.0 / 6227020800.0);
    ps = FC_EM_DFMA(ps, t2, -1.0 / 39916800.0);
    ps = FC_EM_DFMA(ps, t2, 1.0 / 362880.0);
    ps = FC_EM_DFMA(ps, t2, -1.0 / 5040.0);
    ps = FC_EM_DFMA(ps, t2, 1.0 / 120.0);
    ps = FC_EM_DFMA(ps, t2, -1.0 / 6.0);
    ps = FC_EM_DMUL(ps, t2);
    *s = FC_EM_DFMA(ps, t, t);
    /* cos: 1 - t^2/2! + ... + t^20/20! */
    double pc = 1.0 / 2432902008176640000.0;            /* 1/20! */
    pc = FC_EM_DFMA(pc, t2, -1.0 / 6402373705728000.0);
    pc = FC_EM_DFMA(pc, t2, 1.0 / 20922789888000.0);
    pc = FC_EM_DFMA(pc, t2, -1.0 / 87178291200.0);
    pc = FC_EM_DFMA(pc, t2, 1.0 / 479001600.0);
    pc = FC_EM_DFMA(pc, t2, -1.0 / 3628800.0);
    pc = FC_EM_DFMA(pc, t2, 1.0 / 40320.0);
    pc = FC_EM_DFMA(pc, t2, -1.0 / 720.0);
    pc = FC_EM_DFMA(pc, t2, 1.0 / 24.0);
    pc = FC_EM_DFMA(pc, t2, -0.5);
    *c = FC_EM_DFMA(pc, t2, 1.0);
}

/* Rotate (sin theta, cos theta) by q quarter turns (q taken mod 4). */
FC_EM_FN void fc_vm_quadrant(int q, double s0, double c0, double *s, double *c)
{
    switch (q & 3) {
    case 0: *s = s0; *c = c0; break;
    case 1: *s = c0; *c = -s0; break;
    case 2: *s = -s0; *c = -c0; break;
    default: *s = -c0; *c = s0; break;
    }
}

/* sin and cos of (q + r) quarter turns, |r| <= 0.5. r == 0 gives exact 0 / +-1. */
FC_EM_FN void fc_vm_sincos_quarter(int q, double r, double *s, double *c)
{
    double s0, c0;
    fc_vm_sincos_small(FC_EM_DMUL(r, FC_VM_PIO2), &s0, &c0);
    fc_vm_quadrant(q, s0, c0, s, c);
}

/* sin and cos of 2 pi x. x - floor(x) and 4 f - nearest integer are exact. */
FC_EM_FN void fc_vm_sincos_turns(double x, double *s, double *c)
{
    double f = FC_EM_DSUB(x, FC_EM_DFLOOR(x));   /* [0, 1] (1 only by rounding of tiny -x) */
    double m = FC_EM_DMUL(f, 4.0);
    double qd = FC_EM_DFLOOR(FC_EM_DADD(m, 0.5));
    fc_vm_sincos_quarter((int)qd, FC_EM_DSUB(m, qd), s, c);
}

/* cos and sin of 2 pi m / n (integers, n > 0): the quarter turn and its remainder are
 * split in integers, so multiples of n/4 are exact. */
FC_EM_FN void fc_vm_twiddle(int m, int n, double *c, double *s)
{
    long long mm = (long long)m % n;
    if (mm < 0)
        mm += n;
    long long four = 4 * mm;
    long long q = four / n, rem = four - q * n;   /* 4m = q n + rem, 0 <= rem < n */
    if (2 * rem > n) {
        q++;
        rem -= n;
    }
    fc_vm_sincos_quarter((int)q, FC_EM_DDIV((double)rem, (double)n), s, c);
}

/* sin and cos of x radians. */
FC_EM_FN void fc_vm_sincos(double x, double *s, double *c)
{
    double ax = x < 0.0 ? -x : x;
    if (!(ax <= 1.0e9)) {   /* huge: 0 and 1; inf / NaN: NaN */
        int huge = ax > 1.0e9 && ax - ax == 0.0;
        *s = huge ? 0.0 : FC_EM_DSUB(x, x);
        *c = huge ? 1.0 : *s;
        return;
    }
    double kd = FC_EM_DFLOOR(FC_EM_DFMA(x, FC_VM_2_OVER_PI, 0.5));
    double r = FC_EM_DFMA(-kd, FC_VM_PIO2_HI, x);
#if !defined(FC_VM_RED) || FC_VM_RED != 2
    r = FC_EM_DFMA(-kd, FC_VM_PIO2_LO, r);   /* red 2 drops the low part */
#endif
    double s0, c0;
    fc_vm_sincos_small(r, &s0, &c0);
    fc_vm_quadrant((int)(long long)kd, s0, c0, s, c);
}

/* sin of x radians. */
FC_EM_FN double fc_vm_sin(double x)
{
    double s, c;
    fc_vm_sincos(x, &s, &c);
    return s;
}

/* atan(t) for 0 <= t <= 1: t -> t / (1 + sqrt(1 + t^2)) twice (atan halves each time),
 * then the odd series to u^21 on |u| <= 0.0985, times 4. */
FC_EM_FN double fc_vm_atan_unit(double t)
{
    for (int i = 0; i < FC_VM_ATAN_HALVINGS; i++)
        t = FC_EM_DDIV(t, FC_EM_DADD(1.0, FC_VM_DSQRT(FC_EM_DFMA(t, t, 1.0))));
    double u2 = FC_EM_DMUL(t, t);
    double p = 1.0 / 21.0;
    p = FC_EM_DFMA(p, -u2, 1.0 / 19.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 17.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 15.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 13.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 11.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 9.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 7.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 5.0);
    p = FC_EM_DFMA(p, -u2, 1.0 / 3.0);
    p = FC_EM_DMUL(FC_EM_DMUL(p, -u2), t);
    return FC_EM_DMUL(FC_EM_DADD(t, p), 4.0);
}

/* atan2(y, x) in (-pi, pi]; atan2(+-0, x >= +0) = +-0, atan2(+-0, x < 0) = +-pi. */
FC_EM_FN double fc_vm_atan2(double y, double x)
{
    if (y != y || x != x)
        return FC_EM_DADD(x, y);
    int neg_y = FC_VM_SIGNBIT(y);
    double ax = x < 0.0 ? -x : x, ay = y < 0.0 ? -y : y;
    double a;
    if (ay == 0.0) {
        a = FC_VM_SIGNBIT(x) ? FC_VM_PI_HI : 0.0;
    } else if (ay <= ax) {
        a = fc_vm_atan_unit(FC_EM_DDIV(ay, ax));
        if (x < 0.0)
            a = FC_EM_DADD(FC_EM_DSUB(FC_VM_PI_HI, a), FC_VM_PI_LO);
    } else {
        double b = fc_vm_atan_unit(FC_EM_DDIV(ax, ay));   /* angle from the y axis */
        a = x < 0.0 ? FC_EM_DADD(FC_EM_DADD(FC_VM_PIO2, b), FC_VM_PIO2_RLO)
                    : FC_EM_DADD(FC_EM_DSUB(FC_VM_PIO2, b), FC_VM_PIO2_RLO);
    }
    return neg_y ? -a : a;
}

/* expm1(y) for |y| <= 1: Horner over 1/n!, n = FC_VM_EXPM1_TERMS .. 1 (constants folded by the
 * compiler, IEEE on both sides; the loop unrolls to immediates on the device). */
#define FC_VM_EXPM1_TERMS 20
FC_EM_FN double fc_vm_expm1_small(double y)
{
    const double inv_fact[21] = {
        1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0,
        1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0, 1.0 / 39916800.0, 1.0 / 479001600.0,
        1.0 / 6227020800.0, 1.0 / 87178291200.0, 1.0 / 1307674368000.0,
        1.0 / 20922789888000.0, 1.0 / 355687428096000.0, 1.0 / 6402373705728000.0,
        1.0 / 121645100408832000.0, 1.0 / 2432902008176640000.0,
    };
    double p = inv_fact[FC_VM_EXPM1_TERMS];
#if defined(__CUDACC__) || defined(__CUDA__)
#pragma unroll
#endif
    for (int n = FC_VM_EXPM1_TERMS - 1; n >= 1; n--)
        p = FC_EM_DFMA(p, y, inv_fact[n]);
    return FC_EM_DMUL(p, y);
}

/* tanh in double: |x| < 0.5 through e / (e + 2), e = expm1(2|x|) (no cancellation near 0);
 * else (1 - e) / (1 + e), e = exp(-2|x|); |x| >= 20 is +-1 (tanh(20) rounds to 1). */
FC_EM_FN double fc_vm_tanh(double x)
{
    double ax = x < 0.0 ? -x : x;
    double r;
    if (ax >= 20.0) {
        r = 1.0;
    } else if (ax < 0.5) {
        double e = fc_vm_expm1_small(FC_EM_DMUL(2.0, ax));
        r = FC_EM_DDIV(e, FC_EM_DADD(e, 2.0));
    } else {
        double e = fc_em_exp(FC_EM_DMUL(-2.0, ax));
        r = FC_EM_DDIV(FC_EM_DSUB(1.0, e), FC_EM_DADD(1.0, e));
    }
    return x < 0.0 ? -r : r;
}

/* tanh of a float, rounded once to float (LSTM gates, the harmonic source's merge). */
FC_EM_FN float fc_vm_tanhf(float x)
{
    return (float)fc_vm_tanh((double)x);
}

/* 1 / (1 + exp(-x)), rounded once to float (LSTM gates). */
FC_EM_FN float fc_vm_sigmoidf(float xf)
{
    double x = (double)xf;
    return (float)FC_EM_DDIV(1.0, FC_EM_DADD(1.0, fc_em_exp(-x)));
}

/* Mish: x tanh(log(1 + e^x)). With e = e^x, tanh(log(1 + e)) = e (e + 2) / (e (e + 2) + 2),
 * so no log is needed. */
FC_EM_FN float fc_vm_mishf(float xf)
{
#if !defined(FC_VM_RED) || FC_VM_RED != 3
    if (xf >= 20.0f)   /* red 3 drops the cutoff: e^x overflows */
        return xf;
#endif
    double x = (double)xf;
    double e = fc_em_exp(x);
    double n = FC_EM_DMUL(e, FC_EM_DADD(e, 2.0));
    return (float)FC_EM_DDIV(FC_EM_DMUL(x, n), FC_EM_DADD(n, 2.0));
}

/* GELU, tanh form (PyTorch approximate = "tanh"): 0.5 x (1 + tanh(u)), u = sqrt(2 / pi) (x +
 * 0.044715 x^3), computed as x / (1 + e^(-2u)) (the same value; 1 + tanh(u) cancels for x
 * below about -4), in double, rounded once to float. */
#define FC_VM_SQRT_2_OVER_PI 0.79788456080286535588
FC_EM_FN float fc_vm_gelu_tanhf(float xf)
{
    double x = (double)xf;
    double x3 = FC_EM_DMUL(FC_EM_DMUL(x, x), x);
#if !defined(FC_VM_RED) || FC_VM_RED != 4
    double u = FC_EM_DMUL(FC_VM_SQRT_2_OVER_PI, FC_EM_DFMA(0.044715, x3, x));
#else
    double u = FC_EM_DMUL(FC_VM_SQRT_2_OVER_PI, FC_EM_DFMA(0.0447, x3, x));   /* red 4 */
#endif
    return (float)FC_EM_DDIV(x, FC_EM_DADD(1.0, fc_em_exp(FC_EM_DMUL(-2.0, u))));
}

#endif /* FC_VOCODER_MATH_H */
