"""R's optim() (methods "Nelder-Mead" and "BFGS") and uniroot(), ported line by line from R 4.6.1.

Sources: src/library/stats/R/optim.R and nlm.R (the R wrappers), src/library/stats/src/optim.c
(fminfn, fmingr: parscale, fnscale and the finite-difference gradient), src/appl/optim.c (nmmin,
vmmin) and src/library/stats/src/zeroin.c (R_zeroin2). Python floats are IEEE doubles and every
operation is done in R's order, so the results equal R's. Only the methods and options SIRAT uses
are ported.
"""

import math
import sys
import warnings

import numpy as np

DBL_EPSILON = sys.float_info.epsilon


class _OptStruct:
    def __init__(self, fn, fnscale, parscale, ndeps):
        self.fn = fn
        self.fnscale = fnscale
        self.parscale = parscale
        self.ndeps = ndeps


def _call(OS, x):
    s = np.asarray(OS.fn(np.array(x, dtype=float)), dtype=float).reshape(-1)
    if s.size != 1:
        raise ValueError(f"objective function in optim evaluates to length {s.size} not 1")
    return float(s[0])


def _fminfn(n, p, OS):
    x = [0.0] * n
    for i in range(n):
        if not math.isfinite(p[i]):
            raise ValueError("non-finite value supplied by optim")
        x[i] = p[i] * OS.parscale[i]
    return _call(OS, x) / OS.fnscale


def _fmingr(n, p, df, OS):
    x = [p[i] * OS.parscale[i] for i in range(n)]
    for i in range(n):
        eps = OS.ndeps[i]
        x[i] = (p[i] + eps) * OS.parscale[i]
        val1 = _call(OS, x) / OS.fnscale
        x[i] = (p[i] - eps) * OS.parscale[i]
        val2 = _call(OS, x) / OS.fnscale
        df[i] = (val1 - val2) / (2 * eps)
        if not math.isfinite(df[i]):
            raise ValueError(f"non-finite finite-difference value [{i + 1}]")
        x[i] = p[i] * OS.parscale[i]


_stepredn = 0.2
_acctol = 0.0001
_reltest = 10.0


def _vmmin(n0, b, fminfn, fmingr, maxit, trace, mask, abstol, reltol, nREPORT, ex):
    """BFGS variable-metric method (appl/optim.c). Returns (Fmin, fncount, grcount, fail); b is updated."""
    iter_ = 0
    if maxit <= 0:
        return fminfn(n0, b, ex), 0, 0, 0
    if nREPORT <= 0:
        raise ValueError('REPORT must be > 0 (method = "BFGS")')
    l = [i for i in range(n0) if mask[i]]
    n = len(l)
    g = [0.0] * n0
    t = [0.0] * n
    X = [0.0] * n
    c = [0.0] * n
    B = [[0.0] * (i + 1) for i in range(n)]
    f = fminfn(n0, b, ex)
    if not math.isfinite(f):
        raise ValueError("initial value in 'vmmin' is not finite")
    if trace:
        print("initial  value %f " % f)
    Fmin = f
    funcount = gradcount = 1
    fmingr(n0, b, g, ex)
    iter_ += 1
    ilast = gradcount

    while True:
        if ilast == gradcount:
            for i in range(n):
                for j in range(i):
                    B[i][j] = 0.0
                B[i][i] = 1.0
        for i in range(n):
            X[i] = b[l[i]]
            c[i] = g[l[i]]
        gradproj = 0.0
        for i in range(n):
            s = 0.0
            for j in range(i + 1):
                s -= B[i][j] * g[l[j]]
            for j in range(i + 1, n):
                s -= B[j][i] * g[l[j]]
            t[i] = s
            gradproj += s * g[l[i]]

        if gradproj < 0.0:
            steplength = 1.0
            accpoint = False
            while True:
                count = 0
                for i in range(n):
                    b[l[i]] = X[i] + steplength * t[i]
                    if _reltest + X[i] == _reltest + b[l[i]]:
                        count += 1
                if count < n:
                    f = fminfn(n0, b, ex)
                    funcount += 1
                    accpoint = math.isfinite(f) and (f <= Fmin + gradproj * steplength * _acctol)
                    if not accpoint:
                        steplength *= _stepredn
                if count == n or accpoint:
                    break
            enough = (f > abstol) and abs(f - Fmin) > reltol * (abs(Fmin) + reltol)
            if not enough:
                count = n
                Fmin = f
            if count < n:
                Fmin = f
                fmingr(n0, b, g, ex)
                gradcount += 1
                iter_ += 1
                D1 = 0.0
                for i in range(n):
                    t[i] = steplength * t[i]
                    c[i] = g[l[i]] - c[i]
                    D1 += t[i] * c[i]
                if D1 > 0:
                    D2 = 0.0
                    for i in range(n):
                        s = 0.0
                        for j in range(i + 1):
                            s += B[i][j] * c[j]
                        for j in range(i + 1, n):
                            s += B[j][i] * c[j]
                        X[i] = s
                        D2 += s * c[i]
                    D2 = 1.0 + D2 / D1
                    for i in range(n):
                        for j in range(i + 1):
                            B[i][j] += (D2 * t[i] * t[j] - X[i] * t[j] - t[i] * X[j]) / D1
                else:
                    ilast = gradcount
            else:
                if ilast < gradcount:
                    count = 0
                    ilast = gradcount
        else:
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if trace and (iter_ % nREPORT == 0):
            print("iter%4d value %f" % (iter_, f))
        if iter_ >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount
        if not (count != n or ilast != gradcount):
            break
    if trace:
        print("final  value %f " % Fmin)
        print("converged" if iter_ < maxit else "stopped after %i iterations" % iter_)
    return Fmin, funcount, gradcount, 0 if iter_ < maxit else 1


_big = 1.0e+35


def _nmmin(n, Bvec, fminfn, abstol, intol, ex, alpha, bet, gamm, trace, maxit):
    """Nelder-Mead (appl/optim.c). Returns (X, Fmin, fncount, fail)."""
    funcount = 0
    L = 0
    n1 = 0
    if maxit <= 0:
        return list(Bvec), fminfn(n, Bvec, ex), 0, 0
    if trace:
        print("  Nelder-Mead direct search function minimizer")
    P = [[0.0] * (n + 2) for _ in range(n + 1)]
    fail = 0
    f = fminfn(n, Bvec, ex)
    if not math.isfinite(f):
        raise ValueError("function cannot be evaluated at initial parameters")
    if trace:
        print("function value for initial parameters = %f" % f)
    funcount = 1
    convtol = intol * (abs(f) + intol)
    if trace:
        print("  Scaled convergence tolerance is %g" % convtol)
    n1 = n + 1
    C = n + 2
    P[n1 - 1][0] = f
    for i in range(n):
        P[i][0] = Bvec[i]

    L = 1
    size = 0.0

    step = 0.0
    for i in range(n):
        if 0.1 * abs(Bvec[i]) > step:
            step = 0.1 * abs(Bvec[i])
    if step == 0.0:
        step = 0.1
    if trace:
        print("Stepsize computed as %f" % step)
    action = "BUILD          "
    for j in range(2, n1 + 1):
        action = "BUILD          "
        for i in range(n):
            P[i][j - 1] = Bvec[i]
        trystep = step
        while P[j - 2][j - 1] == Bvec[j - 2]:
            P[j - 2][j - 1] = Bvec[j - 2] + trystep
            trystep *= 10
        size += trystep
    oldsize = size
    calcvert = True
    while True:
        if calcvert:
            for j in range(n1):
                if j + 1 != L:
                    for i in range(n):
                        Bvec[i] = P[i][j]
                    f = fminfn(n, Bvec, ex)
                    if not math.isfinite(f):
                        f = _big
                    funcount += 1
                    P[n1 - 1][j] = f
            calcvert = False

        VL = P[n1 - 1][L - 1]
        VH = VL
        H = L

        for j in range(1, n1 + 1):
            if j != L:
                f = P[n1 - 1][j - 1]
                if f < VL:
                    L = j
                    VL = f
                if f > VH:
                    H = j
                    VH = f

        if VH <= VL + convtol or VL <= abstol:
            break

        if trace:
            print("%s%5d %f %f" % (action, funcount, VH, VL))

        for i in range(n):
            temp = -P[i][H - 1]
            for j in range(n1):
                temp += P[i][j]
            P[i][C - 1] = temp / n
        for i in range(n):
            Bvec[i] = (1.0 + alpha) * P[i][C - 1] - alpha * P[i][H - 1]
        f = fminfn(n, Bvec, ex)
        if not math.isfinite(f):
            f = _big
        funcount += 1
        action = "REFLECTION     "
        VR = f
        if VR < VL:
            P[n1 - 1][C - 1] = f
            for i in range(n):
                f = gamm * Bvec[i] + (1 - gamm) * P[i][C - 1]
                P[i][C - 1] = Bvec[i]
                Bvec[i] = f
            f = fminfn(n, Bvec, ex)
            if not math.isfinite(f):
                f = _big
            funcount += 1
            if f < VR:
                for i in range(n):
                    P[i][H - 1] = Bvec[i]
                P[n1 - 1][H - 1] = f
                action = "EXTENSION      "
            else:
                for i in range(n):
                    P[i][H - 1] = P[i][C - 1]
                P[n1 - 1][H - 1] = VR
        else:
            action = "HI-REDUCTION   "
            if VR < VH:
                for i in range(n):
                    P[i][H - 1] = Bvec[i]
                P[n1 - 1][H - 1] = VR
                action = "LO-REDUCTION   "

            for i in range(n):
                Bvec[i] = (1 - bet) * P[i][H - 1] + bet * P[i][C - 1]
            f = fminfn(n, Bvec, ex)
            if not math.isfinite(f):
                f = _big
            funcount += 1

            if f < P[n1 - 1][H - 1]:
                for i in range(n):
                    P[i][H - 1] = Bvec[i]
                P[n1 - 1][H - 1] = f
            else:
                if VR >= VH:
                    action = "SHRINK         "
                    calcvert = True
                    size = 0.0
                    for j in range(n1):
                        if j + 1 != L:
                            for i in range(n):
                                P[i][j] = bet * (P[i][j] - P[i][L - 1]) + P[i][L - 1]
                                size += abs(P[i][j] - P[i][L - 1])
                    if size < oldsize:
                        oldsize = size
                    else:
                        if trace:
                            print("Polytope size measure not decreased in shrink")
                        fail = 10
                        break
        if not (funcount <= maxit):
            break

    if trace:
        print("Exiting from Nelder Mead minimizer")
        print("    %d function evaluations used" % funcount)
    Fmin = P[n1 - 1][L - 1]
    X = [P[i][L - 1] for i in range(n)]
    if funcount > maxit:
        fail = 1
    return X, Fmin, funcount, fail


def optim(par, fn, *args, method="Nelder-Mead", control=None, **kwargs):
    """R's optim(par, fn, ..., method, control) for method "Nelder-Mead" or "BFGS" without a
    gradient function. Returns a dict with par, value, counts, convergence, message."""
    if method not in ("Nelder-Mead", "BFGS"):
        raise NotImplementedError(f"optim method {method!r} is not ported")
    par = np.asarray(par, dtype=float).reshape(-1)
    npar = par.size

    def fn1(p):
        return fn(p, *args, **kwargs)

    con = dict(trace=0, fnscale=1, parscale=[1.0] * npar, ndeps=[1e-3] * npar, maxit=100,
               abstol=-math.inf, reltol=math.sqrt(DBL_EPSILON), alpha=1.0, beta=0.5, gamma=2.0,
               REPORT=10, warn_1d_NelderMead=True)
    if method == "Nelder-Mead":
        con["maxit"] = 500
    control = dict(control or {})
    unknown = [k for k in control if k not in con]
    con.update(control)
    if unknown:
        warnings.warn("unknown names in control: " + ", ".join(unknown), stacklevel=2)
    if con["trace"] < 0:
        warnings.warn("read the documentation for 'trace' more carefully", stacklevel=2)
    if npar == 1 and method == "Nelder-Mead" and con["warn_1d_NelderMead"] is True:
        warnings.warn('one-dimensional optimization by Nelder-Mead is unreliable:\nuse "Brent" or optimize() directly', stacklevel=2)

    trace = int(con["trace"])
    fnscale = float(con["fnscale"])
    parscale = [float(v) for v in np.asarray(con["parscale"], dtype=float).reshape(-1)]
    if len(parscale) != npar:
        raise ValueError("'parscale' is of the wrong length")
    dpar = [par[i] / parscale[i] for i in range(npar)]
    abstol = float(con["abstol"])
    reltol = float(con["reltol"])
    maxit = int(con["maxit"])
    if method == "Nelder-Mead":
        OS = _OptStruct(fn1, fnscale, parscale, None)
        opar, val, fncount, ifail = _nmmin(npar, dpar, _fminfn, abstol, reltol, OS, float(con["alpha"]), float(con["beta"]), float(con["gamma"]), trace, maxit)
        out = np.array([opar[i] * parscale[i] for i in range(npar)])
        grcount = None
    else:
        ndeps = [float(v) for v in np.asarray(con["ndeps"], dtype=float).reshape(-1)]
        if len(ndeps) != npar:
            raise ValueError("'ndeps' is of the wrong length")
        OS = _OptStruct(fn1, fnscale, parscale, ndeps)
        mask = [1] * npar
        val, fncount, grcount, ifail = _vmmin(npar, dpar, _fminfn, _fmingr, maxit, trace, mask, abstol, reltol, int(con["REPORT"]), OS)
        out = np.array([dpar[i] * parscale[i] for i in range(npar)])
    return dict(par=out, value=val * fnscale, counts={"function": fncount, "gradient": grcount}, convergence=ifail, message=None)


def _zeroin2(ax, bx, fa, fb, f, Tol, Maxit):
    """R_zeroin2 (stats/src/zeroin.c). Returns (root, iterations or -1, estimated precision)."""
    EPSILON = DBL_EPSILON
    a = ax
    b = bx
    c = a
    fc = fa
    maxit = Maxit + 1
    tol = Tol

    if fa == 0.0:
        return a, 0, 0.0
    if fb == 0.0:
        return b, 0, 0.0

    while maxit:
        maxit -= 1
        prev_step = b - a

        if abs(fc) < abs(fb):
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        tol_act = 2 * EPSILON * abs(b) + tol / 2
        new_step = (c - b) / 2

        if abs(new_step) <= tol_act or fb == 0.0:
            return b, Maxit - maxit, abs(c - b)

        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):
            cb = c - b
            if a == c:
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:
                q = fa / fc
                t1 = fb / fc
                t2 = fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p

            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q

        if abs(new_step) < tol_act:
            if new_step > 0.0:
                new_step = tol_act
            else:
                new_step = -tol_act
        a = b
        fa = fb
        b += new_step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c = a
            fc = fa
    return b, -1, abs(c - b)


def _fvalue(f, x, args, kwargs):
    v = np.asarray(f(x, *args, **kwargs), dtype=float).reshape(-1)
    if v.size != 1:
        raise ValueError("invalid function value in 'zeroin'")
    return float(v[0])


def uniroot(f, interval, *args, tol=sys.float_info.epsilon ** 0.25, maxiter=1000, **kwargs):
    """R's uniroot(f, interval, ..., tol, maxiter) with extendInt = "no" and check.conv = FALSE.
    Returns a dict with root, f_root, iter, init_it, estim_prec."""
    if len(interval) != 2:
        raise ValueError("'interval' must be a vector of length 2")
    lower = float(min(interval))
    upper = float(max(interval))
    if not lower < upper:
        raise ValueError("lower < upper  is not fulfilled")
    f_lower = _fvalue(f, lower, args, kwargs)
    f_upper = _fvalue(f, upper, args, kwargs)
    if math.isnan(f_lower):
        raise ValueError("f.lower = f(lower) is NA")
    if math.isnan(f_upper):
        raise ValueError("f.upper = f(upper) is NA")
    xmax = sys.float_info.max

    def truncate(x):
        return max(min(x, xmax), -xmax)

    f_low_ = truncate(f_lower)
    f_upp_ = truncate(f_upper)
    if not (np.sign(f_lower) * np.sign(f_upper) <= 0):
        raise ValueError("f() values at end points not of opposite sign")

    def g(x):
        v = _fvalue(f, x, args, kwargs)
        if not math.isfinite(v):
            if v == -math.inf:
                warnings.warn("-Inf replaced by maximally negative value", stacklevel=3)
                return -xmax
            warnings.warn("%s replaced by maximum positive value" % ("NA/NaN" if math.isnan(v) else "Inf"), stacklevel=3)
            return xmax
        return v

    root, it, prec = _zeroin2(lower, upper, f_low_, f_upp_, g, tol, int(maxiter))
    iter_ = it
    if iter_ < 0:
        warnings.warn("_NOT_ converged in %d iterations" % maxiter, stacklevel=2)
        iter_ = maxiter
    return dict(root=root, f_root=_fvalue(f, root, args, kwargs), iter=iter_, init_it=None, estim_prec=prec)
