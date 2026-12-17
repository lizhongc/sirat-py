/*
 *  Mathlib : A C Library of Special Functions
 *  Copyright (C) 1998-2025  The R Core Team
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program; if not, a copy is available at
 *  https://www.R-project.org/Licenses/
 */

#ifndef MATHLIB_PRIVATE_H
#define MATHLIB_PRIVATE_H

#define __STDC_WANT_IEC_60559_FUNCS_EXT__ 1

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

#include "../rmathlib.h"

#define LDOUBLE long double

typedef enum { FALSE = 0, TRUE } Rboolean;
typedef enum { BUGGY_KINDERMAN_RAMAGE, AHRENS_DIETER, BOX_MULLER, USER_NORM, INVERSION, KINDERMAN_RAMAGE } N01type;

#define attribute_hidden

#ifndef M_LN2
#define M_LN2		0.693147180559945309417232121458
#endif
#ifndef M_PI
#define M_PI		3.141592653589793238462643383280
#endif
#define M_2PI		6.283185307179586476925286766559
#ifndef M_1_PI
#define M_1_PI		0.318309886183790671537767526745
#endif
#ifndef M_PI_2
#define M_PI_2		1.570796326794896619231321691640
#endif
#ifndef M_SQRT2
#define M_SQRT2		1.414213562373095048801688724210
#endif
#define M_SQRT_32	5.656854249492380195206754896838
#define M_LOG10_2	0.301029995663981195213738894724
#define M_SQRT_PI	1.772453850905516027298167483341
#define M_1_SQRT_2PI	0.398942280401432677939946059934
#define M_SQRT_2dPI	0.797884560802865355879892119869
#define M_LN_2PI	1.837877066409345483560659472811
#define M_LN_SQRT_PI	0.572364942924700087071713675677
#define M_LN_SQRT_2PI	0.918938533204672741780329736406
#define M_LN_SQRT_PId2	0.225791352644727432363097614947

#define R_forceint(x)   nearbyint(x)
#define R_nonint(x) 	  (fabs((x) - R_forceint(x)) > 1e-9 * fmax2(1., fabs(x)))

#define MATHLIB_ERROR(fmt,x)	{ rmath_warning(fmt,x); }
#define MATHLIB_WARNING(fmt,x)		rmath_warning(fmt,x)
#define MATHLIB_WARNING2(fmt,x,x2)	rmath_warning(fmt,x,x2)
#define MATHLIB_WARNING3(fmt,x,x2,x3)	rmath_warning(fmt,x,x2,x3)
#define MATHLIB_WARNING4(fmt,x,x2,x3,x4) rmath_warning(fmt,x,x2,x3,x4)
#define MATHLIB_WARNING5(fmt,x,x2,x3,x4,x5) rmath_warning(fmt,x,x2,x3,x4,x5)
#define MATHLIB_WARNING6(fmt,x,x2,x3,x4,x5,x6) rmath_warning(fmt,x,x2,x3,x4,x5,x6)

#define ISNAN(x) (isnan(x)!=0)
#define R_FINITE(x)    isfinite(x)

#define ML_POSINF	(1.0 / 0.0)
#define ML_NEGINF	((-1.0) / 0.0)
#define ML_NAN		(0.0 / 0.0)

#define _(String) String

#define ML_VALID(x)	(!ISNAN(x))

#define ME_NONE		0
#define ME_DOMAIN	1
#define ME_RANGE	2
#define ME_NOCONV	4
#define ME_PRECISION	8
#define ME_UNDERFLOW	16

#define ML_WARN_return_NAN { ML_WARNING(ME_DOMAIN, ""); return ML_NAN; }

#define ML_WARNING(x, s) { \
   if(x > ME_DOMAIN) { \
       char *msg = ""; \
       switch(x) { \
       case ME_DOMAIN: \
	   msg = _("argument out of domain in '%s'\n");	\
	   break; \
       case ME_RANGE: \
	   msg = _("value out of range in '%s'\n");	\
	   break; \
       case ME_NOCONV: \
	   msg = _("convergence failed in '%s'\n");	\
	   break; \
       case ME_PRECISION: \
	   msg = _("full precision may not have been achieved in '%s'\n"); \
	   break; \
       case ME_UNDERFLOW: \
	   msg = _("underflow occurred in '%s'\n");	\
	   break; \
       } \
       MATHLIB_WARNING(msg, s); \
   } \
}

#define bd0       	Rf_bd0
#define ebd0       	Rf_ebd0
#define chebyshev_eval	Rf_chebyshev_eval
#define chebyshev_init	Rf_chebyshev_init
#define lgammacor	Rf_lgammacor
#define stirlerr       	Rf_stirlerr
#define pgamma_raw   	Rf_pgamma_raw
#define bratio       	Rf_bratio

double Rf_d1mach(int);
int Rf_i1mach(int);

int chebyshev_init(double*, int, double);
double chebyshev_eval(double, const double *, const int);
double lgammacor(double);
double stirlerr(double);
double bd0(double, double);
void ebd0(double, double, double*, double*);
double pgamma_raw(double, double, int, int);
double pbeta_raw(double, double, double, int, int);
void bratio(double a, double b, double x, double y, double *w, double *w1, int *ierr, int log_p);

double gammafn(double);
double lgammafn_sign(double, int*);
double lgamma1p(double);
double log1pmx(double);
double log1pexp(double);
double log1mexp(double);
double logspace_add(double, double);
double logspace_sub(double, double);
double dpois_raw(double, double, int);
void pnorm_both(double, double *, double *, int, int);
void dpsifn(double, int, int, int, double*, int*, int*);
double tetragamma(double);
double pentagamma(double);
double pgamma(double, double, double, int, int);
double pbeta(double, double, double, int, int);
double pbinom(double, double, double, int, int);
double qbinom(double, double, double, int, int);
double cospi(double);
double sinpi(double);
double tanpi(double);
double Rtanpi(double);
double fmax2(double, double);
double fmin2(double, double);
int imax2(int, int);
int imin2(int, int);
double fsign(double, double);

#endif
