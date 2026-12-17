/*
 *  Mathlib : A C Library of Special Functions
 *  Copyright (C) 1999-2025 The R Core Team
 *  Copyright (C) 2003-2021 The R Foundation
 *  Copyright (C) 1998 Ross Ihaka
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
#include "nmath.h"
#include "dpq.h"

# define R_DBG_printf(...)

#define _thisDIST_ binom
#define _dist_PARS_DECL_ double n, double pr
#define _dist_PARS_      n, pr
#define _dist_MAX_y  n

#include "qDiscrete_search.h"

double qbinom(double p, double n, double pr, int lower_tail, int log_p)
{
    if (ISNAN(p) || ISNAN(n) || ISNAN(pr))
	return p + n + pr;
    if(!R_FINITE(n) || !R_FINITE(pr))
	ML_WARN_return_NAN;

    if(!R_FINITE(p) && !log_p)
	ML_WARN_return_NAN;

    n = R_forceint(n);

    if (pr < 0 || pr > 1 || n < 0)
	ML_WARN_return_NAN;

    R_Q_P01_boundaries(p, 0, n);

    if (pr == 0. || n == 0) return 0.;
    if (pr == 1.)           return n;

    double
	q = 1 - pr,
	mu = n * pr,
	sigma = sqrt(n * pr * q),
	gamma = (q - pr) / sigma;

    R_DBG_printf("qbinom(p=%.12g, n=%.15g, pr=%.7g, l.t.=%d, log=%d): sigma=%g, gamma=%g;\n",
		 p, n,pr, lower_tail, log_p, sigma, gamma);

    q_DISCRETE_01_CHECKS();
    q_DISCRETE_BODY();
}
