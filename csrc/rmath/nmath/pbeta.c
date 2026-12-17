/*
 *  Mathlib : A C Library of Special Functions
 *  Copyright (C) 2024 The R Core Team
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

attribute_hidden
double pbeta_raw(double x, double a, double b, int lower_tail, int log_p)
{
    if (x >= 1)
	return R_DT_1;

    if(a == 0 || b == 0 || !R_FINITE(a) || !R_FINITE(b)) {

	if(a == 0 && b == 0)
	    return (log_p ? -M_LN2 : 0.5);
	if (a == 0 || a/b == 0)
	    return R_DT_1;
	if (b == 0 || b/a == 0)
	    return R_DT_0;

	if (x < 0.5) return R_DT_0; else return R_DT_1;
    }
    if (x <= 0)
	return R_DT_0;

    double x1 = 0.5 - x + 0.5, w, wc;
    int ierr;

    bratio(a, b, x, x1, &w, &wc, &ierr, log_p);

    if(ierr && ierr != 11 && ierr != 14)
	MATHLIB_WARNING6(_("pbeta_raw(%g, a=%g, b=%g, lower=%d, log=%d) -> bratio() gave error code %d"),
			 x, a,b, lower_tail, log_p, ierr);
    return lower_tail ? w : wc;
}

double pbeta(double x, double a, double b, int lower_tail, int log_p)
{
    if (ISNAN(x) || ISNAN(a) || ISNAN(b)) return x + a + b;

    if (a < 0 || b < 0) ML_WARN_return_NAN;

    return pbeta_raw(x, a, b, lower_tail, log_p);
}
