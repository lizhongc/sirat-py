#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include "rmathlib.h"

typedef long double LDOUBLE;

double R_log(double x)
{
	return x > 0 ? log(x) : x == 0 ? -INFINITY : NAN;
}

double R_log2(double x)
{
	return x > 0 ? log2(x) : x == 0 ? -INFINITY : NAN;
}

double R_log10(double x)
{
	return x > 0 ? log10(x) : x == 0 ? -INFINITY : NAN;
}

static double myfmod(double x1, double x2)
{
	return fmod(x1, x2);
}

double R_pow(double x, double y)
{
	if (y == 2.)
	{
		return x * x;
	}
	if (x == 1. || y == 0.)
	{
		return (1.);
	}
	if (x == 0.)
	{
		if (y > 0.)
		{
			return (0.);
		}
		else if (y < 0)
		{
			return (INFINITY);
		}
		else
		{
			return (y);
		}
	}
	if (x >= -11. && x <= 11.)
	{
		if (y == 4.)
		{
			return x * x * x * x;
		}
		if (y == 3.)
		{
			return x * x * x;
		}
	}
	if (isfinite(x) && isfinite(y))
	{
		return pow(x, y);
	}
	if (isnan(x) || isnan(y))
	{
		return (x + y);
	}
	if (!isfinite(x))
	{
		if (x > 0)
		{
			return (y < 0.) ? 0. : INFINITY;
		}
		else
		{
			if (isfinite(y) && y == floor(y))
			{
				return (y < 0.) ? 0. : (myfmod(y, 2.) != 0 ? x : -x);
			}
		}
	}
	if (!isfinite(y))
	{
		if (x >= 0)
		{
			if (y > 0)
			{
				return (x >= 1) ? INFINITY : 0.;
			}
			else
			{
				return (x < 1) ? INFINITY : 0.;
			}
		}
	}
	return NAN;
}

double Rsqrt(double x)
{
	if (x == 0.) return x;
	for (int i = 1; i < 12; i++) {
		if (x == i * i) return i;
	}
	return sqrt(x);
}

double Rexp(double x)
{
	return (fabs(x) <= sqrt(DBL_EPSILON)) ? 1. + x : exp(x);
}

double Rexpm1(double x)
{
	return (fabs(x) <= DBL_EPSILON) ? x : expm1(x);
}

double Rlog1p(double x)
{
	return (fabs(x) <= DBL_EPSILON) ? x : log1p(x);
}

double R_pow_di(double x, int n)
{
	double xn = 1.;
	if (isnan(x))
	{
		return x;
	}
	if (n == INT_MIN)
	{
		return NAN;
	}
	if (n != 0)
	{
		if (!isfinite(x))
		{
			return R_POW(x, (double)n);
		}
		int is_neg = (n < 0);
		if (is_neg)
		{
			n = -n;
		}
		for (;;)
		{
			if (n & 01)
			{
				xn *= x;
			}
			if (n >>= 1)
			{
				x *= x;
			}
			else
			{
				break;
			}
		}
		if (is_neg)
		{
			xn = 1. / xn;
		}
	}
	return xn;
}

double R_POW(double x, double y)
{
	return y == 2.0 ? x * x : R_pow(x, y);
}

double rmath_sum(const double *x, size_t n, int narm)
{
	LDOUBLE s = 0.0;
	for (size_t k = 0; k < n; k++)
	{
		if (!narm || !isnan(x[k]))
		{
			s += x[k];
		}
	}
	if (s > DBL_MAX)
	{
		return INFINITY;
	}
	if (s < -DBL_MAX)
	{
		return -INFINITY;
	}
	return (double)s;
}

double rmath_mean(const double *dx, size_t n)
{
	LDOUBLE s = 0.0;
	int finite_s;
	for (size_t k = 0; k < n; k++)
	{
		s += dx[k];
	}
	finite_s = isfinite((double)s) != 0;
	if (finite_s)
	{
		s /= n;
	}
	else
	{
		s = 0.;
		for (size_t k = 0; k < n; k++)
		{
			s += dx[k] / n;
		}
	}
	if (finite_s && isfinite((double)s))
	{
		LDOUBLE t = 0.0;
		for (size_t k = 0; k < n; k++)
		{
			t += (dx[k] - s);
		}
		s += t / n;
	}
	else if (isfinite((double)s))
	{
		LDOUBLE t = 0.0;
		for (size_t k = 0; k < n; k++)
		{
			t += (dx[k] - s) / n;
		}
		s += t;
	}
	return (double)s;
}

void rmath_cumsum(const double *rx, size_t n, double *rs)
{
	LDOUBLE sum = 0.;
	for (size_t i = 0; i < n; i++)
	{
		sum += rx[i];
		rs[i] = (double)sum;
	}
}

int rmath_colsum(const double *xx, size_t n, size_t p, int OP, int NaRm, double *a)
{
	int keepNA = !NaRm;
	if (OP == 0 || OP == 1)
	{
		for (size_t j = 0; j < p; j++)
		{
			const double *rx = xx + n * j;
			LDOUBLE sum = 0.;
			size_t cnt = n;
			size_t i;
			if (keepNA)
			{
				for (sum = 0., i = 0; i < n; i++)
				{
					sum += *rx++;
				}
			}
			else
			{
				for (cnt = 0, sum = 0., i = 0; i < n; i++, rx++)
				{
					if (!isnan(*rx))
					{
						cnt++;
						sum += *rx;
					}
				}
			}
			if (OP == 1)
			{
				sum /= cnt;
			}
			a[j] = (double)sum;
		}
		return 0;
	}
	LDOUBLE *rans = calloc(n ? n : 1, sizeof(LDOUBLE));
	size_t *Cnt = NULL;
	if (rans == NULL)
	{
		return -1;
	}
	if (!keepNA && OP == 3)
	{
		Cnt = calloc(n ? n : 1, sizeof(size_t));
		if (Cnt == NULL)
		{
			free(rans);
			return -1;
		}
	}
	for (size_t j = 0; j < p; j++)
	{
		LDOUBLE *ra = rans;
		const double *rx = xx + n * j;
		if (keepNA)
		{
			for (size_t i = 0; i < n; i++)
			{
				*ra++ += *rx++;
			}
		}
		else
		{
			for (size_t i = 0; i < n; i++, ra++, rx++)
			{
				if (!isnan(*rx))
				{
					*ra += *rx;
					if (OP == 3)
					{
						Cnt[i]++;
					}
				}
			}
		}
	}
	if (OP == 3)
	{
		if (keepNA)
		{
			for (size_t i = 0; i < n; i++)
			{
				rans[i] /= p;
			}
		}
		else
		{
			for (size_t i = 0; i < n; i++)
			{
				rans[i] /= Cnt[i];
			}
		}
	}
	for (size_t i = 0; i < n; i++)
	{
		a[i] = (double)rans[i];
	}
	free(rans);
	free(Cnt);
	return 0;
}
