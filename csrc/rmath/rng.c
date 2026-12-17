#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include "rmathlib.h"

typedef unsigned int Int32;

#define i2_32m1 2.328306437080797e-10

#define N 624
#define M 397
#define MATRIX_A 0x9908b0df
#define UPPER_MASK 0x80000000
#define LOWER_MASK 0x7fffffff
#define TEMPERING_MASK_B 0x9d2c5680
#define TEMPERING_MASK_C 0xefc60000
#define TEMPERING_SHIFT_U(y) (y >> 11)
#define TEMPERING_SHIFT_S(y) (y << 7)
#define TEMPERING_SHIFT_T(y) (y << 15)
#define TEMPERING_SHIFT_L(y) (y >> 18)

static Int32 dummy[628];
static Int32 *mt = dummy + 1;
static int mti = N + 1;

static void MT_sgenrand(Int32 seed)
{
	int i;
	for (i = 0; i < N; i++)
	{
		mt[i] = seed & 0xffff0000;
		seed = 69069 * seed + 1;
		mt[i] |= (seed & 0xffff0000) >> 16;
		seed = 69069 * seed + 1;
	}
	mti = N;
}

static double MT_genrand(void)
{
	Int32 y;
	static Int32 mag01[2] = {0x0, MATRIX_A};

	mti = dummy[0];

	if (mti >= N)
	{
		int kk;

		if (mti == N + 1)
		{
			MT_sgenrand(4357);
		}

		for (kk = 0; kk < N - M; kk++)
		{
			y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
			mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1];
		}
		for (; kk < N - 1; kk++)
		{
			y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
			mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1];
		}
		y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
		mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1];

		mti = 0;
	}

	y = mt[mti++];
	y ^= TEMPERING_SHIFT_U(y);
	y ^= TEMPERING_SHIFT_S(y) & TEMPERING_MASK_B;
	y ^= TEMPERING_SHIFT_T(y) & TEMPERING_MASK_C;
	y ^= TEMPERING_SHIFT_L(y);
	dummy[0] = mti;

	return ((double)y * 2.3283064365386963e-10);
}

static double fixup(double x)
{
	if (x <= 0.0)
	{
		return 0.5 * i2_32m1;
	}
	if ((1.0 - x) <= 0.0)
	{
		return 1.0 - 0.5 * i2_32m1;
	}
	return x;
}

double unif_rand(void)
{
	return fixup(MT_genrand());
}

static void RNG_Init(Int32 seed);

static Int32 TimeToSeed(void)
{
	struct timespec tp;
	Int32 seed;
	clock_gettime(CLOCK_REALTIME, &tp);
	seed = (Int32)(((uint_least64_t)tp.tv_nsec << 16) ^ tp.tv_sec);
	seed ^= ((Int32)getpid() << 16);
	return seed;
}

static void FixupSeeds(int initial)
{
	int j;
	int notallzero = 0;
	if (initial)
	{
		dummy[0] = 624;
	}
	if ((int)dummy[0] <= 0)
	{
		dummy[0] = 624;
	}
	for (j = 1; j <= 624; j++)
	{
		if (dummy[j] != 0)
		{
			notallzero = 1;
			break;
		}
	}
	if (!notallzero)
	{
		RNG_Init(TimeToSeed());
	}
}

static void RNG_Init(Int32 seed)
{
	int j;
	for (j = 0; j < 50; j++)
	{
		seed = (69069 * seed + 1);
	}
	for (j = 0; j < 1 + 624; j++)
	{
		seed = (69069 * seed + 1);
		dummy[j] = seed;
	}
	FixupSeeds(1);
}

static double rbits(int bits)
{
	uint_least64_t v = 0;
	for (int n = 0; n <= bits; n += 16)
	{
		int v1 = (int)floor(unif_rand() * 65536);
		v = 65536 * v + v1;
	}
	const uint_least64_t one64 = 1L;
	return (double)(v & ((one64 << bits) - 1));
}

double R_unif_index(double dn)
{
	if (dn <= 0)
	{
		return 0.0;
	}
	int bits = (int)ceil(log2(dn));
	double dv;
	do
	{
		dv = rbits(bits);
	} while (dn <= dv);
	return dv;
}

static void revsort(double *a, int *ib, int n)
{
	int l, j, ir, i;
	double ra;
	int ii;
	if (n <= 1) return;
	a--; ib--;
	l = (n >> 1) + 1;
	ir = n;
	for (;;) {
		if (l > 1) {
			l = l - 1;
			ra = a[l];
			ii = ib[l];
		}
		else {
			ra = a[ir];
			ii = ib[ir];
			a[ir] = a[1];
			ib[ir] = ib[1];
			if (--ir == 1) {
				a[1] = ra;
				ib[1] = ii;
				return;
			}
		}
		i = l;
		j = l << 1;
		while (j <= ir) {
			if (j < ir && a[j] > a[j + 1]) ++j;
			if (ra > a[j]) {
				a[i] = a[j];
				ib[i] = ib[j];
				j += (i = j);
			}
			else
				j = ir + 1;
		}
		a[i] = ra;
		ib[i] = ii;
	}
}

static void ProbSampleReplace(int n, double *p, int *perm, int nans, int *ans)
{
	double rU;
	int i, j;
	int nm1 = n - 1;
	for (i = 0; i < n; i++) perm[i] = i + 1;
	revsort(p, perm, n);
	for (i = 1; i < n; i++) p[i] += p[i - 1];
	for (i = 0; i < nans; i++) {
		rU = unif_rand();
		for (j = 0; j < nm1; j++) {
			if (rU <= p[j]) break;
		}
		ans[i] = perm[j];
	}
}

static int walker_ProbSampleReplace(int n, double *p, int *a, int nans, int *ans)
{
	int *HL = malloc((size_t)n * sizeof(int));
	double *q = malloc((size_t)n * sizeof(double));
	if (HL == NULL || q == NULL) {
		free(HL);
		free(q);
		return -1;
	}
	int *H = HL, *L = HL + n;
	for (int i = 0; i < n; i++) {
		q[i] = p[i] * n;
		if (q[i] < 1.) *H++ = i; else *--L = i;
	}
	if (H > HL && L < HL + n) {
		for (int k = 0; k < n - 1; k++) {
			int i = HL[k];
			int j = *L;
			a[i] = j;
			q[j] += q[i] - 1.;
			if (q[j] < 1.) L++;
			if (L >= HL + n) break;
		}
	}
	for (int i = 0; i < n; i++) q[i] += i;
	double rU;
	for (int i = 0; i < nans; i++) {
		int k = (int)R_unif_index(n);
		rU = k + unif_rand();
		ans[i] = (rU < q[k]) ? k + 1 : a[k] + 1;
	}
	free(HL);
	free(q);
	return 0;
}

static void ProbSampleNoReplace(int n, double *p, int *perm, int nans, int *ans)
{
	double rT, mass, totalmass;
	int i, j, k, n1;
	for (i = 0; i < n; i++) perm[i] = i + 1;
	revsort(p, perm, n);
	totalmass = 1;
	for (i = 0, n1 = n - 1; i < nans; i++, n1--) {
		rT = totalmass * unif_rand();
		mass = 0;
		for (j = 0; j < n1; j++) {
			mass += p[j];
			if (rT <= mass) break;
		}
		ans[i] = perm[j];
		totalmass -= p[j];
		for (k = j; k < n1; k++) {
			p[k] = p[k + 1];
			perm[k] = perm[k + 1];
		}
	}
}

void rmath_set_seed(int seed)
{
	RNG_Init((Int32)seed);
}

void rmath_time_seed(void)
{
	RNG_Init(TimeToSeed());
}

int rmath_sample_int(int n, int k, int replace, int *ans)
{
	if (replace || k < 2)
	{
		for (int i = 0; i < k; i++)
		{
			ans[i] = (int)(R_unif_index(n) + 1);
		}
		return 0;
	}
	int *x = malloc((size_t)(n ? n : 1) * sizeof(int));
	if (x == NULL)
	{
		return -1;
	}
	for (int i = 0; i < n; i++)
	{
		x[i] = i;
	}
	for (int i = 0; i < k; i++)
	{
		int j = (int)(R_unif_index(n));
		ans[i] = x[j] + 1;
		x[j] = x[--n];
	}
	free(x);
	return 0;
}

int rmath_sample_real(double dn, size_t k, int replace, double *ans)
{
	if (replace)
	{
		for (size_t i = 0; i < k; i++)
		{
			ans[i] = R_unif_index(dn) + 1;
		}
		return 0;
	}
	size_t n = (size_t)dn;
	double *x = malloc(n * sizeof(double));
	if (x == NULL)
	{
		return -1;
	}
	for (size_t i = 0; i < n; i++)
	{
		x[i] = (double)i;
	}
	for (size_t i = 0; i < k; i++)
	{
		size_t j = (size_t)R_unif_index(n);
		ans[i] = x[j] + 1;
		x[j] = x[--n];
	}
	free(x);
	return 0;
}

int rmath_sample_prob(int n, double *p, int replace, int k, int *ans)
{
	int *x = malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
	int bad = 0;
	if (x == NULL)
	{
		return -1;
	}
	if (replace)
	{
		int nc = 0;
		for (int i = 0; i < n; i++)
		{
			if (n * p[i] > 0.1)
			{
				nc++;
			}
		}
		if (nc > 200)
		{
			bad = walker_ProbSampleReplace(n, p, x, k, ans);
		}
		else
		{
			ProbSampleReplace(n, p, x, k, ans);
		}
	}
	else
	{
		ProbSampleNoReplace(n, p, x, k, ans);
	}
	free(x);
	return bad;
}
