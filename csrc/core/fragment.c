#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "rmathlib.h"
#include "SIRAT.h"
#ifdef _OPENMP
#include <omp.h>
#endif

double sirat_gc_weight(const double *w, double x)
{
	double p = x * 20;
	int i = (int)p;
	if (i >= 20)
	{
		return w[20];
	}
	return w[i] + (p - i) * (w[i + 1] - w[i]);
}

static double deg_sum(double delta, int L, int f)
{
	if (delta == 0)
	{
		return (double)(L - f + 1);
	}
	return exp(-delta * f) * expm1(-delta * (L - f + 1)) / expm1(-delta);
}

static double gc_ratio(const sirat_sampler *sp, const int *cg, int L, int f)
{
	double q = exp(-sp->delta);
	double wq = 1;
	double num = 0;
	double den = 0;
	int s0;
	for (s0 = L - f; s0 >= 0; s0--)
	{
		num += sirat_gc_weight(sp->gcw, (double)(cg[s0 + f] - cg[s0]) / f) * wq;
		den += wq;
		wq *= q;
	}
	return num / den;
}

static double biased_eff(const sirat_sampler *sp, const double *w, int i, int L)
{
	int top = (L < sp->M ? L : sp->M) - sp->m;
	double G = sp->cum[top];
	double eff = 0;
	int j;
	int *cg = NULL;
	if (sp->use_gc)
	{
		const char *q = sp->seq[i];
		cg = malloc(sizeof(int) * (size_t)(L + 1));
		if (cg == NULL)
		{
			return -1;
		}
		cg[0] = 0;
		for (j = 0; j < L; j++)
		{
			cg[j + 1] = cg[j] + (q[j] == 'G' || q[j] == 'C');
		}
	}
	for (j = 0; j <= top; j += 10)
	{
		int hi = j + 9 < top ? j + 9 : top;
		int fc = sp->m + (j + hi) / 2;
		double ratio = 1;
		int t;
		if (sp->use_gc)
		{
			ratio = gc_ratio(sp, cg, L, fc);
		}
		for (t = j; t <= hi; t++)
		{
			eff += w[t] / G * deg_sum(sp->delta, L, sp->m + t) * ratio;
		}
	}
	free(cg);
	return eff;
}

int sirat_alias_build(sirat_alias *al, const double *w, int n)
{
	int k;
	int npos = 0;
	int nsmall = 0;
	int nlarge = 0;
	double total = 0;
	double *p;
	int *small;
	int *large;

	al->n = 0;
	al->prob = NULL;
	al->alias = NULL;
	al->idx = NULL;
	for (k = 0; k < n; k++)
	{
		if (w[k] > 0)
		{
			npos++;
			total += w[k];
		}
	}
	if (npos == 0)
	{
		return 1;
	}
	al->n = npos;
	al->prob = calloc((size_t)npos, sizeof(double));
	al->alias = calloc((size_t)npos, sizeof(int));
	al->idx = calloc((size_t)npos, sizeof(int));
	p = calloc((size_t)npos, sizeof(double));
	small = calloc((size_t)npos, sizeof(int));
	large = calloc((size_t)npos, sizeof(int));
	if (al->prob == NULL || al->alias == NULL || al->idx == NULL || p == NULL || small == NULL || large == NULL)
	{
		free(p);
		free(small);
		free(large);
		sirat_alias_free(al);
		return -1;
	}
	npos = 0;
	for (k = 0; k < n; k++)
	{
		if (w[k] > 0)
		{
			al->idx[npos] = k;
			p[npos] = w[k] * al->n / total;
			npos++;
		}
	}
	for (k = al->n - 1; k >= 0; k--)
	{
		if (p[k] < 1)
		{
			small[nsmall++] = k;
		}
		else
		{
			large[nlarge++] = k;
		}
	}
	while (nsmall > 0 && nlarge > 0)
	{
		int s = small[--nsmall];
		int l = large[--nlarge];
		al->prob[s] = p[s];
		al->alias[s] = l;
		p[l] = (p[l] + p[s]) - 1;
		if (p[l] < 1)
		{
			small[nsmall++] = l;
		}
		else
		{
			large[nlarge++] = l;
		}
	}
	while (nlarge > 0)
	{
		int l = large[--nlarge];
		al->prob[l] = 1;
		al->alias[l] = l;
	}
	while (nsmall > 0)
	{
		int s = small[--nsmall];
		al->prob[s] = 1;
		al->alias[s] = s;
	}
	free(p);
	free(small);
	free(large);
	return 0;
}

int sirat_alias_draw(const sirat_alias *al, sirat_xo *g)
{
	uint32_t j = sirat_xo_below(g, (uint32_t)al->n);
	if (sirat_xo_unif(g) < al->prob[j])
	{
		return al->idx[j];
	}
	return al->idx[al->alias[j]];
}

void sirat_alias_free(sirat_alias *al)
{
	free(al->prob);
	free(al->alias);
	free(al->idx);
	al->prob = NULL;
	al->alias = NULL;
	al->idx = NULL;
	al->n = 0;
}

static void length_weights(sirat_sampler *sp, double *lw, double *cumf, int m, int M, double mu, double sd, const double *wlen)
{
	int nf = M - m + 1;
	int k;
	double alpha = (mu / sd) * (mu / sd);
	double beta = mu / alpha;
	double maxlog = -INFINITY;
	if (wlen == NULL)
	{
		for (k = 0; k < nf; k++)
		{
			lw[k] = dgamma((double)(m + k), alpha, beta, 1);
			if (lw[k] > maxlog)
			{
				maxlog = lw[k];
			}
		}
		for (k = 0; k < nf; k++)
		{
			lw[k] = exp(lw[k] - maxlog);
		}
	}
	else
	{
		for (k = 0; k < nf; k++)
		{
			lw[k] = wlen[k];
		}
	}
	for (k = 0; k < nf; k++)
	{
		sp->cum[k] = (k > 0 ? sp->cum[k - 1] : 0) + lw[k];
		cumf[k] = (k > 0 ? cumf[k - 1] : 0) + lw[k] * (m + k);
	}
}

static int biased_lengths(sirat_sampler *sp, const int *len, int ntx, int nthreads)
{
	int nf = sp->M - sp->m + 1;
	int k;
	int nomem = 0;
	double *gw = calloc((size_t)nf, sizeof(double));
	if (gw == NULL)
	{
		return 1;
	}
	for (k = 0; k < nf; k++)
	{
		gw[k] = sp->cum[k] - (k > 0 ? sp->cum[k - 1] : 0);
	}
	#ifdef _OPENMP
	#pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) reduction(|:nomem)
	#endif
	for (k = 0; k < ntx; k++)
	{
		if (len[k] >= sp->m)
		{
			double e = biased_eff(sp, gw, k, len[k]);
			if (e < 0)
			{
				nomem = 1;
			}
			sp->eff[k] = e > 0 ? e : 0;
		}
	}
	free(gw);
	return nomem;
}

int sirat_sampler_build(sirat_sampler *sp, const int *len, const double *expr, int ntx, const sirat_fragmodel *fm, char *const *seq, const int *group, const double *share, int nthreads, char *msg)
{
	int m = fm->m;
	int M = fm->M;
	double mu = fm->mu;
	double sd = fm->sd;
	const double *wlen = fm->wlen;
	double delta = fm->delta;
	const double *gcw = fm->gcw;
	int nf = M - m + 1;
	int k;
	double gmax = 0;
	double *lw = NULL;
	double *cumf = NULL;
	double *tw = NULL;
	int bad;

	memset(&sp->flen, 0, sizeof(sirat_alias));
	memset(&sp->tx, 0, sizeof(sirat_alias));
	sp->m = m;
	sp->M = M;
	sp->len = len;
	sp->delta = delta;
	sp->use_gc = gcw != NULL;
	sp->seq = seq;
	for (k = 0; k < 21; k++)
	{
		sp->gcw[k] = gcw != NULL ? gcw[k] : 1;
		gmax = sp->gcw[k] > gmax ? sp->gcw[k] : gmax;
	}
	for (k = 0; k < 21; k++)
	{
		sp->gcw[k] /= gmax;
	}
	sp->eff = calloc((size_t)ntx, sizeof(double));
	sp->cum = calloc((size_t)nf, sizeof(double));
	cumf = calloc((size_t)nf, sizeof(double));
	lw = calloc((size_t)nf, sizeof(double));
	tw = calloc((size_t)ntx, sizeof(double));
	if (sp->eff == NULL || sp->cum == NULL || cumf == NULL || lw == NULL || tw == NULL)
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while building the fragment sampler");
		goto fail;
	}
	length_weights(sp, lw, cumf, m, M, mu, sd, wlen);
	bad = sirat_alias_build(&sp->flen, lw, nf);
	if (bad < 0)
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while building the fragment sampler");
		goto fail;
	}
	if (bad)
	{
		snprintf(msg, SIRAT_MSG_LEN, "the fragment length distribution has no positive weight between %d and %d", m, M);
		goto fail;
	}
	for (k = 0; k < ntx; k++)
	{
		if (len[k] < m)
		{
			sp->eff[k] = 0;
		}
		else
		{
			int top = (len[k] < M ? len[k] : M) - m;
			double eff = (double)len[k] - cumf[top] / sp->cum[top] + 1;
			sp->eff[k] = eff > 0 ? eff : 0;
		}
	}
	if ((delta > 0 || sp->use_gc) && biased_lengths(sp, len, ntx, nthreads))
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while computing the effective lengths");
		goto fail;
	}
	for (k = 0; k < ntx; k++)
	{
		tw[k] = sp->eff[k] * expr[k];
	}
	if (group != NULL)
	{
		static const char *src[4] = {"", "intronic", "intergenic", "rRNA"};
		double tot[4] = {0, 0, 0, 0};
		double scale[4] = {1, 0, 0, 0};
		int g;
		for (k = 0; k < ntx; k++)
		{
			tot[group[k]] += tw[k];
		}
		for (g = 1; g < 4; g++)
		{
			if (share[g] > 0 && tot[g] <= 0)
			{
				snprintf(msg, SIRAT_MSG_LEN, "the %s records of the background file cannot produce fragments (no weight, or all shorter than fragment.length.min)", src[g]);
				goto fail;
			}
			if (share[g] > 0)
			{
				scale[g] = share[g] / (1 - share[1] - share[2] - share[3]) * tot[0] / tot[g];
			}
		}
		for (k = 0; k < ntx; k++)
		{
			tw[k] *= scale[group[k]];
		}
	}
	bad = sirat_alias_build(&sp->tx, tw, ntx);
	if (bad < 0)
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while building the fragment sampler");
		goto fail;
	}
	if (bad)
	{
		snprintf(msg, SIRAT_MSG_LEN, "no transcript can produce reads: every transcript with a positive expression level is shorter than fragment.length.min");
		goto fail;
	}
	free(lw);
	free(cumf);
	free(tw);
	return 0;

fail:
	free(lw);
	free(cumf);
	free(tw);
	free(sp->cum);
	free(sp->eff);
	sp->cum = NULL;
	sp->eff = NULL;
	sirat_alias_free(&sp->flen);
	return 1;
}

void sirat_sampler_free(sirat_sampler *sp)
{
	sirat_alias_free(&sp->tx);
	sirat_alias_free(&sp->flen);
	free(sp->cum);
	free(sp->eff);
	sp->cum = NULL;
	sp->eff = NULL;
}

static int biased_start(const sirat_sampler *sp, sirat_xo *g, int i, int L, int f)
{
	int D = L - f;
	while (1)
	{
		int s0;
		int b;
		int ngc = 0;
		const char *q;
		if (sp->delta > 0)
		{
			double qd = -expm1(-sp->delta * (D + 1));
			int k = (int)floor(-log1p(-sirat_xo_unif(g) * qd) / sp->delta);
			s0 = D - (k > D ? D : k);
		}
		else
		{
			s0 = (int)sirat_xo_below(g, (uint32_t)(D + 1));
		}
		if (!sp->use_gc)
		{
			return s0;
		}
		q = sp->seq[i] + s0;
		for (b = 0; b < f; b++)
		{
			ngc += q[b] == 'G' || q[b] == 'C';
		}
		if (sirat_xo_unif(g) < sirat_gc_weight(sp->gcw, (double)ngc / f))
		{
			return s0;
		}
	}
}

void sirat_draw_fragment(const sirat_sampler *sp, sirat_xo *g, int *tx, int *flen, int *start0)
{
	int i = sirat_alias_draw(&sp->tx, g);
	int L = sp->len[i];
	int f = sp->m + sirat_alias_draw(&sp->flen, g);
	if (f > L)
	{
		int lo = 0;
		int hi = L - sp->m;
		double target = sirat_xo_unif(g) * sp->cum[hi];
		while (lo < hi)
		{
			int mid = (lo + hi) / 2;
			if (sp->cum[mid] > target)
			{
				hi = mid;
			}
			else
			{
				lo = mid + 1;
			}
		}
		f = sp->m + lo;
	}
	*tx = i;
	*flen = f;
	*start0 = biased_start(sp, g, i, L, f);
}

void sirat_draw_rna(const void *sp, sirat_xo *g, int *tx, int *flen, int *start0, int *src, int *cls)
{
	sirat_draw_fragment((const sirat_sampler *)sp, g, tx, flen, start0);
	*src = *tx;
	*cls = 0;
}
