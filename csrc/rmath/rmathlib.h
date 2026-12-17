#ifndef RMATHLIB_H
#define RMATHLIB_H

#include <stddef.h>

#define dnorm dnorm4
#define pnorm pnorm5
#define qnorm qnorm5

double dnorm(double, double, double, int);
double pnorm(double, double, double, int, int);
double qnorm(double, double, double, int, int);
double plogis(double, double, double, int, int);
double dlnorm(double, double, double, int);
double dgamma(double, double, double, int);
double dpois(double, double, int);
double digamma(double);
double trigamma(double);
double lgammafn(double);
double psigamma(double, double);

double rchisq(double);
double rexp(double);
double rpois(double);
double rnorm(double, double);
double runif(double, double);
double rgamma(double, double);
double rbinom(double, double);

double unif_rand(void);
double norm_rand(void);
double exp_rand(void);
double R_unif_index(double);
void rmath_set_seed(int seed);
void rmath_time_seed(void);
int rmath_sample_int(int n, int k, int replace, int *ans);
int rmath_sample_real(double dn, size_t k, int replace, double *ans);
int rmath_sample_prob(int n, double *p, int replace, int k, int *ans);

void rmath_warning(const char *fmt, ...);
int rmath_nwarnings(void);
const char *rmath_warning_text(int k);
void rmath_clear_warnings(void);

double Rexp(double);
double R_log(double);
double Rlog1p(double);
double Rexpm1(double);
double R_log2(double);
double R_log10(double);
double Rsqrt(double);
double R_pow(double, double);
double R_pow_di(double, int);
double R_POW(double, double);
double rmath_sum(const double *x, size_t n, int narm);
double rmath_mean(const double *x, size_t n);
void rmath_cumsum(const double *x, size_t n, double *ans);
int rmath_colsum(const double *x, size_t n, size_t p, int op, int narm, double *ans);

#endif
