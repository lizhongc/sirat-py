#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL SIRAT_ARRAY_API
#define NO_IMPORT_ARRAY
#include <numpy/arrayobject.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include "rmathlib.h"

static PyObject *take_warnings(void)
{
	int n = rmath_nwarnings();
	PyObject *w = PyList_New(n);
	if (w == NULL)
	{
		return NULL;
	}
	for (int k = 0; k < n; k++)
	{
		PyObject *s = PyUnicode_FromString(rmath_warning_text(k));
		if (s == NULL)
		{
			Py_DECREF(w);
			return NULL;
		}
		PyList_SET_ITEM(w, k, s);
	}
	rmath_clear_warnings();
	return w;
}

static PyObject *py_set_seed(PyObject *self, PyObject *arg)
{
	long seed = PyLong_AsLong(arg);
	(void)self;
	if (seed == -1 && PyErr_Occurred())
	{
		return NULL;
	}
	if (seed > INT_MAX || seed <= INT_MIN)
	{
		PyErr_SetString(PyExc_ValueError, "supplied seed is not a valid integer");
		return NULL;
	}
	rmath_set_seed((int)seed);
	Py_RETURN_NONE;
}

static PyArrayObject *as_double(PyObject *o)
{
	return (PyArrayObject *)PyArray_FROMANY(o, NPY_DOUBLE, 0, 0, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
}

typedef double (*ran1)(double);
typedef double (*ran2)(double, double);

static double rgamma_(double a, double scale) { return rgamma(a, scale); }

static const struct
{
	const char *name;
	int nargs;
	int integer;
	ran1 f1;
	ran2 f2;
} ran_table[] =
{
	{"rchisq", 1, 0, rchisq, NULL},
	{"rexp", 1, 0, rexp, NULL},
	{"rpois", 1, 1, rpois, NULL},
	{"rnorm", 2, 0, NULL, rnorm},
	{"runif", 2, 0, NULL, runif},
	{"rgamma", 2, 0, NULL, rgamma_},
	{"rbinom", 2, 1, NULL, rbinom},
	{NULL, 0, 0, NULL, NULL}
};

static PyObject *py_r_random(PyObject *self, PyObject *args)
{
	const char *name;
	Py_ssize_t n;
	PyObject *oa;
	PyObject *ob = Py_None;
	PyArrayObject *a = NULL;
	PyArrayObject *b = NULL;
	PyObject *x = NULL;
	npy_intp na;
	npy_intp nb = 1;
	const double *ra;
	const double *rb = NULL;
	int k;
	int naflag = 0;
	(void)self;
	if (!PyArg_ParseTuple(args, "snO|O", &name, &n, &oa, &ob))
	{
		return NULL;
	}
	rmath_clear_warnings();
	for (k = 0; ran_table[k].name && strcmp(ran_table[k].name, name); k++)
	{
	}
	if (ran_table[k].name == NULL || (ran_table[k].nargs == 2) == (ob == Py_None))
	{
		PyErr_Format(PyExc_ValueError, "internal error: unknown random function '%s'", name);
		return NULL;
	}
	if (n < 0)
	{
		PyErr_SetString(PyExc_ValueError, "invalid arguments");
		return NULL;
	}
	a = as_double(oa);
	if (a == NULL)
	{
		return NULL;
	}
	na = PyArray_SIZE(a);
	ra = PyArray_DATA(a);
	if (ran_table[k].nargs == 2)
	{
		b = as_double(ob);
		if (b == NULL)
		{
			Py_DECREF(a);
			return NULL;
		}
		nb = PyArray_SIZE(b);
		rb = PyArray_DATA(b);
	}
	{
		npy_intp d = n;
		x = PyArray_SimpleNew(1, &d, ran_table[k].integer ? NPY_INT32 : NPY_DOUBLE);
	}
	if (x == NULL)
	{
		goto done;
	}
	if (n == 0)
	{
		goto done;
	}
	if (na < 1 || nb < 1)
	{
		Py_DECREF(x);
		{
			npy_intp d = n;
			x = PyArray_SimpleNew(1, &d, NPY_DOUBLE);
		}
		if (x)
		{
			for (npy_intp i = 0; i < n; i++)
			{
				((double *)PyArray_DATA((PyArrayObject *)x))[i] = NAN;
			}
		}
		naflag = 1;
		goto done;
	}
	{
		npy_intp i0 = 0;
		int use_real = !ran_table[k].integer;
		double rx;
		if (ran_table[k].integer)
		{
			int *ix = PyArray_DATA((PyArrayObject *)x);
			for (npy_intp i = 0; i < n; i++)
			{
				rx = ran_table[k].nargs == 1 ? ran_table[k].f1(ra[i % na]) : ran_table[k].f2(ra[i % na], rb[i % nb]);
				if (isnan(rx) || rx > INT_MAX || rx <= INT_MIN)
				{

					PyObject *y = PyArray_Cast((PyArrayObject *)x, NPY_DOUBLE);
					Py_DECREF(x);
					x = y;
					if (x == NULL)
					{
						goto done;
					}
					if (isnan(rx))
					{
						naflag = 1;
					}
					((double *)PyArray_DATA((PyArrayObject *)x))[i] = rx;
					i0 = i + 1;
					use_real = 1;
					break;
				}
				ix[i] = (int)rx;
			}
		}
		if (use_real)
		{
			double *dx = PyArray_DATA((PyArrayObject *)x);
			for (npy_intp i = i0; i < n; i++)
			{
				dx[i] = ran_table[k].nargs == 1 ? ran_table[k].f1(ra[i % na]) : ran_table[k].f2(ra[i % na], rb[i % nb]);
				if (isnan(dx[i]))
				{
					naflag = 1;
				}
			}
		}
	}
done:
	Py_XDECREF(a);
	Py_XDECREF(b);
	if (x == NULL)
	{
		return NULL;
	}
	return Py_BuildValue("(NiN)", x, naflag, take_warnings());
}

static PyObject *py_r_sample(PyObject *self, PyObject *args)
{
	double dn;
	Py_ssize_t k;
	int replace;
	PyObject *y;
	int bad;
	(void)self;
	if (!PyArg_ParseTuple(args, "dnp", &dn, &k, &replace))
	{
		return NULL;
	}
	if (!isfinite(dn) || dn < 0 || dn > 4.5e15 || (k > 0 && dn == 0))
	{
		PyErr_SetString(PyExc_ValueError, "invalid first argument");
		return NULL;
	}
	if (k < 0)
	{
		PyErr_SetString(PyExc_ValueError, "invalid 'size' argument");
		return NULL;
	}
	if (!replace && k > dn)
	{
		PyErr_SetString(PyExc_ValueError, "cannot take a sample larger than the population when 'replace = FALSE'");
		return NULL;
	}
	{
		npy_intp d = k;
		y = PyArray_SimpleNew(1, &d, (dn > INT_MAX || k > INT_MAX) ? NPY_DOUBLE : NPY_INT32);
	}
	if (y == NULL)
	{
		return NULL;
	}
	if (dn > INT_MAX || k > INT_MAX)
	{
		bad = rmath_sample_real(dn, (size_t)k, replace, PyArray_DATA((PyArrayObject *)y));
	}
	else
	{
		bad = rmath_sample_int((int)dn, (int)k, replace, PyArray_DATA((PyArrayObject *)y));
	}
	if (bad)
	{
		Py_DECREF(y);
		return PyErr_NoMemory();
	}
	return y;
}

static double f_dnorm(const double *a, const int *g) { return dnorm(a[0], a[1], a[2], g[0]); }
static double f_pnorm(const double *a, const int *g) { return pnorm(a[0], a[1], a[2], g[0], g[1]); }
static double f_qnorm(const double *a, const int *g) { return qnorm(a[0], a[1], a[2], g[0], g[1]); }
static double f_plogis(const double *a, const int *g) { return plogis(a[0], a[1], a[2], g[0], g[1]); }
static double f_dlnorm(const double *a, const int *g) { return dlnorm(a[0], a[1], a[2], g[0]); }
static double f_dgamma(const double *a, const int *g) { return dgamma(a[0], a[1], a[2], g[0]); }
static double f_dpois(const double *a, const int *g) { return dpois(a[0], a[1], g[0]); }
static double f_digamma(const double *a, const int *g) { (void)g; return digamma(a[0]); }
static double f_trigamma(const double *a, const int *g) { (void)g; return trigamma(a[0]); }
static double f_lgamma(const double *a, const int *g) { (void)g; return lgammafn(a[0]); }
static double f_psigamma(const double *a, const int *g) { (void)g; return psigamma(a[0], a[1]); }

static const struct
{
	const char *name;
	int nargs;
	int nflags;
	double (*f)(const double *, const int *);
} math_table[] =
{
	{"dnorm", 3, 1, f_dnorm},
	{"pnorm", 3, 2, f_pnorm},
	{"qnorm", 3, 2, f_qnorm},
	{"plogis", 3, 2, f_plogis},
	{"dlnorm", 3, 1, f_dlnorm},
	{"dgamma", 3, 1, f_dgamma},
	{"dpois", 2, 1, f_dpois},
	{"digamma", 1, 0, f_digamma},
	{"trigamma", 1, 0, f_trigamma},
	{"lgamma", 1, 0, f_lgamma},
	{"psigamma", 2, 0, f_psigamma},
	{NULL, 0, 0, NULL}
};

static PyObject *py_r_math(PyObject *self, PyObject *args)
{
	const char *name;
	PyObject *vals;
	PyObject *flags;
	PyArrayObject *v[3] = {NULL, NULL, NULL};
	const double *p[3];
	npy_intp len[3];
	npy_intp n = 0;
	int g[2] = {0, 0};
	int k;
	int j;
	int nanflag = 0;
	PyObject *x = NULL;
	(void)self;
	if (!PyArg_ParseTuple(args, "sOO", &name, &vals, &flags))
	{
		return NULL;
	}
	rmath_clear_warnings();
	for (k = 0; math_table[k].name && strcmp(math_table[k].name, name); k++)
	{
	}
	if (math_table[k].name == NULL || !PyTuple_Check(vals) || PyTuple_GET_SIZE(vals) != math_table[k].nargs || !PyTuple_Check(flags) || PyTuple_GET_SIZE(flags) != math_table[k].nflags)
	{
		PyErr_Format(PyExc_ValueError, "internal error: bad call of math function '%s'", name);
		return NULL;
	}
	for (j = 0; j < math_table[k].nflags; j++)
	{
		g[j] = PyObject_IsTrue(PyTuple_GET_ITEM(flags, j));
		if (g[j] < 0)
		{
			return NULL;
		}
	}
	for (j = 0; j < math_table[k].nargs; j++)
	{
		v[j] = as_double(PyTuple_GET_ITEM(vals, j));
		if (v[j] == NULL)
		{
			goto done;
		}
		p[j] = PyArray_DATA(v[j]);
		len[j] = PyArray_SIZE(v[j]);
		if (len[j] > n)
		{
			n = len[j];
		}
	}
	for (j = 0; j < math_table[k].nargs; j++)
	{
		if (len[j] == 0)
		{
			n = 0;
		}
	}
	x = PyArray_SimpleNew(1, &n, NPY_DOUBLE);
	if (x == NULL)
	{
		goto done;
	}
	{
		double *rx = PyArray_DATA((PyArrayObject *)x);
		double a[3];
		for (npy_intp i = 0; i < n; i++)
		{
			int anynan = 0;
			for (j = 0; j < math_table[k].nargs; j++)
			{
				a[j] = p[j][i % len[j]];
				anynan |= isnan(a[j]);
			}
			rx[i] = math_table[k].f(a, g);
			if (isnan(rx[i]) && !anynan)
			{
				nanflag = 1;
			}
		}
	}
done:
	for (j = 0; j < 3; j++)
	{
		Py_XDECREF(v[j]);
	}
	if (x == NULL)
	{
		return NULL;
	}
	return Py_BuildValue("(NiN)", x, nanflag, take_warnings());
}

static PyObject *py_r_unif_rand(PyObject *self, PyObject *arg)
{
	Py_ssize_t n = PyLong_AsSsize_t(arg);
	PyObject *x;
	(void)self;
	if (n < 0)
	{
		if (!PyErr_Occurred())
		{
			PyErr_SetString(PyExc_ValueError, "invalid arguments");
		}
		return NULL;
	}
	{
		npy_intp d = n;
		x = PyArray_SimpleNew(1, &d, NPY_DOUBLE);
	}
	if (x)
	{
		double *rx = PyArray_DATA((PyArrayObject *)x);
		for (Py_ssize_t i = 0; i < n; i++)
		{
			rx[i] = unif_rand();
		}
	}
	return x;
}

static PyObject *py_r_sample_prob(PyObject *self, PyObject *args)
{
	int n, k, replace;
	PyObject *oprob;
	PyArrayObject *prob = NULL;
	PyObject *y = NULL;
	(void)self;
	if (!PyArg_ParseTuple(args, "iipO", &n, &k, &replace, &oprob)) return NULL;
	if (n < 0 || (k > 0 && n == 0)) {
		PyErr_SetString(PyExc_ValueError, "invalid first argument");
		return NULL;
	}
	if (k < 0) {
		PyErr_SetString(PyExc_ValueError, "invalid 'size' argument");
		return NULL;
	}
	if (!replace && k > n) {
		PyErr_SetString(PyExc_ValueError, "cannot take a sample larger than the population when 'replace = FALSE'");
		return NULL;
	}
	prob = (PyArrayObject *)PyArray_FROMANY(oprob, NPY_DOUBLE, 1, 1, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST | NPY_ARRAY_ENSURECOPY);
	if (prob == NULL) return NULL;
	double *p = PyArray_DATA(prob);
	if (PyArray_SIZE(prob) != n) {
		PyErr_SetString(PyExc_ValueError, "incorrect number of probabilities");
		goto done;
	}
	{
		double sum = 0.0;
		int npos = 0;
		for (int i = 0; i < n; i++) {
			if (!isfinite(p[i])) {
				PyErr_SetString(PyExc_ValueError, "NA in probability vector");
				goto done;
			}
			if (p[i] < 0.0) {
				PyErr_SetString(PyExc_ValueError, "negative probability");
				goto done;
			}
			if (p[i] > 0.0) {
				npos++;
				sum += p[i];
			}
		}
		if (npos == 0 || (!replace && k > npos)) {
			PyErr_SetString(PyExc_ValueError, "too few positive probabilities");
			goto done;
		}
		for (int i = 0; i < n; i++) p[i] /= sum;
	}
	{
		npy_intp d = k;
		y = PyArray_SimpleNew(1, &d, NPY_INT32);
	}
	if (y == NULL) {
		goto done;
	}
	if (rmath_sample_prob(n, p, replace, k, PyArray_DATA((PyArrayObject *)y)) < 0) {
		Py_CLEAR(y);
		PyErr_NoMemory();
	}
done:
	Py_DECREF(prob);
	return y;
}

static const struct
{
	const char *name;
	double (*f)(double);
} math1_table[] =
{
	{"exp", Rexp},
	{"log", R_log},
	{"log1p", Rlog1p},
	{"expm1", Rexpm1},
	{"log2", R_log2},
	{"log10", R_log10},
	{"sqrt", Rsqrt},
	{NULL, NULL}
};

static PyObject *py_r_math1(PyObject *self, PyObject *args)
{
	const char *name;
	PyObject *ox;
	PyArrayObject *x;
	PyObject *y;
	int k;
	int nanflag = 0;
	(void)self;
	if (!PyArg_ParseTuple(args, "sO", &name, &ox))
	{
		return NULL;
	}
	for (k = 0; math1_table[k].name && strcmp(math1_table[k].name, name); k++)
	{
	}
	if (math1_table[k].name == NULL)
	{
		PyErr_Format(PyExc_ValueError, "internal error: unknown function '%s'", name);
		return NULL;
	}
	x = as_double(ox);
	if (x == NULL)
	{
		return NULL;
	}
	{
		npy_intp n = PyArray_SIZE(x);
		const double *a = PyArray_DATA(x);
		double *b;
		y = PyArray_SimpleNew(1, &n, NPY_DOUBLE);
		if (y == NULL)
		{
			Py_DECREF(x);
			return NULL;
		}
		b = PyArray_DATA((PyArrayObject *)y);
		for (npy_intp i = 0; i < n; i++)
		{
			b[i] = math1_table[k].f(a[i]);
			if (isnan(b[i]) && !isnan(a[i]))
			{
				nanflag = 1;
			}
		}
	}
	Py_DECREF(x);
	return Py_BuildValue("(Ni)", y, nanflag);
}

static PyObject *py_r_pow(PyObject *self, PyObject *args)
{
	PyObject *ox;
	PyObject *oy;
	PyArrayObject *x;
	PyArrayObject *y = NULL;
	PyObject *z = NULL;
	(void)self;
	if (!PyArg_ParseTuple(args, "OO", &ox, &oy))
	{
		return NULL;
	}
	x = as_double(ox);
	if (x == NULL || (y = as_double(oy)) == NULL)
	{
		Py_XDECREF(x);
		return NULL;
	}
	{
		npy_intp n1 = PyArray_SIZE(x);
		npy_intp n2 = PyArray_SIZE(y);
		npy_intp n = (n1 == 0 || n2 == 0) ? 0 : (n1 > n2 ? n1 : n2);
		const double *a = PyArray_DATA(x);
		const double *b = PyArray_DATA(y);
		z = PyArray_SimpleNew(1, &n, NPY_DOUBLE);
		if (z != NULL)
		{
			double *c = PyArray_DATA((PyArrayObject *)z);
			for (npy_intp i = 0; i < n; i++)
			{
				c[i] = R_POW(a[i % n1], b[i % n2]);
			}
		}
	}
	Py_DECREF(x);
	Py_DECREF(y);
	return z;
}

static PyObject *py_r_sum(PyObject *self, PyObject *args)
{
	PyObject *ox;
	int narm;
	PyArrayObject *x;
	double value;
	(void)self;
	if (!PyArg_ParseTuple(args, "Op", &ox, &narm) || (x = as_double(ox)) == NULL)
	{
		return NULL;
	}
	value = rmath_sum(PyArray_DATA(x), (size_t)PyArray_SIZE(x), narm);
	Py_DECREF(x);
	return PyFloat_FromDouble(value);
}

static PyObject *py_r_mean(PyObject *self, PyObject *ox)
{
	PyArrayObject *x = as_double(ox);
	double value;
	(void)self;
	if (x == NULL)
	{
		return NULL;
	}
	value = rmath_mean(PyArray_DATA(x), (size_t)PyArray_SIZE(x));
	Py_DECREF(x);
	return PyFloat_FromDouble(value);
}

static PyObject *py_r_cumsum(PyObject *self, PyObject *ox)
{
	PyArrayObject *x = as_double(ox);
	PyObject *y;
	npy_intp n;
	(void)self;
	if (x == NULL)
	{
		return NULL;
	}
	n = PyArray_SIZE(x);
	y = PyArray_SimpleNew(1, &n, NPY_DOUBLE);
	if (y != NULL)
	{
		rmath_cumsum(PyArray_DATA(x), (size_t)n, PyArray_DATA((PyArrayObject *)y));
	}
	Py_DECREF(x);
	return y;
}

static PyObject *py_r_colsum(PyObject *self, PyObject *args)
{
	PyObject *ox;
	Py_ssize_t n;
	Py_ssize_t p;
	int op;
	int narm;
	PyArrayObject *x;
	PyObject *ans;
	npy_intp d;
	(void)self;
	if (!PyArg_ParseTuple(args, "Onnip", &ox, &n, &p, &op, &narm) || (x = as_double(ox)) == NULL)
	{
		return NULL;
	}
	if (PyArray_SIZE(x) != (npy_intp)n * p)
	{
		Py_DECREF(x);
		PyErr_SetString(PyExc_ValueError, "internal error: matrix size does not match its dimensions");
		return NULL;
	}
	d = (op == 0 || op == 1) ? p : n;
	ans = PyArray_SimpleNew(1, &d, NPY_DOUBLE);
	if (ans != NULL && rmath_colsum(PyArray_DATA(x), (size_t)n, (size_t)p, op, narm, PyArray_DATA((PyArrayObject *)ans)) < 0)
	{
		Py_CLEAR(ans);
		PyErr_NoMemory();
	}
	Py_DECREF(x);
	return ans;
}

PyMethodDef sirat_rmath_methods[] =
{
	{"set_seed", py_set_seed, METH_O, "set_seed(seed): R's set.seed(seed)"},
	{"r_random", py_r_random, METH_VARARGS, "r_random(name, n, a[, b]) -> (values, naflag, warnings)"},
	{"r_sample", py_r_sample, METH_VARARGS, "r_sample(n, size, replace) -> 1-based indices"},
	{"r_sample_prob", py_r_sample_prob, METH_VARARGS, "r_sample_prob(n, size, replace, prob) -> 1-based indices"},
	{"r_math", py_r_math, METH_VARARGS, "r_math(name, args, flags) -> (values, nanflag, warnings)"},
	{"r_unif_rand", py_r_unif_rand, METH_O, "r_unif_rand(n): n draws of unif_rand()"},
	{"r_math1", py_r_math1, METH_VARARGS, "r_math1(name, x) -> (values, nanflag)"},
	{"r_pow", py_r_pow, METH_VARARGS, "r_pow(x, y) -> x ^ y"},
	{"r_sum", py_r_sum, METH_VARARGS, "r_sum(x, narm) -> float"},
	{"r_mean", py_r_mean, METH_O, "r_mean(x) -> float"},
	{"r_cumsum", py_r_cumsum, METH_O, "r_cumsum(x) -> values"},
	{"r_colsum", py_r_colsum, METH_VARARGS, "r_colsum(x, n, p, op, narm) -> values"},
	{NULL, NULL, 0, NULL}
};
