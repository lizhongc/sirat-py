#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL SIRAT_ARRAY_API
#define NO_IMPORT_ARRAY
#include <numpy/arrayobject.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "SIRAT.h"

#define NA_INT INT_MIN

static _Thread_local int interrupted = 0;

int sirat_interrupted(void)
{
	PyGILState_STATE g = PyGILState_Ensure();
	if (PyErr_CheckSignals() < 0)
	{
		PyErr_Clear();
		interrupted = 1;
	}
	PyGILState_Release(g);
	return interrupted;
}

typedef struct
{
	PyObject *keep;
	void *ptr[64];
	int nptr;
} sirat_args;

static int args_init(sirat_args *a)
{
	memset(a, 0, sizeof(*a));
	a->keep = PyList_New(0);
	return a->keep == NULL;
}

static void args_free(sirat_args *a)
{
	int k;
	for (k = 0; k < a->nptr; k++)
	{
		free(a->ptr[k]);
	}
	Py_XDECREF(a->keep);
}

static void *args_alloc(sirat_args *a, size_t n, size_t size)
{
	void *p;
	if (a->nptr >= 64)
	{
		PyErr_SetString(PyExc_RuntimeError, "internal error: too many allocations");
		return NULL;
	}
	p = calloc(n ? n : 1, size);
	if (p == NULL)
	{
		PyErr_NoMemory();
		return NULL;
	}
	a->ptr[a->nptr++] = p;
	return p;
}

static PyObject *el(PyObject *list, const char *name)
{
	PyObject *v;
	if (!PyDict_Check(list))
	{
		PyErr_Format(PyExc_TypeError, "internal error: expected a dict holding '%s'", name);
		return NULL;
	}
	v = PyDict_GetItemString(list, name);
	if (v == NULL)
	{
		PyErr_Format(PyExc_RuntimeError, "internal error: no element '%s' in the list passed to C", name);
	}
	return v;
}

static int is_null(PyObject *o)
{
	return o == Py_None;
}

static PyArrayObject *as_array(sirat_args *a, PyObject *o, int type, const char *what)
{
	PyArrayObject *x;
	PyArrayObject *y;
	char kind;
	x = (PyArrayObject *)PyArray_FROMANY(o, NPY_NOTYPE, 0, 0, NPY_ARRAY_DEFAULT);
	if (x == NULL)
	{
		return NULL;
	}
	kind = PyArray_DESCR(x)->kind;
	if (!(kind == 'b' || kind == 'i' || kind == 'u' || (type == NPY_DOUBLE && kind == 'f')))
	{
		PyErr_Format(PyExc_TypeError, "internal error: '%s' must be %s", what, type == NPY_DOUBLE ? "numeric" : "integer");
		Py_DECREF(x);
		return NULL;
	}
	y = (PyArrayObject *)PyArray_FROMANY((PyObject *)x, type, 0, 0, NPY_ARRAY_F_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
	Py_DECREF(x);
	if (y == NULL)
	{
		return NULL;
	}
	if (PyList_Append(a->keep, (PyObject *)y))
	{
		Py_DECREF(y);
		return NULL;
	}
	Py_DECREF(y);
	return y;
}

static int get_real(sirat_args *a, PyObject *o, const char *what, const double **p, int *n)
{
	PyArrayObject *x = as_array(a, o, NPY_DOUBLE, what);
	if (x == NULL)
	{
		return 1;
	}
	*p = (const double *)PyArray_DATA(x);
	if (n)
	{
		*n = (int)PyArray_SIZE(x);
	}
	return 0;
}

static int get_int(sirat_args *a, PyObject *o, const char *what, const int **p, int *n)
{
	PyArrayObject *x = as_array(a, o, NPY_INT32, what);
	if (x == NULL)
	{
		return 1;
	}
	*p = (const int *)PyArray_DATA(x);
	if (n)
	{
		*n = (int)PyArray_SIZE(x);
	}
	return 0;
}

static int as_real(PyObject *o, double *v)
{
	PyArrayObject *x;
	if (is_null(o))
	{
		*v = NAN;
		return 0;
	}
	x = (PyArrayObject *)PyArray_FROMANY(o, NPY_DOUBLE, 0, 0, NPY_ARRAY_DEFAULT | NPY_ARRAY_FORCECAST);
	if (x == NULL)
	{
		return 1;
	}
	*v = PyArray_SIZE(x) > 0 ? ((double *)PyArray_DATA(x))[0] : NAN;
	Py_DECREF(x);
	return 0;
}

static int as_int(PyObject *o, int *v)
{
	double d;
	if (as_real(o, &d))
	{
		return 1;
	}
	*v = (isnan(d) || d >= INT_MAX + 1.0 || d <= INT_MIN) ? NA_INT : (int)d;
	return 0;
}

static int as_logical(PyObject *o, int *v)
{
	double d;
	if (as_real(o, &d))
	{
		return 1;
	}
	*v = isnan(d) ? NA_INT : (d != 0);
	return 0;
}

static int get_strings(sirat_args *a, PyObject *o, const char *what, const char ***p, int *n)
{
	PyObject *list;
	Py_ssize_t k;
	Py_ssize_t m;
	if (PyUnicode_Check(o))
	{
		list = PyList_New(1);
		if (list == NULL)
		{
			return 1;
		}
		Py_INCREF(o);
		PyList_SET_ITEM(list, 0, o);
	}
	else if (PyArray_Check(o))
	{
		list = PyObject_CallMethod(o, "tolist", NULL);
	}
	else
	{
		list = PySequence_List(o);
	}
	if (list == NULL)
	{
		return 1;
	}
	if (!PyList_Check(list) || PyList_Append(a->keep, list))
	{
		if (!PyErr_Occurred())
		{
			PyErr_Format(PyExc_TypeError, "internal error: '%s' must be character", what);
		}
		Py_DECREF(list);
		return 1;
	}
	Py_DECREF(list);
	m = PyList_GET_SIZE(list);
	*p = args_alloc(a, (size_t)m, sizeof(const char *));
	if (*p == NULL)
	{
		return 1;
	}
	for (k = 0; k < m; k++)
	{
		PyObject *s = PyList_GET_ITEM(list, k);
		if (!PyUnicode_Check(s))
		{
			PyErr_Format(PyExc_TypeError, "internal error: '%s' must be character", what);
			return 1;
		}
		(*p)[k] = PyUnicode_AsUTF8(s);
		if ((*p)[k] == NULL)
		{
			return 1;
		}
	}
	if (n)
	{
		*n = (int)m;
	}
	return 0;
}

static int get_string(sirat_args *a, PyObject *o, const char *what, const char **p)
{
	const char **v;
	int n;
	if (get_strings(a, o, what, &v, &n))
	{
		return 1;
	}
	if (n < 1)
	{
		PyErr_Format(PyExc_TypeError, "internal error: '%s' is empty", what);
		return 1;
	}
	*p = v[0];
	return 0;
}

#define EL(var, list, name) do { if ((var = el(list, name)) == NULL) goto fail; } while (0)
#define REALV(list, name, p, n) do { PyObject *o_; EL(o_, list, name); if (get_real(&A, o_, name, p, n)) goto fail; } while (0)
#define INTV(list, name, p, n) do { PyObject *o_; EL(o_, list, name); if (get_int(&A, o_, name, p, n)) goto fail; } while (0)
#define ASREAL(list, name, v) do { PyObject *o_; EL(o_, list, name); if (as_real(o_, v)) goto fail; } while (0)
#define ASINT(list, name, v) do { PyObject *o_; EL(o_, list, name); if (as_int(o_, v)) goto fail; } while (0)
#define ASLGL(list, name, v) do { PyObject *o_; EL(o_, list, name); if (as_logical(o_, v)) goto fail; } while (0)
#define STR(list, name, p) do { PyObject *o_; EL(o_, list, name); if (get_string(&A, o_, name, p)) goto fail; } while (0)
#define STRS(list, name, p, n) do { PyObject *o_; EL(o_, list, name); if (get_strings(&A, o_, name, p, n)) goto fail; } while (0)

static PyObject *int_vec(const int *x, int n)
{
	npy_intp d = n;
	PyObject *y = PyArray_SimpleNew(1, &d, NPY_INT32);
	if (y && n > 0)
	{
		memcpy(PyArray_DATA((PyArrayObject *)y), x, (size_t)n * sizeof(int));
	}
	return y;
}

static PyObject *real_vec(const double *x, int n)
{
	npy_intp d = n;
	PyObject *y = PyArray_SimpleNew(1, &d, NPY_DOUBLE);
	if (y && n > 0)
	{
		memcpy(PyArray_DATA((PyArrayObject *)y), x, (size_t)n * sizeof(double));
	}
	return y;
}

static PyObject *str_vec(char *const *x, int n)
{
	PyObject *y = PyList_New(n);
	int k;
	if (y == NULL)
	{
		return NULL;
	}
	for (k = 0; k < n; k++)
	{
		PyObject *s = PyUnicode_DecodeUTF8(x[k], (Py_ssize_t)strlen(x[k]), "surrogateescape");
		if (s == NULL)
		{
			Py_DECREF(y);
			return NULL;
		}
		PyList_SET_ITEM(y, k, s);
	}
	return y;
}

static int put(PyObject *d, const char *name, PyObject *v)
{
	int bad;
	if (v == NULL)
	{
		return 1;
	}
	bad = PyDict_SetItemString(d, name, v);
	Py_DECREF(v);
	return bad;
}

typedef struct
{
	sirat_fasta fa;
	sirat_fasta bg;
	sirat_sampler sp;
	sirat_qprofile qp;
	sirat_atac atac;
	void *tmp[16];
	int ntmp;
	char msg[SIRAT_MSG_LEN];
} sirat_held;

static void held_free(sirat_held *h)
{
	int k;
	sirat_qprofile_free(&h->qp);
	sirat_sampler_free(&h->sp);
	sirat_atac_free(&h->atac);
	sirat_fasta_free(&h->fa);
	sirat_fasta_free(&h->bg);
	for (k = 0; k < h->ntmp; k++)
	{
		free(h->tmp[k]);
	}
}

static void *held_alloc(sirat_held *h, size_t n, size_t size)
{
	void *p = calloc(n ? n : 1, size);
	h->tmp[h->ntmp++] = p;
	return p;
}

static int fail_msg(sirat_held *h, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(h->msg, SIRAT_MSG_LEN, fmt, ap);
	va_end(ap);
	return 1;
}

typedef int (*sirat_body)(void *);

static int run_body(sirat_body body, void *ctx)
{
	int bad;
	PyThreadState *ts;
	interrupted = 0;
	ts = PyEval_SaveThread();
	bad = body(ctx);
	PyEval_RestoreThread(ts);
	return bad;
}

static PyObject *raise_msg(sirat_held *h)
{
	if (interrupted)
	{
		interrupted = 0;
		PyErr_SetNone(PyExc_KeyboardInterrupt);
	}
	else if (strncmp(h->msg, "out of memory", 13) == 0)
	{
		PyErr_SetString(PyExc_MemoryError, h->msg);
	}
	else
	{
		PyErr_SetString(PyExc_RuntimeError, h->msg);
	}
	return NULL;
}

static int fasta_to_dict(const sirat_fasta *fa, PyObject *out)
{
	int *first = malloc((size_t)(fa->n ? fa->n : 1) * sizeof(int));
	int k;
	int bad;
	if (first == NULL)
	{
		PyErr_NoMemory();
		return 1;
	}
	if (sirat_fasta_first(fa, first))
	{
		free(first);
		PyErr_NoMemory();
		return 1;
	}
	for (k = 0; k < fa->n; k++)
	{
		first[k] += 1;
	}
	bad = put(out, "name", str_vec(fa->name, fa->n)) || put(out, "length", int_vec(fa->len, fa->n)) || put(out, "first", int_vec(first, fa->n));
	free(first);
	return bad;
}

typedef struct
{
	sirat_held h;
	const char *file;
	int simplify;
} fasta_ctx;

static int scanfasta_body(void *data)
{
	fasta_ctx *c = data;
	return sirat_fasta_read(c->file, c->simplify, &c->h.fa, c->h.msg);
}

static PyObject *C_scanFasta(PyObject *self, PyObject *args)
{
	PyObject *file;
	PyObject *simplify;
	PyObject *out = NULL;
	fasta_ctx c;
	sirat_args A;
	(void)self;
	if (!PyArg_ParseTuple(args, "OO", &file, &simplify) || args_init(&A))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));
	if (get_string(&A, file, "file", &c.file) || as_logical(simplify, &c.simplify))
	{
		goto fail;
	}
	if (run_body(scanfasta_body, &c))
	{
		raise_msg(&c.h);
		goto fail;
	}
	out = PyDict_New();
	if (out == NULL || fasta_to_dict(&c.h.fa, out))
	{
		Py_CLEAR(out);
	}
fail:
	held_free(&c.h);
	args_free(&A);
	return out;
}

static int fastaheaders_body(void *data)
{
	fasta_ctx *c = data;
	return sirat_fasta_headers(c->file, &c->h.fa, c->h.msg);
}

static PyObject *C_fastaHeaders(PyObject *self, PyObject *file)
{
	PyObject *out = NULL;
	fasta_ctx c;
	sirat_args A;
	(void)self;
	if (args_init(&A))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));
	if (get_string(&A, file, "file", &c.file))
	{
		goto fail;
	}
	if (run_body(fastaheaders_body, &c))
	{
		raise_msg(&c.h);
		goto fail;
	}
	out = PyDict_New();
	if (out == NULL || put(out, "header", str_vec(c.h.fa.name, c.h.fa.n)) || put(out, "length", int_vec(c.h.fa.len, c.h.fa.n)))
	{
		Py_CLEAR(out);
	}
fail:
	held_free(&c.h);
	args_free(&A);
	return out;
}

typedef struct
{
	int present;
	const char *symbols;
	const int *quality;
	int length;
	int ncp;
	const double *cp;
	const double *in[2];
	const double *tr[2];
	const double *er[2];
	const double *su[2];
} qprof_args;

static int get_qprof(sirat_args *a, PyObject *x, qprof_args *q)
{
	sirat_args A = *a;
	PyObject *cp;
	int bad = 1;
	memset(q, 0, sizeof(*q));
	if (is_null(x))
	{
		return 0;
	}
	q->present = 1;
	REALV(x, "init1", &q->in[0], NULL);
	REALV(x, "init2", &q->in[1], NULL);
	REALV(x, "trans1", &q->tr[0], NULL);
	REALV(x, "trans2", &q->tr[1], NULL);
	REALV(x, "error1", &q->er[0], NULL);
	REALV(x, "error2", &q->er[1], NULL);
	REALV(x, "subst1", &q->su[0], NULL);
	REALV(x, "subst2", &q->su[1], NULL);
	EL(cp, x, "classprob");
	if (get_real(&A, cp, "classprob", &q->cp, &q->ncp))
	{
		goto fail;
	}
	{
		PyArrayObject *arr = (PyArrayObject *)PyList_GET_ITEM(A.keep, PyList_GET_SIZE(A.keep) - 1);
		q->ncp = PyArray_NDIM(arr) >= 2 ? (int)PyArray_DIM(arr, 0) : (int)PyArray_SIZE(arr);
	}
	STR(x, "symbols", &q->symbols);
	INTV(x, "quality", &q->quality, NULL);
	ASINT(x, "length", &q->length);
	bad = 0;
fail:
	*a = A;
	return bad;
}

static int qprofile_build(sirat_qprofile *p, const qprof_args *q)
{
	return sirat_qprofile_init(p, q->symbols, q->quality, q->length, q->ncp, q->cp, q->in, q->tr, q->er, q->su);
}

static int unpack_illumina(sirat_args *a, PyObject *illum, sirat_read_opts *opt)
{
	sirat_args A = *a;
	int bad = 1;
	opt->illumina = 1;
	STR(illum, "instrument", &opt->instrument);
	ASINT(illum, "run", &opt->run);
	STR(illum, "flowcell", &opt->flowcell);
	STR(illum, "index", &opt->index);
	ASINT(illum, "lanes", &opt->lanes);
	bad = 0;
fail:
	*a = A;
	return bad;
}

static int unpack_opts(sirat_args *a, PyObject *args, sirat_read_opts *opt, sirat_mol_opts *mo, int *hasmol)
{
	sirat_args A = *a;
	PyObject *illum;
	PyObject *mol;
	const char **rt;
	int nrt;
	int nthreads;
	int bad = 1;
	*opt = (sirat_read_opts){0};
	*mo = (sirat_mol_opts){0};
	EL(illum, args, "illum");
	EL(mol, args, "mol");
	ASINT(args, "read.length", &opt->read_length);
	ASINT(args, "nfrag", &opt->n_frag);
	ASLGL(args, "truth", &opt->truth);
	ASREAL(args, "strand", &opt->strandedness);
	ASINT(args, "nthreads", &nthreads);
	opt->nthreads = sirat_threads(nthreads);
	ASINT(args, "level", &opt->level);
	ASREAL(args, "optical", &opt->optical);
	STRS(args, "rt", &rt, &nrt);
	if (nrt < 2)
	{
		PyErr_SetString(PyExc_RuntimeError, "internal error: 'rt' needs two adapter sequences");
		goto fail;
	}
	opt->rt[0] = rt[0];
	opt->rt[1] = rt[1];
	opt->rtlen[0] = (int)strlen(opt->rt[0]);
	opt->rtlen[1] = (int)strlen(opt->rt[1]);
	ASREAL(args, "dimer", &opt->dimer);
	if (!is_null(illum) && unpack_illumina(&A, illum, opt))
	{
		goto fail;
	}
	*hasmol = !is_null(mol);
	if (*hasmol)
	{
		ASREAL(mol, "complexity", &mo->complexity);
		ASINT(mol, "cycles", &mo->cycles);
		ASREAL(mol, "eta", &mo->eta);
		ASREAL(mol, "eta.a", &mo->eta_a);
		ASREAL(mol, "eta.b", &mo->eta_b);
		ASREAL(mol, "pcr.err", &mo->pcr_err);
		ASINT(mol, "umi.len", &mo->umi_len);
		ASINT(mol, "umi.loc", &mo->umi_loc);
		STR(mol, "spacer", &mo->spacer);
		mo->spacer_len = (int)strlen(mo->spacer);
		ASLGL(mol, "global", &mo->shuffle_global);
		ASLGL(mol, "table", &mo->truth_table);
		STR(mol, "tmpdir", &mo->tmpdir);
	}
	bad = 0;
fail:
	*a = A;
	return bad;
}

static int get_seed(PyObject *o, uint64_t *seed)
{
	PyArrayObject *x = (PyArrayObject *)PyArray_FROMANY(o, NPY_DOUBLE, 0, 0, NPY_ARRAY_DEFAULT | NPY_ARRAY_FORCECAST);
	if (x == NULL)
	{
		return 1;
	}
	if (PyArray_SIZE(x) < 2)
	{
		Py_DECREF(x);
		PyErr_SetString(PyExc_RuntimeError, "internal error: the seed needs two numbers");
		return 1;
	}
	{
		const double *s = PyArray_DATA(x);
		uint64_t hi = (uint64_t)s[0];
		uint64_t lo = (uint64_t)s[1];
		*seed = (hi << 32) | lo;
	}
	Py_DECREF(x);
	return 0;
}

#define SEED(list, name, v) do { PyObject *o_; EL(o_, list, name); if (get_seed(o_, v)) goto fail; } while (0)

typedef struct
{
	sirat_held h;
	sirat_read_opts opt;
	sirat_mol_opts mo;
	int hasmol;
	sirat_fragmodel fm;
	qprof_args q;
	const char *file;
	const char *prefix;
	int simplify;
	uint64_t seed;
	const double *expr;
	int nexpr;
	int hasbg;
	const char *bgfile;
	const double *bgweight;
	int nbgweight;
	const int *bggroup;
	const double *bgshare;
	int *nreads;
	double *efflen;
	int *nopt;
	double ndim;
	int *nmol;
	int *nobs;
} bulk_ctx;

static int bulk_background(bulk_ctx *c, const double **ex, const int **group, const double **share)
{
	sirat_fasta *fa = &c->h.fa;
	sirat_fasta *bgfa = &c->h.bg;
	char msg[SIRAT_MSG_LEN];
	int nt = fa->n;
	double *ex2;
	int *g2;
	unsigned char *us;
	int k;
	if (sirat_fasta_read(c->bgfile, 1, bgfa, msg))
	{
		return fail_msg(&c->h, "background file: %s", msg);
	}
	if (bgfa->n != c->nbgweight)
	{
		return fail_msg(&c->h, "the background file has changed since its headers were read");
	}
	if (sirat_fasta_append(fa, bgfa))
	{
		return fail_msg(&c->h, "out of memory");
	}
	ex2 = held_alloc(&c->h, (size_t)fa->n, sizeof(double));
	g2 = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	us = held_alloc(&c->h, (size_t)fa->n, sizeof(unsigned char));
	if (ex2 == NULL || g2 == NULL || us == NULL)
	{
		return fail_msg(&c->h, "out of memory");
	}
	for (k = 0; k < fa->n; k++)
	{
		ex2[k] = k < nt ? (*ex)[k] : c->bgweight[k - nt];
		g2[k] = k < nt ? 0 : c->bggroup[k - nt];
		us[k] = g2[k] == 2;
	}
	*ex = ex2;
	*group = g2;
	*share = c->bgshare;
	c->opt.unstranded = us;
	return 0;
}

static int simbulk_body(void *data)
{
	bulk_ctx *c = data;
	sirat_fasta *fa = &c->h.fa;
	sirat_sampler *sp = &c->h.sp;
	sirat_frags fs;
	const double *ex;
	const int *group = NULL;
	const double *share = NULL;
	int bad;

	if (c->q.present)
	{
		if (qprofile_build(&c->h.qp, &c->q))
		{
			return fail_msg(&c->h, "out of memory");
		}
		c->opt.qp = &c->h.qp;
	}
	if (sirat_fasta_read(c->file, c->simplify, fa, c->h.msg))
	{
		return 1;
	}
	if (c->nexpr != fa->n)
	{
		return fail_msg(&c->h, "expression.levels has %d values but the FASTA file has %d transcripts.", c->nexpr, fa->n);
	}
	ex = c->expr;
	if (c->hasbg && bulk_background(c, &ex, &group, &share))
	{
		return 1;
	}
	if (sirat_sampler_build(sp, fa->len, ex, fa->n, &c->fm, fa->seq, group, share, c->opt.nthreads, c->h.msg))
	{
		return 1;
	}

	c->nreads = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	c->efflen = held_alloc(&c->h, (size_t)fa->n, sizeof(double));
	c->nopt = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	c->nmol = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	c->nobs = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	if (c->nreads == NULL || c->efflen == NULL || c->nopt == NULL || c->nmol == NULL || c->nobs == NULL)
	{
		return fail_msg(&c->h, "out of memory");
	}
	c->ndim = 0;
	memcpy(c->efflen, sp->eff, (size_t)fa->n * sizeof(double));

	fs = (sirat_frags){sirat_draw_rna, sp, fa->n, sp->M, NULL};
	if (!c->hasmol)
	{
		bad = sirat_simreads(fa, &fs, c->prefix, &c->opt, c->seed, c->nreads, c->nopt, &c->ndim, c->h.msg);
	}
	else
	{
		bad = sirat_simreads_mol(fa, &fs, c->prefix, &c->opt, &c->mo, c->seed, c->nreads, c->nmol, c->nobs, c->nopt, &c->ndim, c->h.msg);
	}
	return bad;
}

static PyObject *C_simBulk(PyObject *self, PyObject *args)
{
	PyObject *out = NULL;
	PyObject *o;
	PyObject *bg;
	bulk_ctx c;
	sirat_args A;
	int n;
	(void)self;
	if (args_init(&A))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));

	if (unpack_opts(&A, args, &c.opt, &c.mo, &c.hasmol))
	{
		goto fail;
	}
	ASINT(args, "fmin", &c.fm.m);
	ASINT(args, "fmax", &c.fm.M);
	ASREAL(args, "fmean", &c.fm.mu);
	ASREAL(args, "fsd", &c.fm.sd);
	EL(o, args, "wlen");
	c.fm.wlen = NULL;
	if (!is_null(o))
	{
		if (get_real(&A, o, "wlen", &c.fm.wlen, &n))
		{
			goto fail;
		}
		if (n != c.fm.M - c.fm.m + 1)
		{
			PyErr_SetString(PyExc_RuntimeError, "the fragment-length weights must cover fragment.length.min to fragment.length.max");
			goto fail;
		}
	}
	ASREAL(args, "degr", &c.fm.delta);
	EL(o, args, "gcw");
	c.fm.gcw = NULL;
	if (!is_null(o) && get_real(&A, o, "gcw", &c.fm.gcw, NULL))
	{
		goto fail;
	}
	EL(o, args, "qprof");
	if (get_qprof(&A, o, &c.q))
	{
		goto fail;
	}
	STR(args, "file", &c.file);
	STR(args, "prefix", &c.prefix);
	ASLGL(args, "simplify", &c.simplify);
	SEED(args, "seed", &c.seed);
	REALV(args, "expr", &c.expr, &c.nexpr);
	EL(bg, args, "bg");
	c.hasbg = !is_null(bg);
	if (c.hasbg)
	{
		STR(bg, "file", &c.bgfile);
		REALV(bg, "weight", &c.bgweight, &c.nbgweight);
		INTV(bg, "group", &c.bggroup, NULL);
		REALV(bg, "share", &c.bgshare, NULL);
	}

	if (run_body(simbulk_body, &c))
	{
		raise_msg(&c.h);
		goto fail;
	}

	n = c.h.fa.n;
	out = PyDict_New();
	if (out == NULL || fasta_to_dict(&c.h.fa, out) || put(out, "nreads", int_vec(c.nreads, n)) || put(out, "efflen", real_vec(c.efflen, n)) || put(out, "noptical", int_vec(c.nopt, n)) || put(out, "ndimer", PyFloat_FromDouble(c.ndim)))
	{
		Py_CLEAR(out);
		goto fail;
	}
	if (c.hasmol && (put(out, "nmolecules", int_vec(c.nmol, n)) || put(out, "nobserved", int_vec(c.nobs, n))))
	{
		Py_CLEAR(out);
	}
fail:
	held_free(&c.h);
	args_free(&A);
	return out;
}

typedef struct
{
	const char **chrnames;
	int nc;
	const int *chrid;
	int K;
	const int *summit;
	int W;
	sirat_atac_presets ps;
} atac_args;

static int get_atac(sirat_args *a, PyObject *args, atac_args *t)
{
	sirat_args A = *a;
	PyObject *tn5;
	int bad = 1;
	STRS(args, "chrnames", &t->chrnames, &t->nc);
	INTV(args, "chrid", &t->chrid, &t->K);
	INTV(args, "summit", &t->summit, NULL);
	ASINT(args, "W", &t->W);
	EL(tn5, args, "tn5");
	ASINT(args, "lmin", &t->ps.lmin);
	ASINT(args, "lmax", &t->ps.lmax);
	INTV(args, "brk", &t->ps.brk, NULL);
	REALV(args, "lenw", &t->ps.lenw, NULL);
	REALV(args, "offw", &t->ps.offw, NULL);
	REALV(args, "bglenw", &t->ps.bglenw, NULL);
	t->ps.tn5 = NULL;
	if (!is_null(tn5) && get_real(&A, tn5, "tn5", &t->ps.tn5, NULL))
	{
		goto fail;
	}
	bad = 0;
fail:
	*a = A;
	return bad;
}

static int *atac_regions(sirat_held *h, const atac_args *t)
{
	const sirat_fasta *fa = &h->fa;
	int nc = t->nc;
	int K = t->K;
	int *rec = held_alloc(h, (size_t)nc, sizeof(int));
	int *chr = held_alloc(h, (size_t)K, sizeof(int));
	char miss[SIRAT_MSG_LEN];
	int nmiss = 0;
	int c;
	int i;
	if (rec == NULL || chr == NULL)
	{
		fail_msg(h, "out of memory");
		return NULL;
	}
	miss[0] = 0;
	for (c = 0; c < nc; c++)
	{
		const char *nm = t->chrnames[c];
		rec[c] = -1;
		for (i = 0; i < fa->n && rec[c] < 0; i++)
		{
			if (strcmp(fa->name[i], nm) == 0)
			{
				rec[c] = i;
			}
		}
		if (rec[c] < 0)
		{
			if (nmiss < 5 && strlen(miss) + strlen(nm) + 3 < sizeof(miss))
			{
				strcat(miss, nmiss ? ", " : "");
				strcat(miss, nm);
			}
			nmiss++;
		}
	}
	if (nmiss > 0)
	{
		fail_msg(h, "%d chromosome%s of the regions %s not in genome.file: %s%s", nmiss, nmiss > 1 ? "s" : "", nmiss > 1 ? "are" : "is", miss, nmiss > 5 ? ", ..." : "");
		return NULL;
	}
	for (i = 0; i < K; i++)
	{
		int z = t->summit[i];
		chr[i] = rec[t->chrid[i]];
		if (z - t->W / 2 + 1 < 1 || z + t->W / 2 > fa->len[chr[i]])
		{
			fail_msg(h, "the window of region %d (summit %d) does not fit on %s (%d bases)", i + 1, z, fa->name[chr[i]], fa->len[chr[i]]);
			return NULL;
		}
	}
	return chr;
}

static int atac_init(sirat_held *h, const atac_args *t, const int *chr)
{
	return sirat_atac_init(&h->atac, &h->fa, t->K, chr, t->summit, &t->ps, h->msg);
}

typedef struct
{
	sirat_held h;
	atac_args t;
	const char *file;
	int n;
	uint64_t seed;
	int nthreads;
	double *omega;
	double *ml;
	double *mr;
	int *hasn;
	double *bg;
	double mtlen;
} atacbuild_ctx;

static int atacbuild_body(void *data)
{
	atacbuild_ctx *c = data;
	sirat_atac *a = &c->h.atac;
	int K = c->t.K;
	int *chr;
	int k;

	if (sirat_fasta_read(c->file, 1, &c->h.fa, c->h.msg))
	{
		return 1;
	}
	chr = atac_regions(&c->h, &c->t);
	if (chr == NULL || atac_init(&c->h, &c->t, chr))
	{
		return 1;
	}
	c->omega = held_alloc(&c->h, (size_t)K * 252, sizeof(double));
	c->ml = held_alloc(&c->h, (size_t)K, sizeof(double));
	c->mr = held_alloc(&c->h, (size_t)K, sizeof(double));
	c->hasn = held_alloc(&c->h, (size_t)K, sizeof(int));
	if (c->omega == NULL || c->ml == NULL || c->mr == NULL || c->hasn == NULL)
	{
		return fail_msg(&c->h, "out of memory");
	}
	if (sirat_atac_build(a, c->t.W, c->n, c->seed, c->nthreads, c->omega, c->ml, c->mr, c->hasn, c->h.msg))
	{
		return 1;
	}

	c->mtlen = 0;
	for (k = 0; k < a->nint; k++)
	{
		if (a->imt[k])
		{
			c->mtlen += a->ilen[k];
		}
	}
	c->bg = held_alloc(&c->h, 63, sizeof(double));
	if (c->bg == NULL || sirat_atac_bgtable(a, c->t.W, c->seed, c->bg))
	{
		return fail_msg(&c->h, "out of memory");
	}
	return 0;
}

static PyObject *C_atacBuild(PyObject *self, PyObject *args)
{
	PyObject *out = NULL;
	PyObject *omega;
	PyObject *bg;
	atacbuild_ctx c;
	sirat_args A;
	int nthreads;
	(void)self;
	if (args_init(&A))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));
	STR(args, "file", &c.file);
	if (get_atac(&A, args, &c.t))
	{
		goto fail;
	}
	ASINT(args, "n", &c.n);
	SEED(args, "seed", &c.seed);
	ASINT(args, "nthreads", &nthreads);
	c.nthreads = sirat_threads(nthreads);

	if (run_body(atacbuild_body, &c))
	{
		raise_msg(&c.h);
		goto fail;
	}

	{
		npy_intp dim[4] = {c.t.K, 4, 3, 21};
		omega = PyArray_ZEROS(4, dim, NPY_DOUBLE, 1);
		if (omega && c.t.K > 0)
		{
			memcpy(PyArray_DATA((PyArrayObject *)omega), c.omega, (size_t)c.t.K * 252 * sizeof(double));
		}
	}
	{
		npy_intp dim[2] = {3, 21};
		bg = PyArray_ZEROS(2, dim, NPY_DOUBLE, 1);
		if (bg)
		{
			memcpy(PyArray_DATA((PyArrayObject *)bg), c.bg, 63 * sizeof(double));
		}
	}
	out = PyDict_New();
	if (out == NULL || put(out, "omega", omega) || put(out, "ml", real_vec(c.ml, c.t.K)) || put(out, "mr", real_vec(c.mr, c.t.K)) || put(out, "hasn", int_vec(c.hasn, c.t.K)) || put(out, "name", str_vec(c.h.fa.name, c.h.fa.n)) || put(out, "length", int_vec(c.h.fa.len, c.h.fa.n)) || put(out, "bg", bg) || put(out, "chrm", PyFloat_FromDouble(c.mtlen)) || put(out, "wmax", PyFloat_FromDouble(c.h.atac.wmax)))
	{
		Py_CLEAR(out);
	}
fail:
	held_free(&c.h);
	args_free(&A);
	return out;
}

typedef struct
{
	sirat_held h;
	atac_args t;
	sirat_read_opts opt;
	sirat_mol_opts mo;
	int hasmol;
	qprof_args q;
	const char *file;
	const char *prefix;
	const char **sn;
	int nsn;
	const double *gcw;
	const double *w;
	const double *pim;
	const double *ml;
	const double *mr;
	const int *hasn;
	int lmax;
	double pisig;
	double pimt;
	uint64_t seed;
	int *nreads;
	int *nopt;
	double ndim;
	int *nmol;
	int *nobs;
} simatac_ctx;

static int simatac_body(void *data)
{
	simatac_ctx *c = data;
	sirat_atac *a = &c->h.atac;
	sirat_frags fs;
	int K = c->t.K;
	int *chr;

	if (c->q.present)
	{
		if (qprofile_build(&c->h.qp, &c->q))
		{
			return fail_msg(&c->h, "out of memory");
		}
		c->opt.qp = &c->h.qp;
	}
	if (sirat_fasta_read(c->file, 1, &c->h.fa, c->h.msg))
	{
		return 1;
	}
	chr = atac_regions(&c->h, &c->t);
	if (chr == NULL || atac_init(&c->h, &c->t, chr))
	{
		return 1;
	}
	if (sirat_atac_sampler(a, c->w, c->pim, c->pisig, c->pimt, c->gcw, c->ml, c->mr, c->hasn, c->h.msg))
	{
		return 1;
	}
	c->nreads = held_alloc(&c->h, (size_t)K + 2, sizeof(int));
	c->nopt = held_alloc(&c->h, (size_t)K + 2, sizeof(int));
	c->nmol = held_alloc(&c->h, (size_t)K + 2, sizeof(int));
	c->nobs = held_alloc(&c->h, (size_t)K + 2, sizeof(int));
	if (c->nreads == NULL || c->nopt == NULL || c->nmol == NULL || c->nobs == NULL)
	{
		return fail_msg(&c->h, "out of memory");
	}
	c->ndim = 0;

	fs = (sirat_frags){sirat_atac_draw, a, K + 2, c->lmax, c->sn};
	if (!c->hasmol)
	{
		return sirat_simreads(&c->h.fa, &fs, c->prefix, &c->opt, c->seed, c->nreads, c->nopt, &c->ndim, c->h.msg);
	}
	return sirat_simreads_mol(&c->h.fa, &fs, c->prefix, &c->opt, &c->mo, c->seed, c->nreads, c->nmol, c->nobs, c->nopt, &c->ndim, c->h.msg);
}

static PyObject *C_simATAC(PyObject *self, PyObject *args)
{
	PyObject *out = NULL;
	PyObject *o;
	simatac_ctx c;
	sirat_args A;
	int K;
	(void)self;
	if (args_init(&A))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));
	STR(args, "file", &c.file);
	STR(args, "prefix", &c.prefix);
	if (get_atac(&A, args, &c.t))
	{
		goto fail;
	}
	K = c.t.K;
	STRS(args, "srcname", &c.sn, &c.nsn);
	if (c.nsn < K + 2)
	{
		PyErr_SetString(PyExc_RuntimeError, "internal error: 'srcname' needs one name per region plus two");
		goto fail;
	}
	EL(o, args, "gcw");
	if (!is_null(o) && get_real(&A, o, "gcw", &c.gcw, NULL))
	{
		goto fail;
	}
	EL(o, args, "qprof");
	if (get_qprof(&A, o, &c.q))
	{
		goto fail;
	}
	REALV(args, "w", &c.w, NULL);
	REALV(args, "pim", &c.pim, NULL);
	REALV(args, "ml", &c.ml, NULL);
	REALV(args, "mr", &c.mr, NULL);
	INTV(args, "hasn", &c.hasn, NULL);
	ASINT(args, "lmax", &c.lmax);
	ASREAL(args, "pisig", &c.pisig);
	ASREAL(args, "pimt", &c.pimt);
	SEED(args, "seed", &c.seed);
	if (unpack_opts(&A, args, &c.opt, &c.mo, &c.hasmol))
	{
		goto fail;
	}

	if (run_body(simatac_body, &c))
	{
		raise_msg(&c.h);
		goto fail;
	}

	out = PyDict_New();
	if (out == NULL || put(out, "nreads", int_vec(c.nreads, K + 2)) || put(out, "noptical", int_vec(c.nopt, K + 2)) || put(out, "ndimer", PyFloat_FromDouble(c.ndim)))
	{
		Py_CLEAR(out);
		goto fail;
	}
	if (c.hasmol && (put(out, "nmolecules", int_vec(c.nmol, K + 2)) || put(out, "nobserved", int_vec(c.nobs, K + 2))))
	{
		Py_CLEAR(out);
	}
fail:
	held_free(&c.h);
	args_free(&A);
	return out;
}

typedef struct
{
	sirat_held h;
	sirat_read_opts opt;
	sirat_cell_opts co;
	qprof_args q;
	const char **bcs;
	const char *file;
	const char *prefix;
	int simplify;
	uint64_t seed;
	int nmtx;
	int *rc;
	int *oc;
	int *pc;
	int *rt;
	int *ot;
	int *pt;
} cells_ctx;

static int unpack_cell_opts(sirat_args *a, PyObject *args, cells_ctx *c)
{
	sirat_args A = *a;
	sirat_read_opts *opt = &c->opt;
	sirat_cell_opts *co = &c->co;
	PyObject *illum;
	int nmcell;
	int nthreads;
	int bad = 1;
	*opt = (sirat_read_opts){0};
	*co = (sirat_cell_opts){0};
	ASINT(args, "nreads", &opt->n_frag);
	ASLGL(args, "truth", &opt->truth);
	ASINT(args, "nthreads", &nthreads);
	opt->nthreads = sirat_threads(nthreads);
	ASINT(args, "level", &opt->level);
	ASREAL(args, "optical", &opt->optical);
	EL(illum, args, "illum");
	if (unpack_illumina(&A, illum, opt))
	{
		goto fail;
	}
	STRS(args, "barcodes", &c->bcs, &co->ncell);
	ASINT(args, "bc.len", &co->bc_len);
	ASINT(args, "umi.len", &co->umi_len);
	ASINT(args, "r1.len", &co->r1_len);
	ASINT(args, "r2.len", &co->r2_len);
	ASINT(args, "index.len", &co->index_len);
	INTV(args, "mcell", &co->mcell, &nmcell);
	co->nmol = (uint64_t)nmcell;
	INTV(args, "mtx", &co->mtx, &c->nmtx);
	REALV(args, "startcum", &co->startcum, &co->smax);
	STR(args, "tso", &co->tso);
	co->tso_len = (int)strlen(co->tso);
	ASREAL(args, "tso.rate", &co->tso_rate);
	ASREAL(args, "tso.5prime", &co->tso_5prime);
	ASINT(args, "cycles", &co->cycles);
	ASREAL(args, "eta", &co->eta);
	ASREAL(args, "eta.a", &co->eta_a);
	ASREAL(args, "eta.b", &co->eta_b);
	ASREAL(args, "pcr.err", &co->pcr_err);
	ASLGL(args, "global", &co->shuffle_global);
	STR(args, "tmpdir", &co->tmpdir);
	ASLGL(args, "table", &co->truth_table);
	bad = 0;
fail:
	*a = A;
	return bad;
}

static int simcells_body(void *data)
{
	cells_ctx *c = data;
	sirat_fasta *fa = &c->h.fa;
	sirat_cell_opts *co = &c->co;
	int k;

	if (c->q.present)
	{
		if (qprofile_build(&c->h.qp, &c->q))
		{
			return fail_msg(&c->h, "out of memory");
		}
		c->opt.qp = &c->h.qp;
	}
	co->barcode = c->bcs;
	if (sirat_fasta_read(c->file, c->simplify, fa, c->h.msg))
	{
		return 1;
	}
	if ((uint64_t)c->nmtx < co->nmol)
	{
		return fail_msg(&c->h, "internal error: a molecule refers to a transcript or cell outside the input");
	}
	for (k = 0; k < (int)co->nmol; k++)
	{
		if (co->mtx[k] < 0 || co->mtx[k] >= fa->n || co->mcell[k] < 0 || co->mcell[k] >= co->ncell)
		{
			return fail_msg(&c->h, "internal error: a molecule refers to a transcript or cell outside the input");
		}
	}
	c->rc = held_alloc(&c->h, (size_t)co->ncell, sizeof(int));
	c->oc = held_alloc(&c->h, (size_t)co->ncell, sizeof(int));
	c->pc = held_alloc(&c->h, (size_t)co->ncell, sizeof(int));
	c->rt = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	c->ot = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	c->pt = held_alloc(&c->h, (size_t)fa->n, sizeof(int));
	if (c->rc == NULL || c->oc == NULL || c->pc == NULL || c->rt == NULL || c->ot == NULL || c->pt == NULL)
	{
		return fail_msg(&c->h, "out of memory");
	}
	return sirat_simcells(fa, &c->opt, co, c->prefix, c->seed, c->rc, c->oc, c->pc, c->rt, c->ot, c->pt, c->h.msg);
}

static PyObject *C_simCells(PyObject *self, PyObject *args)
{
	PyObject *out = NULL;
	PyObject *o;
	cells_ctx c;
	sirat_args A;
	(void)self;
	if (args_init(&A))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));
	if (unpack_cell_opts(&A, args, &c))
	{
		goto fail;
	}
	EL(o, args, "qprof");
	if (get_qprof(&A, o, &c.q))
	{
		goto fail;
	}
	STR(args, "file", &c.file);
	STR(args, "prefix", &c.prefix);
	ASLGL(args, "simplify", &c.simplify);
	SEED(args, "seed", &c.seed);

	if (run_body(simcells_body, &c))
	{
		raise_msg(&c.h);
		goto fail;
	}

	out = PyDict_New();
	if (out == NULL || put(out, "reads.cell", int_vec(c.rc, c.co.ncell)) || put(out, "obs.cell", int_vec(c.oc, c.co.ncell)) || put(out, "opt.cell", int_vec(c.pc, c.co.ncell)) || put(out, "reads.tx", int_vec(c.rt, c.h.fa.n)) || put(out, "obs.tx", int_vec(c.ot, c.h.fa.n)) || put(out, "opt.tx", int_vec(c.pt, c.h.fa.n)))
	{
		Py_CLEAR(out);
	}
fail:
	held_free(&c.h);
	args_free(&A);
	return out;
}

typedef struct
{
	sirat_held h;
	int cycles;
	double eta;
	double a;
	double b;
	uint64_t seed;
	int n;
	double *out;
} pcr_ctx;

static int pcr_body(void *data)
{
	pcr_ctx *c = data;
	sirat_pcr_copies(c->cycles, c->eta, c->a, c->b, c->seed, c->out, c->n);
	return 0;
}

static PyObject *C_pcrCopies(PyObject *self, PyObject *args)
{
	PyObject *cycles, *eta, *a, *b, *seed2, *n;
	PyObject *out = NULL;
	pcr_ctx c;
	(void)self;
	if (!PyArg_ParseTuple(args, "OOOOOO", &cycles, &eta, &a, &b, &seed2, &n))
	{
		return NULL;
	}
	memset(&c, 0, sizeof(c));
	if (as_int(cycles, &c.cycles) || as_real(eta, &c.eta) || as_real(a, &c.a) || as_real(b, &c.b) || get_seed(seed2, &c.seed) || as_int(n, &c.n))
	{
		return NULL;
	}
	{
		npy_intp d = c.n;
		out = PyArray_ZEROS(1, &d, NPY_DOUBLE, 0);
	}
	if (out == NULL)
	{
		return NULL;
	}
	c.out = PyArray_DATA((PyArrayObject *)out);
	if (run_body(pcr_body, &c))
	{
		Py_DECREF(out);
		return raise_msg(&c.h);
	}
	return out;
}

static PyObject *C_bandSum(PyObject *self, PyObject *args)
{
	PyObject *g, *start, *len, *w;
	PyObject *p = NULL;
	const double *rg, *rw;
	const int *is, *il;
	int K;
	sirat_args A;
	(void)self;
	if (!PyArg_ParseTuple(args, "OOOO", &g, &start, &len, &w) || args_init(&A))
	{
		return NULL;
	}
	if (get_real(&A, g, "g", &rg, NULL) || get_int(&A, start, "start", &is, &K) || get_int(&A, len, "len", &il, NULL) || get_real(&A, w, "w", &rw, NULL))
	{
		goto fail;
	}
	{
		npy_intp d = K;
		p = PyArray_ZEROS(1, &d, NPY_DOUBLE, 0);
	}
	if (p != NULL)
	{
		band_sum(rg, is, il, rw, K, PyArray_DATA((PyArrayObject *)p));
	}
fail:
	args_free(&A);
	return p;
}

PyMethodDef sirat_core_methods[] =
{
	{"C_scanFasta", C_scanFasta, METH_VARARGS, "C_scanFasta(file, simplify)"},
	{"C_fastaHeaders", C_fastaHeaders, METH_O, "C_fastaHeaders(file)"},
	{"C_simBulk", C_simBulk, METH_O, "C_simBulk(args)"},
	{"C_atacBuild", C_atacBuild, METH_O, "C_atacBuild(args)"},
	{"C_simATAC", C_simATAC, METH_O, "C_simATAC(args)"},
	{"C_simCells", C_simCells, METH_O, "C_simCells(args)"},
	{"C_pcrCopies", C_pcrCopies, METH_VARARGS, "C_pcrCopies(cycles, eta, a, b, seed2, n)"},
	{"C_bandSum", C_bandSum, METH_VARARGS, "C_bandSum(g, start, len, w)"},
	{NULL, NULL, 0, NULL}
};
