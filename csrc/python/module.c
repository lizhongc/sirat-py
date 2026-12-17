#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL SIRAT_ARRAY_API
#include <numpy/arrayobject.h>
#include "rmathlib.h"

extern PyMethodDef sirat_core_methods[];
extern PyMethodDef sirat_rmath_methods[];

static struct PyModuleDef moddef = {PyModuleDef_HEAD_INIT, .m_name = "_core", .m_doc = "SIRAT C core and R's random number generation", .m_size = -1};

static int add_methods(PyObject *m, PyMethodDef *defs)
{
	for (; defs->ml_name != NULL; defs++)
	{
		PyObject *f = PyCFunction_NewEx(defs, NULL, PyModule_GetNameObject(m));
		if (f == NULL || PyModule_AddObject(m, defs->ml_name, f))
		{
			Py_XDECREF(f);
			return 1;
		}
	}
	return 0;
}

PyMODINIT_FUNC PyInit__core(void)
{
	PyObject *m;
	import_array();
	m = PyModule_Create(&moddef);
	if (m == NULL)
	{
		return NULL;
	}
	if (add_methods(m, sirat_core_methods) || add_methods(m, sirat_rmath_methods))
	{
		Py_DECREF(m);
		return NULL;
	}
	rmath_time_seed();
	return m;
}
