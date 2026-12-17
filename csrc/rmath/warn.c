#include <stdarg.h>
#include <stdio.h>
#include "rmathlib.h"

#define NWARN 50

static char warn[NWARN][256];
static int nwarn = 0;

void rmath_warning(const char *fmt, ...)
{
	if (nwarn < NWARN)
	{
		va_list ap;
		va_start(ap, fmt);
		vsnprintf(warn[nwarn], sizeof(warn[0]), fmt, ap);
		va_end(ap);
		nwarn++;
	}
}

int rmath_nwarnings(void)
{
	return nwarn;
}

const char *rmath_warning_text(int k)
{
	return warn[k];
}

void rmath_clear_warnings(void)
{
	nwarn = 0;
}
