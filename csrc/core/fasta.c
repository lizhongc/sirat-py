#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <zlib.h>
#include "SIRAT.h"

static int resize(char **p, size_t n)
{
	char *q = realloc(*p, n);
	if (q == NULL)
	{
		return 1;
	}
	*p = q;
	return 0;
}

int sirat_read_line(void *fp, sirat_line *ln)
{
	int used = 0;
	if (ln->cap < 2)
	{
		if (resize(&ln->buf, 4096))
		{
			return -2;
		}
		ln->cap = 4096;
	}
	ln->buf[0] = 0;
	while (1)
	{
		if (gzgets((gzFile)fp, ln->buf + used, ln->cap - used) == NULL)
		{
			break;
		}
		used += (int)strlen(ln->buf + used);
		if (used > 0 && ln->buf[used - 1] == '\n')
		{
			break;
		}
		if (used < ln->cap - 1)
		{
			break;
		}
		if (resize(&ln->buf, (size_t)ln->cap * 2))
		{
			return -2;
		}
		ln->cap *= 2;
	}
	if (used == 0)
	{
		return -1;
	}
	while (used > 0 && (ln->buf[used - 1] == '\n' || ln->buf[used - 1] == '\r'))
	{
		used--;
	}
	ln->buf[used] = 0;
	return used;
}

static int reserve(sirat_fasta *fa, int need)
{
	int cap = fa->cap;
	char **name;
	char **seq;
	int *len;
	if (need <= cap)
	{
		return 0;
	}
	cap = cap ? cap : 1024;
	while (cap < need)
	{
		cap *= 2;
	}
	name = realloc(fa->name, (size_t)cap * sizeof(char *));
	if (name != NULL)
	{
		fa->name = name;
	}
	seq = realloc(fa->seq, (size_t)cap * sizeof(char *));
	if (seq != NULL)
	{
		fa->seq = seq;
	}
	len = realloc(fa->len, (size_t)cap * sizeof(int));
	if (len != NULL)
	{
		fa->len = len;
	}
	if (name == NULL || seq == NULL || len == NULL)
	{
		return 1;
	}
	fa->cap = cap;
	return 0;
}

static int add_name(sirat_fasta *fa, const char *name, size_t size, char *msg)
{
	if (reserve(fa, fa->n + 1) || (fa->name[fa->n] = calloc(size, 1)) == NULL)
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while reading the FASTA file");
		return 1;
	}
	strcpy(fa->name[fa->n], name);
	fa->seq[fa->n] = NULL;
	fa->len[fa->n] = 0;
	fa->n++;
	return 0;
}

static int cmp_name(const void *a, const void *b)
{
	return strcmp(*(char * const *)a, *(char * const *)b);
}

static int finish(sirat_fasta *fa, int seqlen, char *msg)
{
	int k = fa->n - 1;
	if (seqlen < 1)
	{
		snprintf(msg, SIRAT_MSG_LEN, "the FASTA record '%s' has no sequence", fa->name[k]);
		return 1;
	}
	if (resize(&fa->pend, (size_t)seqlen + 1))
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while reading the FASTA file");
		return 1;
	}
	fa->len[k] = seqlen;
	fa->seq[k] = fa->pend;
	fa->pend = NULL;
	fa->seq[k][seqlen] = 0;
	return 0;
}

static int header_line(char *ln, int len, int simplify)
{
	int k;
	while (len > 1 && (ln[len - 1] == ' ' || ln[len - 1] == '\t'))
	{
		len--;
	}
	ln[len] = 0;
	if (simplify)
	{
		for (k = 1; k < len; k++)
		{
			if (ln[k] == '|' || ln[k] == ' ' || ln[k] == '\t')
			{
				ln[k] = 0;
				return k;
			}
		}
	}
	return len;
}

static int close_input(sirat_fasta *fa)
{
	int z = Z_OK;
	if (fa->fp != NULL)
	{
		z = gzclose((gzFile)fa->fp);
		fa->fp = NULL;
	}
	free(fa->ln.buf);
	fa->ln.buf = NULL;
	fa->ln.cap = 0;
	free(fa->pend);
	fa->pend = NULL;
	return z;
}

static int is_shares(const char *ln)
{
	return strncmp(ln, ">#shares ", 9) == 0;
}

int sirat_fasta_read(const char *path, int simplify, sirat_fasta *fa, char *msg)
{
	char *line;
	int seqlen = 0;
	int seqcap = 0;
	int len;
	int k;
	int bad = 0;
	int open = 0;
	int comment = 0;
	char **sorted;

	memset(fa, 0, sizeof(sirat_fasta));
	fa->fp = gzopen(path, "rb");
	if (fa->fp == NULL)
	{
		snprintf(msg, SIRAT_MSG_LEN, "cannot open the FASTA file '%s'", path);
		return 1;
	}
	while (!bad && (len = sirat_read_line(fa->fp, &fa->ln)) >= 0)
	{
		line = fa->ln.buf;
		if (len == 0)
		{
			continue;
		}
		if (line[0] == '>')
		{
			if (open)
			{
				bad = finish(fa, seqlen, msg);
				seqlen = 0;
				seqcap = 0;
				open = 0;
				if (bad)
				{
					break;
				}
			}
			comment = is_shares(line);
			if (comment)
			{
				continue;
			}
			header_line(line, len, simplify);
			if (line[1] == 0)
			{
				snprintf(msg, SIRAT_MSG_LEN, "every transcript needs a name");
				bad = 1;
				break;
			}
			bad = add_name(fa, line + 1, strlen(line + 1) + 1, msg);
			if (bad)
			{
				break;
			}
			open = 1;
		}
		else
		{
			if (comment)
			{
				continue;
			}
			if (fa->n == 0)
			{
				snprintf(msg, SIRAT_MSG_LEN, "the FASTA file does not start with a '>' header line");
				bad = 1;
				break;
			}
			if (seqlen + len + 1 > seqcap)
			{
				seqcap = 2 * (seqlen + len + 1);
				if (resize(&fa->pend, (size_t)seqcap))
				{
					snprintf(msg, SIRAT_MSG_LEN, "out of memory while reading the FASTA file");
					bad = 1;
					break;
				}
			}
			for (k = 0; k < len; k++)
			{
				int c = toupper((unsigned char)line[k]);
				if (!isalpha(c))
				{
					continue;
				}
				if (c == 'U')
				{
					c = 'T';
				}
				else if (c != 'A' && c != 'C' && c != 'G' && c != 'T')
				{
					c = 'N';
				}
				fa->pend[seqlen++] = (char)c;
			}
		}
	}
	if (!bad && len < -1)
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while reading the FASTA file");
		bad = 1;
	}
	if (!bad)
	{
		int zerr;
		gzerror(fa->fp, &zerr);
		if (zerr != Z_OK)
		{
			snprintf(msg, SIRAT_MSG_LEN, "the FASTA file '%s' is truncated or corrupt", path);
			bad = 1;
		}
	}
	if (!bad && fa->n == 0)
	{
		snprintf(msg, SIRAT_MSG_LEN, "no transcript found in the FASTA file '%s'", path);
		bad = 1;
	}
	if (!bad && open)
	{
		bad = finish(fa, seqlen, msg);
	}
	if (close_input(fa) != Z_OK && !bad)
	{
		snprintf(msg, SIRAT_MSG_LEN, "the FASTA file '%s' is truncated or corrupt", path);
		bad = 1;
	}
	if (!bad)
	{
		sorted = calloc((size_t)fa->n, sizeof(char *));
		if (sorted == NULL)
		{
			snprintf(msg, SIRAT_MSG_LEN, "out of memory while reading the FASTA file");
			sirat_fasta_free(fa);
			return 1;
		}
		for (k = 0; k < fa->n; k++)
		{
			sorted[k] = fa->name[k];
		}
		qsort(sorted, fa->n, sizeof(char *), cmp_name);
		for (k = 1; k < fa->n; k++)
		{
			if (strcmp(sorted[k - 1], sorted[k]) == 0)
			{
				snprintf(msg, SIRAT_MSG_LEN, "duplicate sequence name was found: '%s'", sorted[k]);
				bad = 1;
				break;
			}
		}
		free(sorted);
	}
	if (bad)
	{
		sirat_fasta_free(fa);
	}
	return bad;
}

int sirat_fasta_headers(const char *path, sirat_fasta *fa, char *msg)
{
	char *line;
	int len;
	int k;
	int bad = 0;
	int zerr;

	memset(fa, 0, sizeof(sirat_fasta));
	fa->fp = gzopen(path, "rb");
	if (fa->fp == NULL)
	{
		snprintf(msg, SIRAT_MSG_LEN, "cannot open the FASTA file '%s'", path);
		return 1;
	}
	while ((len = sirat_read_line(fa->fp, &fa->ln)) >= 0)
	{
		line = fa->ln.buf;
		if (len == 0)
		{
			continue;
		}
		if (line[0] == '>')
		{
			len = header_line(line, len, 0);
			bad = add_name(fa, line + 1, (size_t)len, msg);
			if (bad)
			{
				break;
			}
		}
		else if (fa->n == 0)
		{
			snprintf(msg, SIRAT_MSG_LEN, "the FASTA file does not start with a '>' header line");
			bad = 1;
			break;
		}
		else
		{
			for (k = 0; k < len; k++)
			{
				if (isalpha((unsigned char)line[k]))
				{
					fa->len[fa->n - 1]++;
				}
			}
		}
	}
	if (!bad && len < -1)
	{
		snprintf(msg, SIRAT_MSG_LEN, "out of memory while reading the FASTA file");
		bad = 1;
	}
	gzerror(fa->fp, &zerr);
	if (!bad && zerr != Z_OK)
	{
		snprintf(msg, SIRAT_MSG_LEN, "the FASTA file '%s' is truncated or corrupt", path);
		bad = 1;
	}
	if (close_input(fa) != Z_OK && !bad)
	{
		snprintf(msg, SIRAT_MSG_LEN, "the FASTA file '%s' is truncated or corrupt", path);
		bad = 1;
	}
	if (!bad && fa->n == 0)
	{
		snprintf(msg, SIRAT_MSG_LEN, "no header found in the FASTA file '%s'", path);
		bad = 1;
	}
	if (bad)
	{
		sirat_fasta_free(fa);
	}
	return bad;
}

int sirat_fasta_append(sirat_fasta *dst, sirat_fasta *src)
{
	int k;
	if (reserve(dst, dst->n + src->n))
	{
		return 1;
	}
	for (k = 0; k < src->n; k++)
	{
		dst->name[dst->n] = src->name[k];
		dst->seq[dst->n] = src->seq[k];
		dst->len[dst->n] = src->len[k];
		dst->n++;
	}
	free(src->name);
	free(src->seq);
	free(src->len);
	memset(src, 0, sizeof(sirat_fasta));
	return 0;
}

typedef struct
{
	const char *seq;
	int k;
} seq_idx;

static int cmp_seq(const void *a, const void *b)
{
	const seq_idx *x = a;
	const seq_idx *y = b;
	int c = strcmp(x->seq, y->seq);
	if (c != 0)
	{
		return c;
	}
	return x->k - y->k;
}

int sirat_fasta_first(const sirat_fasta *fa, int *first)
{
	seq_idx *sorted = calloc((size_t)(fa->n ? fa->n : 1), sizeof(seq_idx));
	int k;
	if (sorted == NULL)
	{
		return 1;
	}
	for (k = 0; k < fa->n; k++)
	{
		sorted[k].seq = fa->seq[k];
		sorted[k].k = k;
	}
	qsort(sorted, fa->n, sizeof(seq_idx), cmp_seq);
	for (k = 0; k < fa->n; k++)
	{
		if (k > 0 && strcmp(sorted[k - 1].seq, sorted[k].seq) == 0)
		{
			first[sorted[k].k] = first[sorted[k - 1].k];
		}
		else
		{
			first[sorted[k].k] = sorted[k].k;
		}
	}
	free(sorted);
	return 0;
}

void sirat_fasta_free(sirat_fasta *fa)
{
	int k;
	close_input(fa);
	for (k = 0; k < fa->n; k++)
	{
		free(fa->name[k]);
		free(fa->seq[k]);
	}
	free(fa->name);
	free(fa->seq);
	free(fa->len);
	memset(fa, 0, sizeof(sirat_fasta));
}
