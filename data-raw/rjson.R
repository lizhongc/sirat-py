# Typed JSON form of R values (enc), shared by tests/golden/make_golden.R and
# data-raw/export-python.R; decoded in Python by sirat/_rdata.py and compared by tests/golden/golden.py.

vals <- function(v) {
	v <- unclass(v)
	attributes(v) <- NULL
	l <- as.list(v)
	if (is.double(v)) {
		l[is.nan(v)] <- list("NaN")
		l[!is.na(v) & v == Inf] <- list("Inf")
		l[!is.na(v) & v == -Inf] <- list("-Inf")
	}
	l[is.na(v) & !is.nan(v)] <- list(NULL)
	l
}

enc <- function(x) {
	if (is.null(x)) return(list(type = "NULL"))
	if (methods::is(x, "sparseMatrix")) {
		x <- methods::as(methods::as(methods::as(x, "CsparseMatrix"), "generalMatrix"), "dMatrix")
		dn <- lapply(x@Dimnames, function(d) if (is.null(d)) NULL else vals(d))
		return(list(type = "dgCMatrix", dim = vals(x@Dim), i = vals(x@i), p = vals(x@p), x = vals(x@x), dimnames = dn))
	}
	a <- attributes(x)
	out <- list()
	if (is.list(x)) {
		out$type <- "list"
		out$value <- lapply(unname(as.list(x)), enc)
	} else if (is.atomic(x)) {
		out$type <- typeof(x)
		out$value <- vals(x)
	} else stop("cannot encode an object of type ", typeof(x))
	if (!is.null(a$names)) out$names <- vals(a$names)
	if (!is.null(a$dim)) out$dim <- vals(a$dim)
	if (!is.null(a$dimnames)) {
		out$dimnames <- lapply(a$dimnames, function(d) if (is.null(d)) NULL else vals(d))
		if (!is.null(names(a$dimnames))) out$dimnames.names <- vals(names(a$dimnames))
	}
	if (!is.null(a$levels)) out$levels <- vals(a$levels)
	if (!is.null(a$class)) out$class <- vals(a$class)
	if (is.data.frame(x)) {
		rn <- attr(x, "row.names")
		if (!(is.integer(rn) && (length(rn) == 0 || identical(rn, seq_len(nrow(x))) || (length(rn) == 2 && is.na(rn[1]))))) out$row.names <- vals(rn)
	}
	other <- setdiff(names(a), c("names", "dim", "dimnames", "levels", "class", "row.names", "tsp"))
	if (length(other)) out$attributes <- stats::setNames(lapply(a[other], enc), other)
	out
}
