# Golden outputs from the R package, for the Python port's tests.
#
# Run from SIRAT-py/:   Rscript tests/golden/make_golden.R [case-name-pattern]
# The R package is loaded from SIRAT_R_LIB (default ../Methods/SIRAT-release-lib, an install of
# ../SIRAT-release). Every case of tests/golden/cases.R is run after set.seed(seed); its value,
# warnings and error are written to tests/golden/expected/<case>.json in a typed form that keeps
# R's types, NA/NaN, names, dim, dimnames, factor levels, data frames and sparse matrices.
# Cases named "replay_*" also write the arguments of the .Call they make, for test_replay.py.

lib <- Sys.getenv("SIRAT_R_LIB", "../Methods/SIRAT-release-lib")
library(SIRAT, lib.loc = lib)
stopifnot(requireNamespace("jsonlite", quietly = TRUE))
golden.dir <- "tests/golden"
data.dir <- file.path(golden.dir, "data")

source("data-raw/rjson.R")

# md5 of the decompressed content of the output files <prefix>_*, by suffix
outputMD5 <- function(prefix) {
	f <- sort(list.files(dirname(prefix), paste0("^", basename(prefix), "_"), full.names = TRUE))
	m <- vapply(f, function(p) {
		con <- gzfile(p, "rb")
		on.exit(close(con))
		raw <- readBin(con, "raw", n = 2^31 - 1)
		tmp <- tempfile()
		writeBin(raw, tmp)
		unname(tools::md5sum(tmp))
	}, "")
	stats::setNames(unname(m), sub(paste0("^", basename(prefix), "_"), "", basename(f)))
}

# md5 of the decompressed content of one file (gzip or plain), and of every file in a directory
fileMD5 <- function(p) {
	con <- gzfile(p, "rb")
	on.exit(close(con))
	raw <- readBin(con, "raw", n = 2^31 - 1)
	tmp <- tempfile()
	writeBin(raw, tmp)
	unname(tools::md5sum(tmp))
}
dirMD5 <- function(d) {
	f <- sort(list.files(d))
	stats::setNames(vapply(file.path(d, f), fileMD5, ""), f)
}

outputPrefix <- function(name) {
	d <- tempfile("golden")
	dir.create(d)
	file.path(d, name)
}

# .Call recorder for replay cases: f is a function of the SIRAT namespace
recordCalls <- function(f, store) {
	e <- new.env(parent = asNamespace("SIRAT"))
	e$.Call <- function(.NAME, ...) {
		args <- list(...)
		res <- base::.Call(.NAME, ...)
		store$calls[[length(store$calls) + 1L]] <- list(name = .NAME$name, args = args, result = enc(res))
		res
	}
	environment(f) <- e
	f
}

source(file.path(golden.dir, "cases.R"))

args <- commandArgs(trailingOnly = TRUE)
pattern <- if (length(args)) args[1] else "."
todo <- grep(pattern, names(cases), value = TRUE)
for (name in todo) {
	case <- cases[[name]]
	warn <- character(0)
	err <- NULL
	value <- NULL
	store <- new.env()
	store$calls <- list()
	if (!is.null(case$seed)) set.seed(case$seed)
	value <- tryCatch(withCallingHandlers(case$fun(store), warning = function(w) {
		warn <<- c(warn, conditionMessage(w))
		invokeRestart("muffleWarning")
	}), error = function(e) {
		err <<- conditionMessage(e)
		NULL
	})
	rec <- list(case = name, seed = if (is.null(case$seed)) NULL else case$seed, value = enc(value), warnings = as.list(warn), error = err)
	if (length(store$calls)) rec$calls <- store$calls
	js <- jsonlite::toJSON(rec, auto_unbox = TRUE, digits = I(17), null = "null", na = "null")
	writeLines(js, file.path(golden.dir, "expected", paste0(name, ".json")))
	cat(sprintf("%-40s %s\n", name, if (is.null(err)) paste(length(warn), "warning(s)") else paste("error:", err)))
}
