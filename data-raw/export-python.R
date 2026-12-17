# Export SIRAT's built-in data (R/sysdata.rda of the R package) for the Python package (decision D4):
# writes sirat/data/sysdata.json.gz in the typed JSON form of data-raw/rjson.R (exact doubles).
# Run from SIRAT-py/:   Rscript data-raw/export-python.R [path to SIRAT-release]
args <- commandArgs(trailingOnly = TRUE)
src <- if (length(args)) args[1] else "../SIRAT-release"
source("data-raw/rjson.R")
e <- new.env()
load(file.path(src, "R", "sysdata.rda"), e)
nm <- c(".qualityProfiles", ".atacPresets", "basalBaseline", "h1975Baseline", "kidneyBaseline", "soleusBaseline")
stopifnot(setequal(ls(e, all.names = TRUE), nm))
x <- enc(mget(nm, envir = e))
con <- gzfile("sirat/data/sysdata.json.gz", "w")
writeLines(jsonlite::toJSON(x, auto_unbox = TRUE, digits = I(17), null = "null", na = "null"), con)
close(con)
cat("sirat/data/sysdata.json.gz:", file.size("sirat/data/sysdata.json.gz"), "bytes\n")
