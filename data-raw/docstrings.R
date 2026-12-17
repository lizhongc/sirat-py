# Text of the R help pages (../SIRAT-release/man/*.Rd) for the Python docstrings: writes
# data-raw/docstrings.json, read by data-raw/docstrings.py. Run from SIRAT-py/.
man <- "../SIRAT-release/man"
opts <- list(underline_titles = FALSE, code_quote = FALSE, width = 10000, sectionIndent = 0, sectionExdent = 0, itemBullet = "* ", showURLs = FALSE)
txt <- function(x) {
	class(x) <- "Rd"
	out <- capture.output(tools::Rd2txt(x, fragment = TRUE, options = opts))
	paste(trimws(out, "right"), collapse = "\n")
}
tag <- function(x) attr(x, "Rd_tag")
pages <- list()
for (f in list.files(man, "\\.Rd$", full.names = TRUE)) {
	rd <- tools::parse_Rd(f)
	tags <- vapply(rd, tag, "")
	one <- function(t) { k <- which(tags == t); if (length(k)) trimws(txt(rd[[k[1]]])) else NULL }
	args <- list()
	k <- which(tags == "\\arguments")
	if (length(k)) for (it in rd[[k]]) if (identical(tag(it), "\\item")) args[[length(args) + 1L]] <- list(name = trimws(txt(it[[1]])), text = trimws(gsub("\\s*\n\\s*", " ", txt(it[[2]]))))
	secs <- list()
	for (k in which(tags == "\\section")) secs[[length(secs) + 1L]] <- list(title = trimws(txt(rd[[k]][[1]])), text = trimws(txt(rd[[k]][[2]])))
	pages[[basename(f)]] <- list(aliases = unlist(lapply(rd[tags == "\\alias"], function(a) as.character(a[[1]]))), title = one("\\title"), description = one("\\description"), arguments = args, details = one("\\details"), value = one("\\value"), sections = secs, seealso = one("\\seealso"))
}
writeLines(jsonlite::toJSON(pages, auto_unbox = TRUE, pretty = TRUE, null = "null"), "data-raw/docstrings.json")
