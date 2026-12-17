# Test fixtures for the transcript-level golden cases (run from SIRAT-py/):
#   tx.fa (60 transcripts of 20 genes, GENCODE-style headers), quant/s1|s2/quant.sf (salmon),
#   quant-plain/quant.sf (Name without the header fields), tx2gene.tsv, toy.gtf.gz
set.seed(2026)
d <- "tests/golden/data"
ng <- 20
ntx <- rep(c(1, 2, 3, 4, 5), 4)[seq_len(ng)]
gene <- rep(sprintf("ENSG%011d.%d", seq_len(ng), 1 + seq_len(ng) %% 3), ntx)
tx <- sprintf("ENST%011d.%d", seq_along(gene), 1 + seq_along(gene) %% 2)
type <- ifelse(seq_along(gene) %% 4 == 0, "lncRNA", "protein_coding")
len <- sample(300:1500, length(tx), replace = TRUE)
hdr <- paste(tx, gene, "OTTHUMG", "OTTHUMT", paste0("TX-", seq_along(tx)), paste0("GENE", match(gene, unique(gene))), len, type, "", sep = "|")
seqs <- vapply(len, function(n) paste(sample(c("A", "C", "G", "T"), n, replace = TRUE), collapse = ""), "")
writeLines(paste0(">", hdr, "\n", gsub("(.{60})", "\\1\n", seqs)), file.path(d, "tx.fa"))
for (s in c("s1", "s2")) {
	dir.create(file.path(d, "quant", s), recursive = TRUE, showWarnings = FALSE)
	reads <- round(rexp(length(tx), 1 / 200) * rbinom(length(tx), 1, 0.8), 3)
	reads[c(5, 6)] <- 0
	q <- data.frame(Name = hdr, Length = len, EffectiveLength = round(pmax(len - 180 + rnorm(length(tx), 0, 5), 10), 3), TPM = 0, NumReads = reads)
	write.table(q, file.path(d, "quant", s, "quant.sf"), sep = "\t", quote = FALSE, row.names = FALSE)
}
dir.create(file.path(d, "quant-plain"), showWarnings = FALSE)
q <- read.delim(file.path(d, "quant", "s1", "quant.sf"))
q$Name <- tx
write.table(q, file.path(d, "quant-plain", "quant.sf"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(tx = tx, gene = gene), file.path(d, "tx2gene.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
canon <- !duplicated(gene)
gtf <- c("##description: toy", paste0("chr1\tHAVANA\tgene\t1\t100\t.\t+\t.\tgene_id \"", unique(gene), "\";"),
	paste0("chr1\tHAVANA\ttranscript\t1\t100\t.\t+\t.\tgene_id \"", gene, "\"; transcript_id \"", tx, "\"; transcript_type \"", type, "\";",
		ifelse(canon, " tag \"Ensembl_canonical\";", ""), ifelse(canon & seq_along(tx) %% 3 != 0, " tag \"MANE_Select\";", "")))
con <- gzfile(file.path(d, "toy.gtf.gz"), "w"); writeLines(gtf[-length(gtf)], con); close(con)
# quant-big/s1|s2/quant.sf: the first 3000 transcripts of the built-in M38 baseline (2 samples)
x <- readRDS(file.path(Sys.getenv("SIRAT_BASELINES", "../SIRAT-release/data-raw/baselines"), "GSE227748-Basal-gencodeM38.rds"))
k <- 1:3000
for (j in 1:2) {
	dir.create(file.path(d, "quant-big", paste0("s", j)), recursive = TRUE, showWarnings = FALSE)
	q <- data.frame(Name = paste(x$TranscriptID[k], x$GeneID[k], "-", "-", "-", "-", round(x$EffectiveLength[k]), x$TranscriptType[k], "", sep = "|"), Length = round(x$EffectiveLength[k]) + 200, EffectiveLength = x$EffectiveLength[k], TPM = 0, NumReads = x$NumReads[k, j])
	write.table(q, file.path(d, "quant-big", paste0("s", j), "quant.sf"), sep = "\t", quote = FALSE, row.names = FALSE)
}
# bg-cache/: a GENCODE-style GTF (release "T2", genes on toy-genome.fa) and a short rDNA FASTA, as
# backgroundSequences(cache = ) finds them, so that no file is downloaded
dir.create(file.path(d, "bg-cache"), showWarnings = FALSE)
gg <- data.frame(chr = c("chr1", "chr1", "chr1", "chr2", "chr2", "chrM"), start = c(100, 1200, 8000, 500, 10000, 10), end = c(1500, 3000, 9000, 2500, 12000, 900), strand = c("+", "-", "+", "-", "+", "+"), id = paste0("ENSG0000000", 1:6, ".1"), name = paste0("G", 1:6), type = c("protein_coding", "protein_coding", "lncRNA", "protein_coding", "protein_coding", "protein_coding"))
gl <- paste0(gg$chr, "\tHAVANA\tgene\t", gg$start, "\t", gg$end, "\t.\t", gg$strand, "\t.\tgene_id \"", gg$id, "\"; gene_type \"", gg$type, "\"; gene_name \"", gg$name, "\";")
tl <- unlist(lapply(seq_len(nrow(gg)), function(i) if (i == 5L) character(0) else paste0(gg$chr[i], "\tHAVANA\ttranscript\t", gg$start[i], "\t", gg$end[i], "\t.\t", gg$strand[i], "\t.\tgene_id \"", gg$id[i], "\"; transcript_id \"ENST0000000", i, c(".1", "7.2")[seq_len(1L + (i == 1L))], "\";")))
con <- gzfile(file.path(d, "bg-cache", "gencode.vT2.annotation.gtf.gz"), "w"); writeLines(c("##description: toy", gl, tl), con); close(con)
writeLines(c(">U13369.1 toy rDNA", "acgtacgtggccaattgg", "TTTTGGGGCCCCAAAA"), file.path(d, "bg-cache", "U13369.1_1-13314.fa"))
