# Golden cases, R side. Each case is list(seed = <set.seed value or NULL>, fun = function(store)).
# tests/golden/cases.py has the Python twin of each case under the same name.
# Helpers from make_golden.R: data.dir, outputPrefix(), outputMD5(), recordCalls().

cases <- list()
add <- function(name, fun, seed = 1L) cases[[name]] <<- list(seed = seed, fun = fun)

## ---- R's random number generation (D1) -------------------------------------------------------

add("rng_runif", function(store) list(runif(1000), runif(5, -0.0025, 0.0025), runif(3, 2, 2), runif(4, c(0, 10), c(1, 20))), seed = 42L)
add("rng_rnorm", function(store) list(rnorm(2000), rnorm(6, c(0, 10, -5), c(1, 2)), rnorm(3, 1, 0)), seed = 7L)
add("rng_rgamma", function(store) {
	shapes <- c(0.05, 0.5, 0.99, 1, 1.5, 3, 30, 1e4)
	list(rgamma(4000, shapes), rgamma(10, shape = 2, scale = c(0.1, 10)), rgamma(5, shape = 0.3, rate = 4), rgamma(3, shape = 0))
}, seed = 11L)
add("rng_rpois", function(store) list(rpois(4000, c(0, 0.5, 5, 9.9, 10, 10.1, 50, 1e4, 1e7)), rpois(3, 3e9)), seed = 13L)
add("rng_rbinom", function(store) list(rbinom(4000, c(1, 5, 20, 100, 1e4, 1e6), c(0.01, 0.3, 0.5, 0.7, 0.99)), rbinom(4, c(0, 10), c(0, 1)), rbinom(3, 3e9, 0.2)), seed = 17L)
add("rng_rchisq", function(store) rchisq(2000, c(0.5, 1, 5, 100)), seed = 19L)
add("rng_rexp", function(store) list(rexp(2000), rexp(6, c(0.5, 2, 1000))), seed = 23L)
add("rng_sample", function(store) list(sample(10), sample(20, 6), sample(1e6, 5), sample(c("A", "C", "G", "T"), 50, TRUE), sample(c(-2, 2), 30, replace = TRUE), sample(7, 1), sample(100, 100, replace = TRUE), sample(c(3.5, 1.5, 8), 2), sample(65537, 4), sample(2^31 + 5, 3, replace = TRUE)), seed = 29L)
add("rng_stream", function(store) {
	a <- runif(3); b <- rnorm(3); g <- rgamma(3, 2); p <- rpois(3, 4); s <- sample(5); u <- runif(2)
	list(a, b, g, p, s, u)
}, seed = 31L)
add("rng_seeds", function(store) {
	r <- list()
	for (k in c(0L, 1L, -1L, 123456789L, -2147483647L, 2147483647L)) { set.seed(k); r[[length(r) + 1L]] <- runif(3) }
	r
}, seed = NULL)
add("rng_na", function(store) list(rnorm(3, 0, -1), rpois(2, -1), rbinom(2, 5, 2)), seed = 37L)
add("rng_long", function(store) {
	x <- rnorm(1e5)
	list(sum(x > 0), x[c(1L, 5e4L, 1e5L)], runif(1))
}, seed = 41L)

## ---- R's distribution and special functions --------------------------------------------------

grid <- c(-Inf, -50, -3, -1, -0.5, 0, 1e-300, 1e-10, 0.25, 0.5, 1, 2.5, 7, 40, 1e3, Inf, NaN, NA)
add("math_dnorm", function(store) list(dnorm(grid), dnorm(grid, 1, 2), dnorm(grid, log = TRUE), dnorm(c(0, 1), c(0, 1, 2), c(1, 0.5))), seed = NULL)
add("math_pnorm", function(store) list(pnorm(grid), pnorm(grid, 1, 3), pnorm(grid, lower.tail = FALSE), pnorm(grid, log.p = TRUE), pnorm(grid, lower.tail = FALSE, log.p = TRUE)), seed = NULL)
add("math_qnorm", function(store) {
	p <- c(0, 1e-300, 1e-20, 0.001, 0.025, 0.3, 0.5, 0.7, 0.975, 0.999, 1, 1.5, -0.1, NaN)
	list(qnorm(p), qnorm(p, 2, 3), qnorm(p, lower.tail = FALSE), qnorm(log(c(1e-5, 0.5, 0.9)), log.p = TRUE))
}, seed = NULL)
add("math_plogis", function(store) list(plogis(grid), plogis(grid, 2, 0.5), plogis(grid, lower.tail = FALSE), plogis(grid, log.p = TRUE)), seed = NULL)
add("math_dgamma", function(store) {
	x <- c(0, 1e-8, 0.1, 0.5, 1, 2, 10, 100, Inf, -1)
	list(dgamma(x, 2.5, 0.7), dgamma(x, 0.5, scale = 3), dgamma(x, 1), dgamma(x, 30, 2, log = TRUE), dgamma(x, 0), dgamma(1, -1))
}, seed = NULL)
add("math_dpois", function(store) list(dpois(0:20, 4), dpois(c(0, 1, 2.5, 1e6), c(0, 1e6)), dpois(0:5, 2, log = TRUE)), seed = NULL)
add("math_gamma", function(store) {
	x <- c(-2.5, -1, 0, 1e-10, 0.3, 1, 2, 7.5, 50, 1e5, Inf, NaN)
	list(digamma(x), trigamma(x), lgamma(x), psigamma(x, 2), psigamma(c(0.5, 3, 20), c(0, 1, 2, 3)))
}, seed = NULL)

## ---- base arithmetic where NumPy differs (sirat._rbase) --------------------------------------

add("base_math1", function(store) {
	x <- c(seq(-700, 700, length.out = 20001), -1, 0, 1e-320, NaN, NA, Inf, -Inf, 1e-9, -1.4e-8, 1.5e-8, 2e-16, -2.3e-16, 3e-16)
	p <- c(exp(seq(-700, 700, length.out = 20001)), 0, -1, NaN, Inf)
	list(exp(x), log(p), log1p(c(p, -0.5, -1, -2, x)), expm1(x), log2(p), log10(p), log(p, 3), log(p, 10), sqrt(c(0:130, -0, 1e-300, 0.5, 2, -1, NA, Inf)))
}, seed = NULL)
add("base_pow", function(store) {
	x <- c(seq(-12, 12, length.out = 4801), 0.1 * (1:200), 1e10, -1e-10, 0, -0, 1, NaN, NA, Inf, -Inf)
	y <- c(-3, -1.5, -1, 0, 0.5, 1, 2, 3, 4, 7.25, Inf, -Inf, NaN)
	list(x^2, x^3, x^4, x^0.5, x^-1.5, x^7, abs(x)^1.37, outer(x[c(1, 2400, 2401, 4801, 4900, 5005, 5006, 5007, 5009, 5010)], y, "^"), 2^(1:10), (1:5)^2L)
}, seed = NULL)
add("base_sums", function(store) {
	x <- rnorm(1e5) * 1e3 + 1e6
	m <- matrix(rexp(15000) * 10^(rnorm(15000, 0, 3)), 300, 50)
	mna <- m
	mna[sample(15000, 40)] <- NA
	list(sum(x), mean(x), cumsum(x)[c(1, 999, 1e5)], sum(c(x[1:10], NA)), sum(c(x[1:10], NA), na.rm = TRUE), sum(1:100000), mean(1:7), mean(c(1e308, 1e308, -1e308)),
		colSums(m), rowSums(m), colMeans(m), rowMeans(m), colSums(mna), colSums(mna, na.rm = TRUE), rowSums(mna, na.rm = TRUE), colMeans(mna, na.rm = TRUE), rowMeans(mna, na.rm = TRUE), rowMeans(mna))
}, seed = 43L)

## ---- optim and uniroot (D2) --------------------------------------------------------------------

fr <- function(p, a) (a - p[1])^2 + 100 * (p[2] - p[1]^2)^2
add("optim_nm", function(store) {
	o1 <- optim(c(-1.2, 1), fr, a = 1)
	o2 <- optim(c(log(200), log(50)), function(p) sum((exp(p) - c(180, 60))^2), control = list(reltol = 1e-14, maxit = 5000))
	o3 <- optim(c(1, 2, 3), function(p) sum((p - c(0.5, -1, 4))^2) + p[1] * p[2], control = list(maxit = 20))
	o4 <- optim(c(-1.2, 1), fr, a = 2, control = list(parscale = c(2, 0.5), fnscale = 3))
	list(o1, o2, o3, o4)
}, seed = NULL)
add("optim_bfgs", function(store) {
	o1 <- optim(c(-1.2, 1), fr, a = 1, method = "BFGS", control = list(maxit = 1000))
	o2 <- optim(c(-1.2, 1), fr, a = 1, method = "BFGS")
	o3 <- optim(c(0.3, -2, 5), function(p) sum((p - 1:3)^2 * c(1, 10, 100)) + exp(p[1]), method = "BFGS", control = list(ndeps = c(1e-4, 1e-3, 1e-2), parscale = c(1, 2, 3)))
	list(o1, o2, o3)
}, seed = NULL)
add("optim_1d_warning", function(store) optim(3, function(p) (p - 1)^2), seed = NULL)
add("uniroot", function(store) {
	u1 <- uniroot(function(x) cos(x) - x, c(0, 2), tol = 1e-12)
	u2 <- uniroot(function(x, k) x^3 - k, c(-40, 40), k = 7, tol = 1e-12)
	u3 <- uniroot(function(x) exp(x) - 5, c(0, 10))
	u4 <- uniroot(function(x) x - 1, c(1, 3))
	lapply(list(u1, u2, u3, u4), function(u) u[c("root", "f.root", "iter", "estim.prec")])
}, seed = NULL)
add("uniroot_error", function(store) uniroot(function(x) x^2 + 1, c(-1, 1)), seed = NULL)

## ---- the C entry points, called directly ------------------------------------------------------

toy <- file.path(data.dir, "toy.fa")
add("core_scanFasta", function(store) list(.Call(SIRAT:::C_scanFasta, toy, FALSE), .Call(SIRAT:::C_scanFasta, toy, TRUE)), seed = NULL)
add("core_fastaHeaders", function(store) .Call(SIRAT:::C_fastaHeaders, file.path(data.dir, "toy-bg.fa")), seed = NULL)
add("core_scanFasta_missing", function(store) .Call(SIRAT:::C_scanFasta, file.path(data.dir, "no-such-file.fa"), FALSE), seed = NULL)
add("core_bandSum", function(store) .Call(SIRAT:::C_bandSum, seq(0.1, 5, length.out = 50), c(0L, 10L, 30L), c(5L, 12L, 20L), seq_len(37) / 37), seed = NULL)
add("core_pcrCopies", function(store) list(.Call(SIRAT:::C_pcrCopies, 10L, 0.9, 20, 3, c(20261006, 1), 2000L), .Call(SIRAT:::C_pcrCopies, 12L, 0.8, 0, 0, c(5, 7), 50L)), seed = NULL)

## ---- replays: R functions whose .Call arguments test_replay.py passes to sirat._core ----------

toyGenome <- file.path(data.dir, "toy-genome.fa")
add("replay_simBulk_plain", function(store) {
	p <- outputPrefix("bulk")
	r <- recordCalls(simBulk, store)(toy, c(1, 2, 3, 4), p, library.size = 3000, strandedness = 0.5, optical.duplication.rate = 0.05, adapter.dimer.rate = 0.01, read.names = "illumina", truth.in.read.names = TRUE, nthreads = 2)
	list(result = r, md5 = outputMD5(p))
}, seed = 101L)
add("replay_simBulk_umi", function(store) {
	p <- outputPrefix("bulk")
	r <- recordCalls(simBulk, store)(toy, c(4, 1, 2, 3), p, library.size = 3000, duplication.rate = 0.3, umi.length = 8L, umi.location = "R1", pcr.error.rate = 1e-3, molecule.table = TRUE, read.order = "global", background = file.path(data.dir, "toy-bg.fa"), truth.in.read.names = TRUE, nthreads = 3)
	list(result = r, md5 = outputMD5(p))
}, seed = 102L)
add("replay_simCells", function(store) {
	p <- outputPrefix("cells")
	tx <- scanFasta(toy)$TranscriptID
	mol <- matrix(c(3, 0, 5, 1, 2, 7, 0, 4, 1, 1, 6, 2), 3, 4, dimnames = list(c("AAACCCGGGTTTAAAC", "ACGTACGTACGTACGT", "TTTTGGGGCCCCAAAA"), tx))
	r <- recordCalls(simCells, store)(toy, mol, p, library.size = 2000, pcr.error.rate = 1e-3, optical.duplication.rate = 0.02, molecule.table = TRUE, truth.in.read.names = TRUE, nthreads = 2)
	list(result = r, md5 = outputMD5(p))
}, seed = 103L)
add("replay_atac", function(store) {
	regions <- data.frame(chr = c("chr1", "chr1", "chr2"), summit = c(3000L, 12000L, 7000L))
	smp <- recordCalls(atacSampler, store)(toyGenome, regions, n.proposals = 50L, nthreads = 2)
	p <- outputPrefix("atac")
	r <- recordCalls(simATAC, store)(smp, c(5, 1, 2), p, library.size = 3000, mito.fraction = 0.05, duplication.rate = 0.2, truth.in.read.names = TRUE, nthreads = 2)
	list(sampler = smp[c("omega", "ml", "mr", "hasn")], result = r, md5 = outputMD5(p))
}, seed = 104L)

## ---- Phase 3 step 1-3: helpers, count engine, count front ends --------------------------------

S <- asNamespace("SIRAT")
add("utils_checks", function(store) list(S$.checkNumber(3, "x", 1, 10, TRUE), S$.checkNumber(2.5, "x", 0, 1e9), S$.pcrBeta(0.8, 0.1, "sd"), S$.pcrBeta(0.8, 0, "sd"), S$.nonzero(matrix(c(0, 2, 0, 3, 0, 4), 2), "m"), S$.nonzero(Matrix::sparseMatrix(i = c(2, 1, 3), j = c(1, 3, 3), x = c(5, 6, 7), dims = c(3, 3)), "m")), seed = NULL)
add("utils_checkNumber_error", function(store) S$.checkNumber(2.5, "n.proposals", 1, 1e9, TRUE), seed = NULL)
add("utils_pcrBeta_error", function(store) S$.pcrBeta(0.8, 0.5, "pcr.efficiency.sd"), seed = NULL)
add("params_default", function(store) simParams(), seed = NULL)
add("params_custom", function(store) simParams(dist = "PT", trend = "inv-sq", mean = c(-3, -2), var = 0.3, skewness = 1, k = 4, noisy = c(1, 3), unit = "gene", duplication.rate = c(0.2, NA), pcr.cycles = c(10, 12), pcr.efficiency = 0.9), seed = NULL)
add("params_error_arg", function(store) simParams(dist = "x"), seed = NULL)
add("params_error_dup", function(store) simParams(duplication.rate = 1.5), seed = NULL)
add("engine_internals", function(store) {
	p <- simParams(var = 0.2)
	list(S$.trigammaInverse(0.2), S$.trigammaInverse(1e-8), S$.trigammaInverse(1e8), S$.invchisqSkewness(0.3),
		S$.delta(p, 50), S$.delta(simParams(dist = "lognormal", var = 0.5), 20), S$.delta(simParams(dist = "PTIII", var = 0.5), 20),
		S$.delta(simParams(dist = "PTIII", var = 0.5, skewness = -2), 20), S$.delta(simParams(dist = "PTIII", var = 0.5, skewness = 0), 20), S$.delta(simParams(var = 0), 3),
		S$.trendFactor(matrix(c(0.5, 2, 30, 400), 2), "inverse"), S$.trendFactor(matrix(c(0.5, 2, 30, 400), 2), "inv-sq"), S$.trendFactor(matrix(c(0.5, 2, 30, 400), 2), "null"),
		S$.groupExpand(c(b = 2, a = 1), c("a", "b", "a"), 3, "mean"), S$.groupExpand(5, NULL, 4, "mean"),
		S$.pcrSamples(simParams(duplication.rate = c(0.3, NA), pcr.cycles = c(8, 12)), c("x", "y", "x"), 3))
}, seed = 51L)
add("engine_groupExpand_error", function(store) S$.groupExpand(c(1, 2), c("a", "b", "c"), 3, "mean"), seed = NULL)
add("pcr_functions", function(store) list(S$pcrAmplify(c(0, 5, 1e7, 3e7, 100), 0.8, c(3, 12, 12, 2, 0)), S$pcrAmplify(c(2, 3), c(0.5, 0.9), 4), S$pcrMoments(0.8, 12), S$pcrMoments(c(0.5, 0.9), c(0, 10)), S$.duplicationRate(0.3, 0.8, 12), S$.rhoForDuplication(0.3, 0.8, 12), S$.rhoForDuplication(0.01, 0.5, 6)), seed = 53L)
add("variation_functions", function(store) {
	M <- matrix(c(10, 0, 5, 85, 20, 30, 10, 40), 4)
	p <- simParams(trend = "inverse", unit = "gene", var = 0.3, noisy = 2, k = 3)
	phi <- S$.dispersion(M, c(1000, 500, 2000, 800), c(1e6, 2e6), c("a", "b"), c("g1", "g1", "g2", "g3"), p)
	list(S$.perMillion(M), phi, S$.drawTPM(M, phi), S$.dispersion(M, NULL, 1e6, c("u", "u"), NULL, simParams(var = 0.1)))
}, seed = 59L)
add("baseline_gene", function(store) {
	cnt <- matrix(c(0, 1, 1, 2, 3, 0, 7, 12, 1, 1, 2, 40, 0, 0, 5, 1, 1, 3, 9, 2, 2, 4, 1, 100), 12)
	list(S$.goodTuringProportions(cnt), S$baselineQuantiles(cnt, ngrid = 101), S$.baselineProps(NULL, "basal")[c(1, 2, 100, 34544)], S$.baselineProps(500, "kidney"), S$.baselineProps(NULL, c(1, 3, 0, 6)), S$.baselineProps(1000, "H1"))
}, seed = NULL)
add("abundance_models", function(store) {
	x <- c(rpois(300, 3), rpois(100, 40), rep(0, 80), rpois(20, 2000))
	f1 <- S$.abFit("LN2", x)
	f2 <- S$.abFit("Zipf", x)
	list(f1, f2, S$.abPost(f1, x), S$.abShift(f1), S$.abShift(f2), S$.abDraw(f1, 50), S$.abDraw(f2, 20), S$.abNLL(c(0.1, -3, 0.5, 6, 0.4), "LN2", c(0, 1, 2, 1500), c(3, 2, 1, 1)))
}, seed = 61L)
add("simAbundance_basic", function(store) simAbundance(c("b", "a", "b", "c", "a"), ngenes = 300), seed = 71L)
add("simAbundance_batch", function(store) simAbundance(factor(c("x", "y", "x", "y"), levels = c("y", "x")), baseline = "soleus", de = list(prop = 0.2, lfc = 1.5, dist = "uniform"), batch = c(1, 1, 2, 2), be = list(prop = 0.3, lfc = 0.5, dist = "normal"), effects = "reference"), seed = 72L)
add("simAbundance_named", function(store) simAbundance(c("a", "b", "c", "c"), ngenes = 200, baseline = runif(200), de = list(prop = c(c = 0.3, b = 0.1), lfc = c(b = 1, c = 2))), seed = 73L)
add("simAbundance_error", function(store) simAbundance(c("a", "b"), ngenes = 100, de = list(prop = c(0.1, 0.2))), seed = NULL)
add("simCounts_default", function(store) simCounts(simAbundance(c("a", "a", "b", "b"), ngenes = 400), library.size = 1e5), seed = 81L)
add("simCounts_pcr", function(store) {
	ab <- simAbundance(c("a", "a", "b", "b", "b"), ngenes = 300, batch = c(1, 2, 1, 2, 1))
	simCounts(ab, simParams(dist = "PTIII", trend = "inverse", mean = c(-3, -2.5), noisy = 4, k = 5, duplication.rate = c(0.4, NA), pcr.cycles = c(12, 8)), library.size = c(2e5, 1e5, 3e5, 2e5, 1e5))
}, seed = 82L)
add("simCounts_matrix", function(store) {
	a <- matrix(runif(600), 200)
	a <- t(t(a) / colSums(a))
	list(simCounts(a, simParams(dist = "lognormal", trend = "inv-sq", var = 0.2), library.size = 5e4), simCounts(a, simParams(unit = "gene"), library.size = 1e8, group = c("u", "v", "u"), composition = "rescale"))
}, seed = 83L)
add("simCounts_error", function(store) simCounts(matrix(0.5, 2, 2), composition = "fixnull"), seed = NULL)
add("simFrac_basic", function(store) simFrac(simAbundance(c("a", "b", "b"), ngenes = 150), simParams(duplication.rate = 0.2), library.size = 2e4, size = 5), seed = 85L)
add("simPairCounts_basic", function(store) simPairCounts(simAbundance(c("a", "a", "b", "b"), ngenes = 250), ratio = list(prop = 0.2, lfc = 1.2, dist = "normal"), sigma = c(a = 0.2, b = 0.4), tau = 0.5, library.size = 1e5), seed = 87L)

## ---- Phase 3 step 4: transcript baselines, designs, simTPM -------------------------------------

qd <- file.path(data.dir, "quant")
qp <- file.path(data.dir, "quant-plain")
txfa <- file.path(data.dir, "tx.fa")
builtinRDS <- Sys.getenv("SIRAT_BASELINES", "../SIRAT-release/data-raw/baselines")
gtfCache <- function() {
	cache <- tempfile("cache")
	dir.create(cache)
	file.copy(file.path(data.dir, "toy.gtf.gz"), file.path(cache, "gencode.vT1.annotation.gtf.gz"))
	cache
}
tdes <- list(DTE = list(prop = 0.3), DTU = list(prop = 0.2), DTUswap = list(prop = 0.2, lfc = 2), DTEDTU = list(prop = 0.2, lfc = 1.5, dist = "normal"))
add("gencode_fields", function(store) list(S$.headerField(c("a|b|c", "x", NA), 2), S$.readFasta(txfa), S$.parseGTFtable(file.path(data.dir, "toy.gtf.gz")), S$.gencodeURL("mm39", "M39")), seed = NULL)
add("rds_read", function(store) {
	x <- readRDS(file.path(builtinRDS, "GSE227748-Basal-gencodeM38.rds"))
	list(x$source, x$TranscriptID[c(1:5, 100000)], x$GeneID[1:3], x$TranscriptType[1:3], unname(x$NumReads[c(1:3, 100000), ]), x$EffectiveLength[c(1:5, 104555)], length(x$TranscriptID))
}, seed = NULL)
add("baselineTx_observed", function(store) makeBaseline(qd, dist = "observed"), seed = NULL)
add("baselineTx_GT", function(store) makeBaseline(qd, dist = "GT"), seed = NULL)
add("baselineTx_EB", function(store) makeBaseline(qd, dist = "EB"), seed = 91L)
add("baselineTx_LN2", function(store) makeBaseline(qd, dist = "LN2"), seed = 92L)
add("baselineTx_Zipf", function(store) makeBaseline(file.path(qd, "s1", "quant.sf"), dist = "Zipf", set = "protein_coding"), seed = 93L)
add("baselineTx_tx2gene", function(store) makeBaseline(qp, dist = "observed", tx2gene = read.delim(file.path(data.dir, "tx2gene.tsv"))), seed = NULL)
add("baselineTx_fasta", function(store) makeBaseline(qp, dist = "observed", set = "protein_coding", fasta = txfa), seed = NULL)
add("baselineTx_canonical", function(store) makeBaseline(qp, dist = "observed", set = "canonical", assembly = "hg38", release = "T1", cache = gtfCache()), seed = NULL)
add("baselineTx_MANE", function(store) makeBaseline(qd, dist = "GT", set = "MANE", assembly = "hg38", release = "T1", cache = gtfCache()), seed = NULL)
add("baselineTx_nogene_error", function(store) makeBaseline(qp, dist = "observed"), seed = NULL)
add("baselineTx_set_error", function(store) makeBaseline(qd, set = "canonical"), seed = NULL)
add("baselineTx_builtin", function(store) {
	cache <- tempfile("cache")
	dir.create(cache)
	file.copy(file.path(builtinRDS, "GSE227748-Basal-gencodeM38.rds"), cache)
	b <- makeBaseline(dist = "observed", assembly = "mm39", release = "M38", cache = cache)
	list(nrow(b), b[seq(1, nrow(b), by = 997), ], sum(b$Baseline), sum(b$EffectiveLength))
}, seed = NULL)
add("design_make", function(store) list(makeDesign(makeBaseline(qd, dist = "observed"), c("a", "a", "b", "b", "c"), de = tdes), caseNames()), seed = 95L)
add("design_default", function(store) makeDesign(makeBaseline(qd, dist = "observed"), c("y", "x")), seed = 96L)
add("design_register", function(store) {
	registerCase("MyUp", eligible = function(B) sum(B) > 0, effect = function(B, lfc, a) B * 3)
	list(caseNames(), makeDesign(makeBaseline(qd, dist = "observed"), c("a", "b"), de = list(MyUp = list(prop = 0.25, dist = "uniform"))))
}, seed = 97L)
add("design_error_n", function(store) makeDesign(makeBaseline(qd, dist = "observed"), c("a", "b"), de = list(DTU = list(prop = 1), DTEDTU = list(prop = 1))), seed = 98L)
add("simTPM_basic", function(store) {
	s <- simTPM(makeBaseline(qd, dist = "observed"), c("a", "a", "b", "b", "c", "c"), de = tdes, params = simParams(var = 0.2, trend = "inverse"), library.size = 1e6)
	list(s, capture.output(print(s)))
}, seed = 101L)
add("simTPM_design", function(store) {
	b <- makeBaseline(qd, dist = "observed")
	d <- makeDesign(b, c("a", "b"), de = tdes)
	simTPM(b, c("a", "b", "a", "b"), de = d, params = list(dist = "lognormal", unit = "gene"))
}, seed = 102L)
add("simTPM_noefflen", function(store) {
	b <- makeBaseline(qd, dist = "GT")[, c("TranscriptID", "GeneID", "Baseline")]
	simTPM(b, c("u", "v", "v"), de = list(DTE = list(prop = 0.5)), params = simParams(dist = "PTIII", noisy = 2, k = 3), library.size = c(1e6, 2e6, 3e6))
}, seed = 103L)
add("simTPM_error", function(store) simTPM(makeBaseline(qd, dist = "observed"), c("a", "b"), params = simParams(duplication.rate = 0.2)), seed = NULL)
add("baselineTx_EB_big", function(store) makeBaseline(file.path(data.dir, "quant-big"), dist = "EB"), seed = 94L)
add("baselineTx_LN2_big", function(store) makeBaseline(file.path(data.dir, "quant-big"), dist = "LN2", set = "protein_coding"), seed = 95L)
add("baselineTx_Zipf_big", function(store) makeBaseline(file.path(data.dir, "quant-big", "s2"), dist = "Zipf"), seed = 96L)

## ---- Phase 3 step 5: reads of bulk libraries ---------------------------------------------------

add("fraglen_helpers", function(store) list(S$.fragWeights("gamma", 250, 85, 20, 1000), S$.fragWeights("lognormal", 180, 70, 20L, 500L), unname(S$.truncMoments("lognormal", 180, 70, 20, 500)), unname(S$.realisedParams("lognormal", 180, 70, 20L, 500L)), unname(S$.realisedParams("gamma", 300, 105, 50L, 1000L)), S$.complexityForDuplication(0.3, 3000L, 12L, 0.8, 0, 0), S$.complexityForDuplication(0.05, 100000L, 10L, 0.9, 20, 3)), seed = NULL)
add("fraglen_error", function(store) S$.realisedParams("lognormal", 100, 400, 20L, 500L), seed = NULL)
add("fraglen_dup_error", function(store) S$.complexityForDuplication(0.99, 3000L, 12L, 0.8, 0, 0), seed = NULL)
add("adapters_readThrough", function(store) list(S$.readThrough("nextera"), S$.readThrough("truseq", "acgt+ttga"), S$.readThrough("truseq", "ACGT"), S$.readThrough("nextera", "1"), S$.readThrough(list(r1 = "AAA{i7}CC", r2 = "gg{i5}T"), "AC+GT"), S$.readThrough(list(r1 = "AAA{i7}CC", r2 = "GG"))), seed = NULL)
add("adapters_error", function(store) S$.readThrough(list(r1 = "AXA", r2 = "G")), seed = NULL)
add("quality_builtin", function(store) list(lapply(names(S$.qualityProfiles), function(n) capture.output(print(getQualityProfile(n)))), S$.profileForC(getQualityProfile("novaseq6000-100"))), seed = NULL)
add("quality_error", function(store) getQualityProfile("nope"), seed = NULL)
add("quality_counts", function(store) {
	cn <- S$.qualityCounts(c("II#9-I", "#-II", "9999I-", "I-"), c("I9", "--#I", "IIII#", "9#"), probs = c(0.3, 0.6))
	p <- S$.profileFromCounts(cn, "x", "y")
	p$subst1 <- unname(p$subst1)
	p$subst2 <- unname(p$subst2)
	list(cn, p)
}, seed = NULL)
add("quality_estimate", function(store) {
	p <- outputPrefix("q")
	simBulk(toy, c(1, 2, 3, 4), p, library.size = 600, quality.profile = "nextseq500-81", nthreads = 1)
	e <- estimateQualityProfile(paste0(p, "_R1.fastq.gz"), paste0(p, "_R2.fastq.gz"), n = 250, name = "est")
	e$subst1 <- unname(e$subst1)
	e$subst2 <- unname(e$subst2)
	list(e, capture.output(print(e)), S$.getQualityProfile(e)$name)
}, seed = 111L)
add("background_read", function(store) S$.readBackground(file.path(data.dir, "toy-bg.fa"), toy, c(5, 2, 1, 1)), seed = NULL)
add("simBulk_options", function(store) {
	p <- outputPrefix("b")
	r <- simBulk(toy, setNames(c(2, 0, 5, 1), rev(scanFasta(toy)$TranscriptID)), p, library.size = 1500, quality.profile = "novaseq6000-100", strandedness = -1, fragment.length = "medium", fragment.length.family = "gamma", degradation.rate = 0.5, gc.bias = "mild", optical.duplication.rate = 0.02, adapter.dimer.rate = 0.01, adapter = "nextera", read.names = "illumina", illumina.header = list(index = "ACGT+TTGA", lanes = 2L, run = 7), umi.length = 6L, umi.location = "R2", umi.spacer = "T", nthreads = 2)
	list(r, attr(r, "adapter.dimers"), attr(r, "library.complexity"), outputMD5(p))
}, seed = 112L)
add("simBulk_global", function(store) {
	p <- outputPrefix("b")
	r <- simBulk(toy, c(3, 1, 0.5, 2), p, library.size = 2000, simulate.sequencing.error = FALSE, duplication.rate = 0.2, umi.length = 8L, read.order = "global", background = file.path(data.dir, "toy-bg.fa"), gc.bias = c(1:10, 10:0) + 0.5, simplify.transcript.names = TRUE, nthreads = 4)
	list(r, attr(r, "adapter.dimers"), attr(r, "library.complexity"), attr(r, "background"), outputMD5(p))
}, seed = 113L)
add("simBulk_errors", function(store) {
	e <- function(..., ev = c(1, 2, 3, 4)) tryCatch({simBulk(toy, ev, outputPrefix("e"), ...); "ok"}, error = conditionMessage)
	list(e(gc.bias = "x"), e(gc.bias = 1:3), e(duplication.rate = 0.999), e(umi.spacer = "AC"), e(quality.profile = "novaseq-10x"), e(illumina.header = list(foo = 1), read.names = "illumina"), e(illumina.header = list(index = "A-B"), read.names = "illumina"), e(degradation.rate = 100, fragment.length.min = 10000, fragment.length.max = 20000, fragment.length.mean = 15000, fragment.length.sd = 2000), e(fragment.length.sd = 0), e(adapter = "x"), e(ev = c(a = 1, b = 2, c = 3, d = 4)))
}, seed = 114L)
add("simFASTQ_basic", function(store) {
	b <- makeBaseline(qd, dist = "observed")
	s <- simTPM(b, c("a", "a", "b"), de = tdes, library.size = c(800, 1000, 1200))
	d <- tempfile("fq")
	f <- simFASTQ(s, txfa, d, quality.profile = "nextseq500-81", nthreads = 2, optical.duplication.rate = 0.01, duplication.rate = 0.2, umi.length = 6, degradation.rate = 0.2)
	f2 <- simFASTQ(s, txfa, d, quality.profile = "nextseq500-81", nthreads = 2, optical.duplication.rate = 0.01, duplication.rate = 0.2, umi.length = 6, degradation.rate = 0.2)
	list(names(f), unname(basename(f)), identical(f, f2), dirMD5(d))
}, seed = 115L)
add("simFASTQ_background", function(store) {
	h <- strsplit(scanFasta(toy)$TranscriptID, "|", fixed = TRUE)
	b <- data.frame(TranscriptID = sapply(h, `[`, 1), GeneID = sapply(h, `[`, 2), Baseline = c(1, 2, 3, 4))
	s <- simTPM(b, c("x", "y"), de = list(DTE = list(prop = 0.5)), library.size = 1500)
	d <- tempfile("fq")
	f <- simFASTQ(s, toy, d, background = file.path(data.dir, "toy-bg.fa"), read.names = "illumina", umi.length = 5, umi.location = "I1")
	list(names(f), dirMD5(d))
}, seed = 116L)
add("simFASTQ_background_error", function(store) simFASTQ(simTPM(makeBaseline(qd, dist = "observed"), c("x", "y"), library.size = 1500), txfa, tempfile("fq"), background = file.path(data.dir, "toy-bg.fa")), seed = 116L)
add("simFASTQ_error", function(store) simFASTQ(simTPM(makeBaseline(qd, dist = "observed"), c("x", "y")), txfa, tempfile("fq"), library.size = 5, output.prefix = "a"), seed = 117L)
add("backgroundSequences_toy", function(store) {
	cache <- file.path(data.dir, "bg-cache")
	g <- S$.gtfGenes(file.path(cache, "gencode.vT2.annotation.gtf.gz"))
	o <- tempfile(fileext = ".fa.gz")
	backgroundSequences(toyGenome, o, release = "T2", segments = 6L, segment.length = 1500L, cache = cache, intronic = 0.04, intergenic = 1e-4)
	o2 <- tempfile(fileext = ".fa.gz")
	backgroundSequences(toyGenome, o2, release = "T2", gene.types = c("lncRNA", "protein_coding"), segments = 3L, segment.length = 400L, cache = cache)
	list(g, S$.intergenicSegments(g$genes, 6L, 1500L), fileMD5(o), substr(readLines(o), 1, 60), fileMD5(o2))
}, seed = NULL)
add("backgroundSequences_error", function(store) backgroundSequences(toyGenome, tempfile(), intronic = 0.5, intergenic = 0.6), seed = NULL)

## ---- Phase 3 step 6: droplet single-cell libraries ---------------------------------------------

add("moleculesFromCounts_basic", function(store) {
	counts <- matrix(c(0, 3, 1, 2, 0, 0, 5, 1, 0), 3, 3, dimnames = list(c("c1", "c2", "c3"), c("g2", "g1", "g3")))
	t2g <- c(t1 = "g1", t2 = "g1", t3 = "g2", t4 = "g3", t5 = "g3", t6 = "g2")
	m1 <- moleculesFromCounts(counts, t2g)
	m2 <- moleculesFromCounts(Matrix::Matrix(counts, sparse = TRUE), t2g, canonical = c("t2", "t5", "tX", "t6"))
	list(m1, dimnames(m1), m2, dimnames(m2))
}, seed = NULL)
add("moleculesFromCounts_error", function(store) moleculesFromCounts(matrix(1, 1, 2, dimnames = list("c", c("g1", "gZ"))), c(t1 = "g1")), seed = NULL)
dropMol <- outer(1:30, 1:250, function(i, j) ((i * 31 + j * 17) %% 11) %/% 4)
dimnames(dropMol) <- list(sprintf("cell%02d", 1:30), sprintf("tx%03d", 1:250))
add("loadDroplets_basic", function(store) {
	labs <- setNames(rep(c("T", "B", "NK"), 10), rev(rownames(dropMol)))
	d <- loadDroplets(dropMol, cells.loaded = 40, droplets = 300, ambient.fraction = 0.1, barcode.length = 6, labels = labs)
	list(d$molecules, dimnames(d$molecules), d$droplets)
}, seed = 121L)
add("loadDroplets_barcodes", function(store) {
	d <- loadDroplets(Matrix::Matrix(dropMol[, 1:20], sparse = TRUE), cells.loaded = 12, droplets = 50, ambient.fraction = 0, barcodes = c("AAAA", "CCCC", "GGGG", "TTTT", "ACGT"), labels = rep(1:3, 10))
	list(d$molecules, dimnames(d$molecules), d$droplets)
}, seed = 122L)
add("loadDroplets_error", function(store) loadDroplets(dropMol, barcodes = c("AAAA", "CCC")), seed = NULL)
add("simCells_10x", function(store) {
	tx <- scanFasta(toy)$TranscriptID
	cm <- matrix(rpois(5 * 4, 3), 5, 4, dimnames = list(paste0("cell", 1:5), tx))
	d <- loadDroplets(cm, droplets = 20, ambient.fraction = 0.2, barcode.length = 16)
	p <- outputPrefix("cells")
	r <- simCells(toy, d$molecules, p, library.size = 1500, quality.profile = "novaseq-10x-v2", pcr.efficiency.sd = 0.1, optical.duplication.rate = 0.03, read.order = "global", molecule.table = TRUE, truth.in.read.names = TRUE, nthreads = 3)
	list(r, outputMD5(p))
}, seed = 123L)
add("simCells_dropseq", function(store) {
	tx <- scanFasta(toy, TRUE)$TranscriptID
	m <- matrix(c(2, 0, 1, 4, 3, 0, 0, 1), 2, 4, dimnames = list(c("ACGTACGTACGT", "TTTTAAAACCCC"), tx))
	p <- outputPrefix("ds")
	r <- simCells(toy, m, p, library.size = 800, quality.profile = "nextseq-dropseq", simulate.sequencing.error = FALSE, simplify.transcript.names = TRUE, illumina.header = list(instrument = "NB501", lanes = 4L))
	list(r, outputMD5(p))
}, seed = 124L)
add("simCells_errors", function(store) {
	tx <- scanFasta(toy)$TranscriptID
	m <- matrix(1, 1, 4, dimnames = list("ACGTACGTACGTACGT", tx))
	e <- function(mm = m, ...) tryCatch({simCells(toy, mm, outputPrefix("e"), library.size = 100, ...); "ok"}, error = conditionMessage)
	b <- m
	rownames(b) <- "ACGT"
	cz <- m
	colnames(cz)[2] <- "zz"
	z <- m * 0
	d2 <- rbind(m, m)
	list(e(quality.profile = "novaseqx-150"), e(illumina.header = list(index = "ACG")), e(pcr.efficiency.sd = 0.45), e(pcr.efficiency = 0.99), e(b), e(cz), e(z), e(d2), e(unname(m)))
}, seed = 125L)

## ---- Phase 3 step 7: ATAC-seq ----------------------------------------------------------------

atacRegions <- data.frame(chr = c("chr2", "chr1", "chr1", "chr2"), summit = c(3000, 9000, 2500, 11000), id = c("p1", "p2", "p3", "p4"))
add("atac_sampler", function(store) {
	smp <- atacSampler(toyGenome, atacRegions, baseline = c(4, 0, 1, 2.5), tn5.bias = "gm12878", window.width = 400, n.proposals = 40)
	list(unclass(smp), S$.atacClassShares(S$.atacPreset("gm12878", "x")))
}, seed = 131L)
add("atac_options", function(store) {
	smp <- atacSampler(toyGenome, atacRegions, baseline = c(4, 0, 1, 2.5), tn5.bias = "gm12878", window.width = 400, n.proposals = 40)
	p <- outputPrefix("atac")
	r <- simATAC(smp, c(3, NA, 1, 2), p, library.size = 2500, frip = 0.4, gc.bias = "gm12878", intensity.trend = 0.5, optical.duplication.rate = 0.02, adapter.dimer.rate = 0.01, read.names = "illumina", read.order = "global", molecule.table = TRUE, pcr.efficiency.sd = 0.1, nthreads = 3)
	list(r, attr(r, "library.complexity"), attr(r, "background"), attr(r, "chrM"), attr(r, "adapter.dimers"), attr(r, "pi.sig"), outputMD5(p))
}, seed = 132L)
add("atac_noerror", function(store) {
	smp <- atacSampler(toyGenome, atacRegions[1:2, c("chr", "summit")], n.proposals = 30)
	p <- outputPrefix("atac")
	r <- simATAC(smp, c(1, 1), p, library.size = 1200, frip = 0.2, simulate.sequencing.error = FALSE)
	list(r, attr(r, "background"), attr(r, "pi.sig"), outputMD5(p))
}, seed = 133L)
add("atac_errors", function(store) {
	e <- function(expr) tryCatch({expr; "ok"}, error = conditionMessage)
	smp <- atacSampler(toyGenome, atacRegions, n.proposals = 20)
	list(e(atacSampler(toyGenome, data.frame(chr = c("chr1", "chr1"), summit = c(5000, 5100)))), e(atacSampler(toyGenome, data.frame(chr = "chrM", summit = 10))), e(atacSampler(toyGenome, data.frame(chr = "chr1", summit = 10, id = "a b"))), e(atacSampler(toyGenome, atacRegions, window.width = 301)), e(atacSampler(toyGenome, atacRegions, fragment.classes = "x")), e(simATAC(smp, c(1, 1, 1, 1), outputPrefix("e"), frip = 0.99)), e(simATAC(smp, c(1, 1, 1, 1), outputPrefix("e"), intensity.trend = 1)), e(simATAC(smp, c(0, 0, 0, 0), outputPrefix("e"))), e(simATAC(smp, 1:3, outputPrefix("e"))), e(simATAC(smp, c(1, 1, 1, 1), outputPrefix("e"), quality.profile = "novaseqx-150")))
}, seed = 134L)
writeGenome <- function(seqs) {
	f <- paste0(outputPrefix("genome"), ".fa")
	writeLines(as.vector(rbind(paste0(">", names(seqs)), seqs)), f)
	f
}
add("review_failed_write", function(store) {
	p <- outputPrefix("w")
	writeLines("old R1", paste0(p, "_R1.fastq.gz"))
	dir.create(paste0(p, "_R2.fastq.gz"))
	e <- tryCatch({simBulk(toy, c(1, 1, 1, 1), p, library.size = 100); "ok"}, error = function(e) "error")
	q <- outputPrefix("w")
	simBulk(toy, c(1, 1, 1, 1), q, library.size = 100)
	writeLines("old R1", paste0(q, "_R1.fastq.gz"))
	simBulk(toy, c(1, 1, 1, 1), q, library.size = 100)
	list(e, readLines(paste0(p, "_R1.fastq.gz")), length(list.files(dirname(p), "\\.part$")), outputMD5(q))
}, seed = 201L)
add("review_dimer_umi", function(store) {
	p <- outputPrefix("d")
	r <- simBulk(toy, c(1, 1, 1, 1), p, library.size = 2000, umi.length = 8L, optical.duplication.rate = 0.3, adapter.dimer.rate = 0.3, pcr.error.rate = 0.01, duplication.rate = 0.3, truth.in.read.names = TRUE, nthreads = 2)
	list(r, attr(r, "adapter.dimers"), outputMD5(p))
}, seed = 202L)
add("review_barcodes_error", function(store) loadDroplets(matrix(1L, 300, 2, dimnames = list(paste0("c", 1:300), c("t1", "t2"))), droplets = 62500, ambient.fraction = 0, barcode.length = 4), seed = 203L)
add("review_design", function(store) {
	e <- function(expr) tryCatch({expr; "ok"}, error = conditionMessage)
	b2 <- data.frame(TranscriptID = c("t1", "t2"), GeneID = "g", Baseline = c(2, 1))
	row <- function(case, lfc, isoform) data.frame(GeneID = "g", level = "B", case = case, lfc = lfc, isoform = isoform)
	rf <- simTPM(b2, c("A", "B"), de = row("DTE", factor("-2"), NA))
	sw <- data.frame(GeneID = "g", level = c("B", "C"), case = c("DTEDTU", "DTUswap"), lfc = c(2, NA), isoform = c("t1", "t1;t2"))
	list(rf$lfcVsFirst, e(simTPM(b2, c("A", "B"), de = row("DTU", 1, "t1;t2"))), e(simTPM(b2, c("A", "B"), de = row("DTEDTU", 1, "t1;t2"))), e(simTPM(b2, c("A", "B"), de = row("DTUswap", NA, "t1;t1"))), e(simTPM(b2, c("A", "B"), de = row("DTE", 0, NA))), e(simTPM(b2, c("A", "B", "C"), de = sw)))
}, seed = 204L)
add("review_atac_short_chrM", function(store) {
	fa <- writeGenome(c(chr1 = strrep("ACGTTGCA", 2500), chrM = "ACGTACGTACGTACGTACGTA"))
	sp <- atacSampler(fa, data.frame(chr = "chr1", summit = 10000), n.proposals = 20)
	e <- tryCatch({simATAC(sp, 1, outputPrefix("m"), library.size = 100, mito.fraction = 0.1); "ok"}, error = conditionMessage)
	r <- simATAC(sp, 1, outputPrefix("m"), library.size = 100)
	list(e, r, attr(r, "chrM"))
}, seed = 205L)
add("review_atac_gc", function(store) {
	fa <- writeGenome(c(chr1 = strrep("G", 10000), chr2 = strrep("A", 10000)))
	sp <- atacSampler(fa, data.frame(chr = "chr1", summit = c(2500, 7500)), n.proposals = 50)
	gc <- c(rep(1, 20), 100)
	e <- tryCatch({simATAC(sp, c(1, 1), outputPrefix("g"), library.size = 100, frip = 0.1, gc.bias = gc); "ok"}, error = conditionMessage)
	p <- outputPrefix("g")
	r <- simATAC(sp, c(1, 1), p, library.size = 3000, frip = 0.2, gc.bias = gc, truth.in.read.names = TRUE)
	list(sp$bg, sp$rho, e, r, attr(r, "pi.sig"), outputMD5(p))
}, seed = 206L)
add("rerun_design_redraw", function(store) {
	bt <- data.frame(TranscriptID = paste0("t", 1:400), GeneID = rep(paste0("g", 1:200), each = 2), Baseline = rep(c(2, 1), 200))
	r <- simTPM(bt, c("A", "B", "C"), de = list(DTEDTU = list(prop = 0.3, lfc = 2), DTUswap = list(prop = 0.3)), library.size = 1e6)
	b3 <- data.frame(TranscriptID = c("t1", "t2", "u1"), GeneID = c("g", "g", "h"), Baseline = c(2, 1, 1))
	df <- data.frame(GeneID = factor(c("g", "h")), level = factor("B"), case = factor(c("DTU", "DTE")), lfc = c(1, -1), isoform = factor(c("t1", NA)))
	list(r$design, r$tpm, simTPM(b3, c("A", "B"), de = df)$design)
}, seed = 207L)
add("rerun_simFASTQ_publish", function(store) {
	h <- strsplit(scanFasta(toy)$TranscriptID, "|", fixed = TRUE)
	b <- data.frame(TranscriptID = sapply(h, `[`, 1), GeneID = sapply(h, `[`, 2), Baseline = c(1, 2, 3, 4))
	s <- simTPM(b, c("x", "y"), de = list(), library.size = 500)
	d <- tempfile("fq")
	simFASTQ(s, toy, d, duplication.rate = 0.3, umi.length = 6)
	writeLines("mine", file.path(d, "notes.txt"))
	before <- dirMD5(d)
	sx <- s
	sx$library.size[2] <- NA
	failed <- tryCatch({simFASTQ(sx, toy, d); FALSE}, error = function(e) TRUE)
	same <- identical(dirMD5(d), before)
	s$library.size[] <- 400
	f <- simFASTQ(s, toy, d)
	list(failed, same, unname(basename(f)), list.files(d, all.files = TRUE, no.. = TRUE), dirMD5(d))
}, seed = 208L)
