# Strauss (s = Inf) and Geyer saturation (s = 2) patterns on the unit square, R = 0.07, written as
# catalogs.txt (id, split, log_beta, log_gamma, n, sum_i N_i, sum_i min(N_i, 2)) and patterns.txt.
#
#   Rscript simulate.R ../results fixed strauss    2,000 train + 1,000 test patterns with n = 200
#   Rscript simulate.R ../results fixed geyer
#   Rscript simulate.R ../results pilot strauss    128 prior patterns for the standardization and
#   Rscript simulate.R ../results pilot geyer      bandwidth of the event map
#
# Densities in the Geyer parametrization, f(X) propto beta^n gamma^(sum_i min(N_i, s)), N_i the
# number of other events within R of event i (for s = Inf this is gamma^(2 x pair count), so the
# Strauss draws use gamma^2). Each pattern has its own R seed, so results do not depend on CORES.
#   fixed   shift-only Metropolis-Hastings (rmh, p = 1, 5e5 iterations) from n uniform points, so
#           n = 200 throughout and beta drops out; log gamma ~ U(0, log 1.6) (Geyer) or
#           U(log 0.2, 0) (Strauss)
#   pilot   variable n, log beta ~ U(log 40, log 160); Geyer: birth-death-shift Metropolis-Hastings
#           (p = 0.5, 5e5 iterations, log gamma ~ U(0, log 1.6)); Strauss: exact rStrauss
#           (log gamma ~ U(log 0.2, 0)). Pattern ids 5801-5928, seeds as in the original bank.
suppressPackageStartupMessages(library(spatstat.random))
suppressPackageStartupMessages(library(spatstat.geom))
suppressPackageStartupMessages(library(parallel))
options(digits = 17)
args <- commandArgs(trailingOnly = TRUE)
out <- file.path(args[[1]], paste0(args[[2]], "_", args[[3]]))
kind <- args[[2]]; setting <- args[[3]]
stopifnot(kind %in% c("fixed", "pilot"), setting %in% c("strauss", "geyer"))
CORES <- as.integer(Sys.getenv("CORES", "4"))
R <- 0.07; SAT <- 2; N_FIXED <- 200L; NREP <- 5e5
LOG_GAMMA <- if (setting == "geyer") c(0, log(1.6)) else c(log(0.2), 0)
dir.create(out, recursive = TRUE, showWarnings = FALSE)

neighbours <- function(X) {
  if (npoints(X) < 2) return(integer(npoints(X)))
  tabulate(closepairs(X, R, twice = TRUE)$i, nbins = npoints(X))
}

fixed <- function(id) {
  set.seed((if (setting == "geyer") 43000000L else 44000000L) + id)
  lg <- runif(1, LOG_GAMMA[1], LOG_GAMMA[2])
  model <- if (setting == "geyer")
    rmhmodel(cif = "geyer", par = list(beta = N_FIXED, gamma = exp(lg), r = R, sat = SAT), w = square(1)) else
    rmhmodel(cif = "strauss", par = list(beta = N_FIXED, gamma = exp(2 * lg), r = R), w = square(1))
  X <- rmh(model, start = rmhstart(n.start = N_FIXED),
           control = rmhcontrol(nrep = NREP, expand = 1, periodic = FALSE, p = 1), verbose = FALSE)
  stopifnot(npoints(X) == N_FIXED)
  list(split = if (id <= 2000L) 0L else 2L, lb = NA, lg = lg, X = X)
}

pilot <- function(id) {
  set.seed((if (setting == "geyer") 41000000L else 42000000L) + id)
  lb <- runif(1, log(40), log(160)); lg <- runif(1, LOG_GAMMA[1], LOG_GAMMA[2])
  X <- if (setting == "geyer") {
    n_start <- max(1L, rpois(1, exp(lb)))
    rmh(rmhmodel(cif = "geyer", par = list(beta = exp(lb), gamma = exp(lg), r = R, sat = SAT), w = square(1)),
        start = rmhstart(n.start = n_start),
        control = rmhcontrol(nrep = NREP, expand = 1, periodic = FALSE, p = 0.5), verbose = FALSE)
  } else rStrauss(exp(lb), exp(2 * lg), R, square(1), expand = FALSE)
  list(split = 5L, lb = lb, lg = lg, X = X)
}

ids <- if (kind == "fixed") 1:3000 else 5801:5928
started <- proc.time()[[3]]
res <- mclapply(ids, function(id) {
  r <- (if (kind == "fixed") fixed else pilot)(id)
  t <- neighbours(r$X)
  list(row = c(id = id, split = r$split, log_beta = r$lb, log_gamma = r$lg, n = npoints(r$X),
               pairs2 = sum(t), capped = sum(pmin(t, SAT))),
       xy = cbind(id = rep(id, npoints(r$X)), x = r$X$x, y = r$X$y))
}, mc.cores = CORES, mc.preschedule = FALSE)
stopifnot(all(sapply(res, is.list)))
write.table(do.call(rbind, lapply(res, `[[`, "row")), file.path(out, "catalogs.txt"), row.names = FALSE, quote = FALSE)
write.table(do.call(rbind, lapply(res, `[[`, "xy")), file.path(out, "patterns.txt"), row.names = FALSE, quote = FALSE)
cat("Wrote", length(res), kind, setting, "patterns;", round(proc.time()[[3]] - started), "s\n")
