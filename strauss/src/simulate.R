# Strauss process with known radius R = 0.07 on the unit square: exact draws (spatstat rStrauss,
# expand = FALSE) at log beta ~ U(log 40, log 160), log gamma ~ U(log 0.05, 0).
# Splits 0 train (4000), 1 validation (800), 2 test (1000), one seed per split.
#   Rscript simulate.R ../results
# Writes catalogs.txt (id, split, log_beta, log_gamma, n, close-pair count s) and patterns.txt.
suppressPackageStartupMessages(library(spatstat.random))
suppressPackageStartupMessages(library(spatstat.geom))
options(digits = 17)
out <- commandArgs(trailingOnly = TRUE)[[1]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
R <- 0.07
sizes <- c(4000L, 800L, 1000L)
seeds <- c(38101L, 38102L, 38103L)
patterns <- list()
records <- list()
for (split in 0:2) {
  set.seed(seeds[split + 1L])
  for (k in seq_len(sizes[split + 1L])) {
    lb <- runif(1, log(40), log(160))
    lg <- runif(1, log(0.05), 0)
    X <- rStrauss(exp(lb), exp(lg), R, square(1), expand = FALSE)
    id <- length(records) + 1L
    patterns[[id]] <- cbind(id = rep(id, npoints(X)), x = X$x, y = X$y)
    records[[id]] <- c(id = id, split = split, log_beta = lb, log_gamma = lg, n = npoints(X),
                       s = length(closepairs(X, R, twice = FALSE)$i))
  }
}
write.table(do.call(rbind, records), file.path(out, "catalogs.txt"), row.names = FALSE, quote = FALSE)
write.table(do.call(rbind, patterns), file.path(out, "patterns.txt"), row.names = FALSE, quote = FALSE)
cat("Wrote", length(records), "patterns\n")
