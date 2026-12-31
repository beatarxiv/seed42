# Replay the submitted Seed42 program in base R.
set.seed(23212383, "Mersenne-Twister", "Inversion")
invisible(runif(7))
z <- rnorm(72)
x <- sort(98 + 22.8 * z)
writeLines(sprintf("%.2f", x))

# A different start gives identical draws, even before rounding.
set.seed(-1882410514, "Mersenne-Twister", "Inversion")
stopifnot(identical(z, rnorm(72)))
