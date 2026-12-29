# Both records use the same seasonal cycle.
i <- 0:95
t <- (2*i + 1 - 96) / 96
u <- 2*pi*i / 12
curve <- 340 + 4.8*t + 2.85*sin(u) - 0.7*sin(2*u)

waves <- 0.42*cos(0.73*i + 0.6) +
         0.27*sin(1.91*i - 0.2) -
         0.18*cos(3.17*i + 0.9)

set.seed(137, "Mersenne-Twister", "Inversion")
z <- rnorm(96)
noise <- 0.51 * (z - mean(z))

# First column is waves, second is seeded noise.
cat(sprintf("%.2f %.2f", round(curve + waves, 2),
            round(curve + noise, 2)), sep = "\n")
