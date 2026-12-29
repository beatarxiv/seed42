# Month 0 is January 1959.
# Fit uses January 1959 to December 1991.
i <- 0:467
t <- (2*i + 1 - 468) / 468
u <- 2*pi*i / 12
trend <- 335.1733 + 26.7099*t + 6.9758*t^2
season <- 2.7238*sin(u) - 0.4165*cos(u) -
          0.6492*sin(2*u) + 0.3803*cos(2*u)

set.seed(271, "Mersenne-Twister", "Inversion")
z <- rnorm(468)
noise <- 0.45 * (z - mean(z))
imitation <- round(trend + season + noise, 2)
cat(sprintf("%.2f", imitation), sep = "\n")
