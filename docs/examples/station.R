# Repeat the station check at every December with at least
# two years to fit the curve and six years left to check it.
y <- as.numeric(datasets::co2)
n <- length(y)
i <- 0:(n - 1)
t <- (2*i + 1 - n) / n
u <- 2*pi*i / 12
x <- cbind(1, t, t^2, sin(u), cos(u), sin(2*u), cos(2*u))

cat("through,high,exact,low\n")
for (year in 1960:1991) {
    end <- 12 * (year - 1958)
    fit <- lm.fit(x[1:end, ], y[1:end])
    b <- round(fit$coefficients, 4)
    check <- end + 1:72
    prediction <- round(x[check, ] %*% b, 2)
    error <- prediction - y[check]
    cat(sprintf("%d,%d,%d,%d\n", year, sum(error > 0),
                sum(error == 0), sum(error < 0)))
}
