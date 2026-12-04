# Chapter 11 — every model in the notes is fitted, forecast and checked.
# Long series are cut to short windows so the file runs in a couple of minutes.
context("Chapter 11: Advanced forecasting methods")
suppressPackageStartupMessages(library(vars))

cw <- subset(calls, start = length(calls) - 12 * 169 + 1)      # last 12 working days (msts kept)

test_that("Fourier terms for multiple seasonal periods drop duplicated frequencies", {
  expect_equal(ncol(fourier(calls, K = c(10, 10))), 36)
  expect_equal(ncol(fourier(elecdemand, K = c(10, 10, 0))), 38)
})

test_that("MSTL decomposition and STL + ETS forecasts", {
  dec <- mstl(cw)
  expect_true(all(c("Trend", "Seasonal169", "Seasonal845", "Remainder") %in% colnames(dec)))
  expect_valid_forecast(stlf(cw, h = 169), 169)
})

test_that("dynamic harmonic regression with multiple seasonal periods", {
  fit <- Arima(cw, order = c(1, 1, 1), lambda = 0, xreg = fourier(cw, K = c(5, 5)))
  fc <- forecast(fit, xreg = fourier(cw, K = c(5, 5), h = 169))
  expect_valid_forecast(fc, 169)
  expect_true(all(fc$mean > 0))
})

test_that("dynamic harmonic regression with temperature covariates", {
  n <- nrow(elecdemand); idx <- (n - 3 * 336 + 1):n
  dem <- as.numeric(elecdemand[idx, "Demand"]); tmp <- as.numeric(elecdemand[idx, "Temperature"])
  tr <- 1:(length(idx) - 96); te <- (length(idx) - 95):length(idx)
  dm <- msts(dem[tr], seasonal.periods = c(48, 336))
  X  <- cbind(fourier(dm, K = c(5, 5)), heating = tmp[tr], cooling = pmax(tmp[tr], 18))
  Xf <- cbind(fourier(dm, K = c(5, 5), h = 96), heating = tmp[te], cooling = pmax(tmp[te], 18))
  fit <- Arima(dm, order = c(2, 1, 1), xreg = X)
  expect_valid_forecast(forecast(fit, xreg = Xf), 96)
})

test_that("TBATS fits and forecasts", {
  fit <- tbats(a10)
  expect_s3_class(fit, "bats")
  expect_valid_forecast(forecast(fit, h = 24), 24)
})

test_that("VAR: lag selection, serial correlation tests and forecasts (uschange)", {
  sel <- VARselect(uschange[, 1:2], lag.max = 8, type = "const")$selection
  expect_equal(unname(sel), c(5, 1, 1, 5))
  p <- sapply(1:3, function(k) serial.test(VAR(uschange[, 1:2], p = k, type = "const"),
                                           lags.pt = 10, type = "PT.asymptotic")$serial$p.value)
  expect_lt(p[2], 0.05); expect_gt(p[3], 0.05)               # VAR(3) passes, VAR(2) fails
  fc <- forecast(VAR(uschange[, 1:2], p = 3, type = "const"), h = 8)
  expect_valid_forecast(fc$forecast$Consumption, 8)
  expect_valid_forecast(fc$forecast$Income, 8)
})

test_that("NNAR: NNAR(10,6) for sunspots, simulation and simulated intervals", {
  set.seed(1)
  fit <- nnetar(sunspotarea, lambda = 0, repeats = 5)
  expect_equal(fit$method, "NNAR(10,6)")
  expect_length(simulate(fit, nsim = 10), 10)
  fc <- forecast(fit, h = 10, PI = TRUE, npaths = 100)
  expect_valid_forecast(fc, 10)
  expect_true(grepl("NNAR\\(.*\\)\\[4\\]", nnetar(ausbeer, repeats = 3)$method))
})

test_that("bootstrapped series, simulated intervals and bagged ETS", {
  set.seed(1)
  bs <- bld.mbb.bootstrap(debitcards, 5)
  expect_length(bs, 5)
  expect_equal(as.numeric(bs[[1]]), as.numeric(debitcards))
  expect_true(all(sapply(bs, function(b) length(b) == length(debitcards) && all(b > 0))))
  path <- simulate(ets(bs[[2]]), nsim = 12)
  expect_length(path, 12)
  fit <- baggedETS(debitcards, bootstrapped_series = bs)
  fc <- forecast(fit, h = 12)
  expect_length(fc$mean, 12); expect_true(all(is.finite(fc$mean)))
})
