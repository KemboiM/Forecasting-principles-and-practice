# Chapter 12 — every model / tool in the notes is fitted, forecast and checked.
context("Chapter 12: Some practical forecasting issues")

test_that("weekly data: STL + ETS and dynamic harmonic regression", {
  expect_valid_forecast(stlf(gasoline, h = 104), 104)
  fit <- Arima(gasoline, order = c(0, 1, 2), include.drift = TRUE, xreg = fourier(gasoline, K = 13))
  expect_equal(ncol(fourier(gasoline, K = 13)), 26)
  expect_valid_forecast(forecast(fit, xreg = fourier(gasoline, K = 13, h = 104)), 104)
})

test_that("Croston's method reproduces the book (0.985)", {
  fc <- croston(productC)
  expect_equal(round(fc$mean[1], 3), 0.985)
  expect_equal(round(fc$model$demand$mean[1], 3), 2.75)
})

test_that("forecasts stay within limits (log and scaled logit)", {
  fc <- forecast(ets(eggs, model = "AAN", damped = FALSE, lambda = 0), h = 50, biasadj = TRUE)
  expect_valid_forecast(fc, 50); expect_true(all(fc$lower > 0))
  fit <- ets(log((eggs - 50) / (400 - eggs)), model = "AAN", damped = FALSE)
  f <- forecast(fit, h = 50)
  back <- function(v) 350 * exp(v) / (1 + exp(v)) + 50
  expect_true(all(back(f$mean) > 50 & back(f$upper) < 400 & back(f$lower) > 50))
})

test_that("forecast combination of ETS, ARIMA, STL, NNAR and TBATS", {
  set.seed(1)
  tr <- window(auscafe, start = 2005, end = c(2012, 9)); h <- 12
  fcs <- list(forecast(ets(tr), h = h), forecast(auto.arima(tr, lambda = 0, biasadj = TRUE), h = h),
              stlf(tr, lambda = 0, h = h, biasadj = TRUE), forecast(nnetar(tr, repeats = 3), h = h),
              forecast(tbats(tr, biasadj = TRUE), h = h))
  for (f in fcs[-4]) expect_valid_forecast(f, h)
  comb <- Reduce(`+`, lapply(fcs, function(f) f$mean)) / 5
  expect_length(comb, h); expect_true(all(is.finite(comb)))
})

test_that("prediction intervals for aggregates by simulation", {
  set.seed(1)
  fit <- ets(gas / 1000)
  sim <- replicate(1000, sum(simulate(fit, future = TRUE, nsim = 6)))
  expect_equal(mean(sim), sum(forecast(fit, h = 6)$mean), tolerance = 0.05)
})

test_that("backcasting by reversing time", {
  rts <- function(y) ts(rev(y), start = tsp(y)[1L], frequency = frequency(y))
  fc <- forecast(auto.arima(rts(euretail)), h = 8)
  expect_valid_forecast(fc, 8)
  expect_equal(rev(as.numeric(rts(euretail))), as.numeric(euretail))
})

test_that("multi-step fitted values and one-step forecasts on test data", {
  training <- subset(auscafe, end = length(auscafe) - 61)
  test <- subset(auscafe, start = length(auscafe) - 60)
  fit <- Arima(training, order = c(2, 1, 1), seasonal = c(0, 1, 2), lambda = 0)
  expect_valid_forecast(forecast(fit, h = 60), 60)
  f12 <- fitted(fit, h = 12)
  expect_length(f12, length(training))
  ft <- Arima(test, model = fit)
  expect_equal(coef(ft), coef(fit))                     # not re-estimated
  expect_lt(accuracy(ft)[, "RMSE"], accuracy(forecast(fit, h = 61), test)["Test set", "RMSE"])
})

test_that("missing values and outliers in the gold series", {
  expect_equal(sum(is.na(gold)), 34)
  expect_false(anyNA(na.interp(gold)))
  out <- tsoutliers(gold)
  expect_equal(out$index, 770); expect_equal(round(out$replacements, 1), 494.9)
  fc <- forecast(ets(tsclean(gold)), h = 50)
  expect_valid_forecast(fc, 50)
})

test_that("very short series get very simple ARIMA models (M1)", {
  skip_if_not_installed("Mcomp")
  m1 <- read.csv(file.path(dirname(dirname(getwd())), "Chapter-12-Practical-Forecasting-Issues", "m1_short_series.csv"))
  if (!nrow(m1)) skip("no data")
  ids <- unique(m1$id)[1:20]
  k <- sapply(ids, function(i) { d <- m1[m1$id == i, ]
    length(coef(auto.arima(ts(d$value, frequency = d$frequency[1])))) })
  expect_true(all(k <= 4))
})
