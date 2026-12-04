# Chapter 8 — ARIMA models: every model used in the notes and exercises is fitted,
# forecast and checked (orders, key coefficients, valid forecasts and intervals).
context("Chapter 8: ARIMA models")
suppressPackageStartupMessages(library(urca))
lb_p <- function(fit) { res <- NULL; utils::capture.output(res <- checkresiduals(fit, plot = FALSE)); res$p.value }

test_that("8.1 stationarity: KPSS, ndiffs, nsdiffs", {
  expect_gt(ur.kpss(goog)@teststat, 0.739)                 # non-stationary
  expect_lt(ur.kpss(diff(goog))@teststat, 0.347)           # stationary after differencing
  expect_equal(ndiffs(goog), 1)
  expect_equal(nsdiffs(log(usmelec)), 1)
  expect_equal(ndiffs(diff(log(usmelec), 12)), 1)
  expect_gt(Box.test(diff(goog200), lag = 10, type = "Ljung-Box")$p.value, 0.05)
})

test_that("random walk / random walk with drift as ARIMA(0,1,0)", {
  rw <- forecast(Arima(goog200, order = c(0, 1, 0)), h = 40)
  expect_valid_forecast(rw, 40)
  expect_equal(as.numeric(rw$mean), rep(as.numeric(tail(goog200, 1)), 40))
  rwd <- forecast(Arima(goog200, order = c(0, 1, 0), include.drift = TRUE), h = 40)
  expect_valid_forecast(rwd, 40)
  expect_equal(as.numeric(rwd$mean), as.numeric(rwf(goog200, drift = TRUE, h = 40)$mean), tolerance = 1e-6)
})

test_that("8.3/8.4 simulated AR and MA processes are recovered", {
  set.seed(1)
  ar2 <- 20 + arima.sim(list(ar = c(1.3, -0.7)), n = 2000)
  cf <- coef(Arima(ar2, order = c(2, 0, 0)))
  expect_equal(unname(cf[1:2]), c(1.3, -0.7), tolerance = 0.05)
  ma1 <- arima.sim(list(ma = 0.8), n = 2000)
  expect_equal(unname(coef(Arima(ma1, order = c(0, 0, 1)))["ma1"]), 0.8, tolerance = 0.08)
})

test_that("8.5 US consumption: auto, ARIMA(3,0,0), exhaustive search", {
  cons <- uschange[, "Consumption"]
  fit <- auto.arima(cons, seasonal = FALSE)
  expect_valid_forecast(forecast(fit, h = 10), 10)
  fit2 <- Arima(cons, order = c(3, 0, 0))
  expect_equal(round(fit2$aicc, 2), 340.67)
  expect_valid_forecast(forecast(fit2, h = 10), 10)
  fit3 <- auto.arima(cons, seasonal = FALSE, stepwise = FALSE, approximation = FALSE)
  expect_equal(unname(arimaorder(fit3)), c(3, 0, 0))
})

test_that("8.7 seasonally adjusted electrical equipment: ARIMA(3,1,1)", {
  eeadj <- seasadj(stl(elecequip, s.window = "periodic"))
  aiccs <- sapply(list(c(3,1,0), c(4,1,0), c(2,1,0), c(3,1,1)), function(o) Arima(eeadj, order = o)$aicc)
  expect_equal(which.min(aiccs), 4)
  fit <- Arima(eeadj, order = c(3, 1, 1))
  expect_gt(lb_p(fit), 0.05)
  fc <- forecast(fit, h = 24); expect_valid_forecast(fc, 24)
  expect_equal(unname(arimaorder(auto.arima(eeadj))), c(3, 1, 0))
  expect_equal(unname(arimaorder(auto.arima(eeadj, approximation = FALSE))), c(3, 1, 1))
  # roots inside the unit circle
  expect_true(all(Mod(1 / polyroot(c(1, -coef(fit)[1:3]))) < 1))
})

test_that("8.9 euretail: ARIMA(0,1,3)(0,1,1)[4]", {
  aiccs <- sapply(1:3, function(q) Arima(euretail, order = c(0, 1, q), seasonal = c(0, 1, 1))$aicc)
  expect_equal(which.min(aiccs), 3)
  fit3 <- Arima(euretail, order = c(0, 1, 3), seasonal = c(0, 1, 1))
  expect_gt(lb_p(fit3), 0.05)
  expect_valid_forecast(forecast(fit3, h = 12), 12)
  expect_equal(unname(arimaorder(auto.arima(euretail, stepwise = FALSE, approximation = FALSE)))[1:6],
               c(0, 1, 3, 0, 1, 1))
})

test_that("8.9 h02: ARIMA(3,0,1)(0,1,2)[12] on logs is best on the test set", {
  fit <- Arima(h02, order = c(3, 0, 1), seasonal = c(0, 1, 2), lambda = 0)
  expect_equal(round(fit$aicc, 1), -485.5)
  fc <- forecast(fit, h = 24); expect_valid_forecast(fc, 24)
  expect_true(all(fc$mean > 0))
  tr <- window(h02, end = c(2006, 6)); te <- window(h02, start = c(2006, 7))
  r1 <- test_acc(forecast(Arima(tr, order = c(3,0,1), seasonal = c(0,1,2), lambda = 0), h = 24), te)["RMSE"]
  r2 <- test_acc(forecast(Arima(tr, order = c(3,0,1), seasonal = c(1,1,0), lambda = 0), h = 24), te)["RMSE"]
  expect_lt(r1, r2)
  expect_valid_forecast(forecast(auto.arima(tr, lambda = 0), h = 24), 24)
})

test_that("8.10 ARIMA vs ETS: equivalence, tsCV on air, cement test set", {
  oil2 <- window(oil, start = 1965)
  e <- ets(oil2, model = "ANN"); a <- Arima(oil2, order = c(0, 1, 1))
  expect_equal(as.numeric(forecast(e, h = 3)$mean), as.numeric(forecast(a, h = 3)$mean), tolerance = 0.01)
  air <- window(ausair, start = 1990)
  e1 <- tsCV(air, function(x, h) forecast(ets(x), h = h), h = 1)
  e2 <- tsCV(air, function(x, h) forecast(auto.arima(x), h = h), h = 1)
  expect_lt(mean(e1^2, na.rm = TRUE), mean(e2^2, na.rm = TRUE))
  train <- window(qcement, start = 1988, end = c(2007, 4))
  fa <- forecast(auto.arima(train), h = 25); fe <- forecast(ets(train), h = 25)
  expect_valid_forecast(fa, 25); expect_valid_forecast(fe, 25)
  expect_equal(ets(train)$method, "ETS(M,N,M)")
})

test_that("exercise models: wmurders, austa variants, usgdp, austourists", {
  fit <- Arima(wmurders, order = c(0, 2, 2))
  expect_gt(lb_p(fit), 0.05)
  expect_valid_forecast(forecast(fit, h = 3), 3)
  expect_equal(unname(arimaorder(auto.arima(wmurders))), c(1, 2, 1))
  for (spec in list(list(c(0,1,1), FALSE), list(c(0,1,0), FALSE), list(c(2,1,3), TRUE),
                    list(c(0,0,1), TRUE), list(c(0,0,0), TRUE), list(c(0,2,1), FALSE))) {
    f <- Arima(austa, order = spec[[1]], include.drift = spec[[2]] && spec[[1]][2] == 1)
    expect_valid_forecast(forecast(f, h = 10), 10)
  }
  expect_equal(unname(arimaorder(auto.arima(austa))), c(0, 1, 1))
  lam <- BoxCox.lambda(usgdp)
  expect_valid_forecast(forecast(Arima(usgdp, order = c(0,1,2), include.drift = TRUE, lambda = lam), h = 20), 20)
  expect_valid_forecast(forecast(ets(usgdp), h = 20), 20)
  expect_equal(unname(arimaorder(auto.arima(austourists)))[1:6], c(1, 0, 0, 1, 1, 0))
})

test_that("exercise models: usmelec, mcopper, hsales, stlf, ukcars", {
  lam <- BoxCox.lambda(usmelec)
  expect_valid_forecast(forecast(Arima(usmelec, order = c(1,1,1), seasonal = c(0,1,1), lambda = lam), h = 180), 180)
  lc <- BoxCox.lambda(mcopper)
  expect_equal(unname(arimaorder(auto.arima(mcopper, lambda = lc))), c(0, 1, 1))
  expect_valid_forecast(forecast(ets(mcopper), h = 36), 36)
  fh <- Arima(hsales, order = c(1,0,0), seasonal = c(0,1,1), include.drift = TRUE)
  expect_valid_forecast(forecast(fh, h = 24), 24)
  expect_valid_forecast(stlf(hsales, method = "arima", h = 24), 24)
  expect_valid_forecast(forecast(auto.arima(ukcars), h = 16), 16)
  expect_valid_forecast(forecast(ets(ukcars), h = 16), 16)
})

test_that("exercises 16-17: sheep ARIMA(3,1,0) and bicoal ARIMA(4,0,0)", {
  fs <- Arima(sheep, order = c(3, 1, 0))
  expect_equal(unname(round(coef(fs), 2)), c(0.42, -0.20, -0.30))
  expect_valid_forecast(forecast(fs, h = 3), 3)
  fb <- Arima(bicoal, order = c(4, 0, 0))
  expect_equal(unname(coef(fb)["intercept"] * (1 - sum(coef(fb)[1:4]))), 162, tolerance = 0.01)
  expect_valid_forecast(forecast(fb, h = 3), 3)
})
