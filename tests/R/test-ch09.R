# Chapter 9 — every dynamic regression model in the notes is fitted, forecast and checked.
context("Chapter 9: Dynamic regression models")

test_that("regression with ARIMA errors: uschange (9.2-9.3)", {
  fit <- auto.arima(uschange[, "Consumption"], xreg = uschange[, "Income"])
  expect_equal(unname(arimaorder(fit)), c(1, 0, 2))
  expect_equal(unname(coef(fit)["xreg"]), 0.2028, tolerance = 1e-3)
  expect_valid_forecast(forecast(fit, xreg = rep(mean(uschange[, 2]), 8)), 8)
  eta <- residuals(fit, type = "regression"); eps <- residuals(fit, type = "innovation")
  expect_gt(abs(acf(eta, plot = FALSE)$acf[2]), abs(acf(eps, plot = FALSE)$acf[2]))   # ARIMA errors whiter
  expect_gt(Box.test(residuals(fit), lag = 8, fitdf = 3, type = "Ljung-Box")$p.value, 0.05)
})

test_that("ARIMA(1,1,0) errors equal regression in differences (9.1)", {
  y <- uschange[, 1]; x <- uschange[, 2]
  a <- Arima(y, xreg = x, order = c(1, 1, 0))
  b <- Arima(diff(y), xreg = diff(x), order = c(1, 0, 0), include.mean = FALSE)
  expect_equal(unname(coef(a)), unname(coef(b)), tolerance = 1e-4)
})

test_that("elecdaily quadratic temperature model with ARIMA errors (9.3)", {
  xreg <- cbind(MaxTemp = elecdaily[, "Temperature"], MaxTempSq = elecdaily[, "Temperature"]^2,
                Workday = elecdaily[, "WorkDay"])
  fit <- auto.arima(elecdaily[, "Demand"], xreg = xreg)
  expect_lt(coef(fit)["MaxTemp"], 0); expect_gt(coef(fit)["MaxTempSq"], 0)
  fc <- forecast(fit, xreg = cbind(MaxTemp = rep(26, 14), MaxTempSq = rep(26^2, 14),
                                   Workday = c(0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1)))
  expect_valid_forecast(fc, 14)
})

test_that("deterministic vs stochastic trend (9.4)", {
  trend <- seq_along(austa)
  f1 <- auto.arima(austa, d = 0, xreg = trend); f2 <- auto.arima(austa, d = 1)
  expect_equal(unname(arimaorder(f1)), c(2, 0, 0)); expect_equal(unname(arimaorder(f2)), c(0, 1, 1))
  fc1 <- forecast(f1, xreg = length(austa) + 1:10); fc2 <- forecast(f2, h = 10)
  expect_valid_forecast(fc1, 10); expect_valid_forecast(fc2, 10)
  expect_gt(fc2$upper[10, 2] - fc2$lower[10, 2], fc1$upper[10, 2] - fc1$lower[10, 2])
  expect_equal(unname(coef(f1)["xreg"]), unname(coef(f2)["drift"]), tolerance = 0.02)
})

test_that("dynamic harmonic regression K = 1..6 (9.5)", {
  cafe04 <- window(auscafe, start = 2004)
  aicc <- sapply(1:6, function(K) {
    fit <- auto.arima(cafe04, xreg = fourier(cafe04, K = K), seasonal = FALSE, lambda = 0)
    expect_valid_forecast(forecast(fit, xreg = fourier(cafe04, K = K, h = 24)), 24)
    fit$aicc
  })
  expect_equal(which.min(aicc), 5)
  expect_equal(ncol(fourier(cafe04, K = 6)), 11)
})

test_that("lagged predictors: insurance (9.6)", {
  Advert <- cbind(AdLag0 = insurance[, "TV.advert"], AdLag1 = stats::lag(insurance[, "TV.advert"], -1),
                  AdLag2 = stats::lag(insurance[, "TV.advert"], -2), AdLag3 = stats::lag(insurance[, "TV.advert"], -3)) %>%
    head(NROW(insurance))
  aicc <- sapply(1:4, function(k) auto.arima(insurance[4:40, 1], xreg = Advert[4:40, 1:k], stationary = TRUE)$aicc)
  expect_equal(which.min(aicc), 2)
  fit <- auto.arima(insurance[, 1], xreg = Advert[, 1:2], stationary = TRUE)
  expect_equal(unname(arimaorder(fit)), c(3, 0, 0))
  expect_valid_forecast(forecast(fit, h = 20, xreg = cbind(AdLag0 = rep(8, 20), AdLag1 = c(Advert[40, 1], rep(8, 19)))), 20)
})

test_that("exercise models: advert, huron, motel, gasoline", {
  fit_lm <- tslm(sales ~ advert, data = advert)
  fit0 <- Arima(advert[, "sales"], xreg = advert[, "advert"], order = c(0, 0, 0))
  expect_equal(unname(coef(fit_lm)), unname(coef(fit0)), tolerance = 1e-4)
  fa <- auto.arima(advert[, "sales"], xreg = advert[, "advert"])
  expect_valid_forecast(forecast(fa, xreg = rep(10, 6)), 6)
  t <- time(huron)
  fh <- auto.arima(huron, xreg = cbind(t = t, k = pmax(t - 1920, 0)), d = 0)
  tf <- max(t) + 1:30
  expect_valid_forecast(forecast(fh, xreg = cbind(t = tf, k = pmax(tf - 1920, 0))), 30)
  cost <- motel[, "Takings"] * 1000 / motel[, "Roomnights"]
  cpi <- ts(approx(seq(2, by = 3, length.out = length(cpimel)), cpimel, xout = seq_along(cost), rule = 2)$y,
            start = start(cost), frequency = 12)
  fm <- auto.arima(cost, xreg = log(cpi), lambda = 0)
  expect_valid_forecast(forecast(fm, xreg = log(forecast(auto.arima(cpi, lambda = 0), h = 12)$mean)), 12)
  tg <- time(gasoline); F <- fourier(gasoline, K = 12)
  X <- cbind(trend = seq_along(gasoline), tb1 = pmax(tg - 2007, 0), tb2 = pmax(tg - 2013, 0), F)
  fg <- Arima(gasoline, xreg = X, order = c(1, 0, 3))
  tf <- tg[length(tg)] + (1:52) / frequency(gasoline)
  Xf <- cbind(trend = length(gasoline) + 1:52, tb1 = pmax(tf - 2007, 0), tb2 = pmax(tf - 2013, 0), fourier(gasoline, K = 12, h = 52))
  colnames(Xf) <- colnames(X)
  expect_valid_forecast(forecast(fg, xreg = Xf), 52)
})
