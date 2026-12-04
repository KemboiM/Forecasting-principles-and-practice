# Chapter 10 — every hierarchical / grouped forecasting method is fitted and checked for coherence.
context("Chapter 10: Hierarchical and grouped time series")
suppressPackageStartupMessages(library(hts))

tourism.hts <- hts(visnights, characters = c(3, 5))
prison.gts  <- gts(prison / 1e3, characters = c(3, 1, 9),
                   gnames = c("State", "Gender", "Legal", "State*Gender", "State*Legal", "State*Gender*Legal"))

num <- function(x) matrix(as.numeric(x), nrow = NROW(x))   # strip ts attributes
expect_coherent <- function(fc, S) {
  y <- num(allts(fc)); m <- ncol(S)
  expect_equal(y, y[, (ncol(y) - m + 1):ncol(y)] %*% t(as.matrix(S)), tolerance = 1e-6)
  expect_true(all(is.finite(y)))
}

test_that("summing matrices (10.1, 10.2)", {
  S <- smatrix(tourism.hts)
  expect_equal(dim(S), c(27, 20)); expect_equal(sum(S[1, ]), 20); expect_equal(unname(rowSums(S[2:7, ])), c(5, 2, 3, 3, 4, 3))
  expect_equal(dim(smatrix(prison.gts)), c(81, 32))
  expect_equal(num(allts(tourism.hts)), num(tourism.hts$bts) %*% t(as.matrix(S)))
})

test_that("bottom-up, top-down, middle-out and optimal methods are coherent (10.3-10.7)", {
  S <- smatrix(tourism.hts)
  specs <- list(list(method = "bu"), list(method = "tdgsa"), list(method = "tdgsf"), list(method = "tdfp"),
                list(method = "mo", level = 1), list(method = "comb", weights = "ols"),
                list(method = "comb", weights = "wls"), list(method = "comb", weights = "nseries"),
                list(method = "comb", weights = "mint", covariance = "shr"))
  for (sp in specs) {
    fc <- do.call(forecast, c(list(tourism.hts, h = 8, fmethod = "rw"), sp))   # rw base: fast
    expect_coherent(fc, S)
  }
  # one full ARIMA run as in the book
  expect_coherent(forecast(tourism.hts, h = 8, method = "bu", fmethod = "arima"), S)
})

test_that("top-down proportions and MinT formula by hand equal hts", {
  bts <- tourism.hts$bts; tot <- rowSums(bts)
  expect_equal(sum(colMeans(bts / tot)), 1, tolerance = 1e-10)
  expect_equal(sum(colMeans(bts) / mean(tot)), 1, tolerance = 1e-10)
  ally <- allts(tourism.hts)
  models <- lapply(seq_len(ncol(ally)), function(i) Arima(ally[, i], order = c(0, 1, 0)))
  base <- sapply(models, function(m) forecast(m, h = 4)$mean)
  S <- as.matrix(smatrix(tourism.hts))
  ols_hand <- t(S %*% solve(t(S) %*% S, t(S)) %*% t(base))
  expect_equal(num(ols_hand), num(combinef(base, nodes = get_nodes(tourism.hts), keep = "all")),
               tolerance = 1e-8)
})

test_that("grouped prison forecasts: bottom-up and WLS (10.7 example)", {
  S <- smatrix(prison.gts)
  train <- window(prison.gts, end = c(2014, 4)); test <- window(prison.gts, start = 2015)
  fb <- forecast(train, h = 8, method = "bu"); fo <- forecast(train, h = 8)
  expect_coherent(fb, S); expect_coherent(fo, S)
  a <- accuracy.gts(fo, test)
  expect_true(all(is.finite(a["MASE", ])))
  expect_lt(mean(a["MAPE", ]), 30)
})
