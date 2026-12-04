# R reference values for the Python Chapter 12 tests (tests/python/test_ch12.py)
suppressPackageStartupMessages({library(fpp2); library(jsonlite)})
g <- na.interp(gold)
x <- a10; x[c(20, 21, 50, 100, 150, 151, 152)] <- NA
cr <- croston(productC, h = 5)
to <- tsoutliers(gold)
training <- subset(auscafe, end = length(auscafe) - 61)
test <- subset(auscafe, start = length(auscafe) - 60)
cafe.train <- Arima(training, order = c(2, 1, 1), seasonal = c(0, 1, 2), lambda = 0)
cafe.test <- Arima(test, model = cafe.train)
fit_gas <- ets(gas / 1000)
ref <- list(
  gold_interp = as.numeric(g), gold_supsmu = supsmu(seq_along(g), g)$y,
  gold_out_index = to$index, gold_out_repl = to$replacements, gold_clean = as.numeric(tsclean(gold)),
  a10_seasonal_interp = as.numeric(na.interp(x)),
  croston_mean = as.numeric(cr$mean), croston_fitted = as.numeric(cr$fitted),
  croston_alpha3 = as.numeric(croston(productC, h = 1, alpha = 0.3)$mean),
  cafe_coef = unname(coef(cafe.train)),
  cafe_fc = as.numeric(forecast(cafe.train, h = 12)$mean),
  cafe_fitted12 = as.numeric(fitted(cafe.train, h = 12)),
  cafe_test_fitted = as.numeric(fitted(cafe.test)),
  gas_method = fit_gas$method, gas_sum6 = sum(forecast(fit_gas, h = 6)$mean)
)
write_json(ref, "tests/reference/ch12_reference.json", digits = 12, auto_unbox = TRUE, pretty = TRUE, na = "null")
