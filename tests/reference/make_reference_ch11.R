# R reference values for the Python Chapter 11 tests (tests/python/test_ch11.py)
suppressPackageStartupMessages({library(fpp2); library(vars); library(jsonlite)})
Fc <- fourier(calls, K = c(10, 10))
Fg <- fourier(gasoline, K = 3)
Fe <- fourier(elecdemand, K = c(10, 10, 0))
Fh <- fourier(calls, K = c(10, 10), h = 5)
us <- uschange[, 1:2]
st <- sapply(1:3, function(p) unname(serial.test(VAR(us, p = p, type = "const"), lags.pt = 10, type = "PT.asymptotic")$serial$statistic))
v3 <- VAR(us, p = 3, type = "const")
ref <- list(
  calls_cols = colnames(Fc), calls_first = unname(Fc[1:5, ]), calls_h = unname(Fh),
  gas_first = unname(Fg[1:5, ]), elec_ncol = ncol(Fe),
  var_selection = unname(VARselect(us, lag.max = 8, type = "const")$selection),
  var_serial = st,
  var3_fc_consumption = as.numeric(predict(v3, n.ahead = 8)$fcst$Consumption[, "fcst"]),
  ar_sunspot_log = ar(log(sunspotarea))$order, ar_lynx = ar(lynx)$order,
  lambda_debit_01 = BoxCox.lambda(debitcards, lower = 0, upper = 1),
  nnar_method = { set.seed(1); nnetar(sunspotarea, lambda = 0)$method }
)
write_json(ref, "tests/reference/ch11_reference.json", digits = 12, auto_unbox = TRUE, pretty = TRUE)
