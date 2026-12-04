# R reference values for tests/python/test_ch10.py (Chapter 10, hierarchical forecasting)
# Run from project root: Rscript tests/reference/make_reference_ch10.R   (takes a few minutes)
suppressPackageStartupMessages({library(fpp2); library(hts); library(jsonlite)})
th <- hts(visnights, characters = c(3, 5))
train <- window(th, end = c(2014, 4)); test <- window(th, start = 2015)
ally <- allts(train)
# base forecasts and one-step in-sample residuals, exactly as forecast.gts(fmethod = "arima") makes them
models <- lapply(seq_len(ncol(ally)), function(i) auto.arima(ally[, i]))
base <- sapply(models, function(m) forecast(m, h = 8)$mean)
resid <- sapply(seq_along(models), function(i) ally[, i] - fitted(models[[i]]))
S <- as.matrix(smatrix(train))
rec <- function(method, ...) unname(as.matrix(allts(forecast(train, h = 8, method = method, fmethod = "arima", ...))))
ref <- list(
  names = colnames(ally), bottom_names = colnames(train$bts),
  S = unname(S), base = unname(base), resid = unname(resid),
  bu = rec("bu"), tdgsa = rec("tdgsa"), tdgsf = rec("tdgsf"), tdfp = rec("tdfp"),
  mo = rec("mo", level = 1),
  ols = rec("comb", weights = "ols"), wls = rec("comb", weights = "wls"),
  nseries = rec("comb", weights = "nseries"),
  mint = rec("comb", weights = "mint", covariance = "shr"),
  test = unname(as.matrix(allts(test)))
)
pg <- gts(prison / 1e3, characters = c(3, 1, 9),
          gnames = c("State", "Gender", "Legal", "State*Gender", "State*Legal", "State*Gender*Legal"))
ref$prison_dim <- dim(smatrix(pg))
ref$prison_names <- colnames(allts(pg))
write_json(ref, "tests/reference/ch10_reference.json", digits = 12, auto_unbox = TRUE)
cat("wrote tests/reference/ch10_reference.json\n")
