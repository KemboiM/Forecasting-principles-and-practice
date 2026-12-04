# Exports the M1-competition series with fewer than 20 observations (package Mcomp) to
# m1_short_series.csv so the Python half of Section 12.7 can use exactly the same data.
# Run once from this folder:  Rscript export_m1_short.R   (needs install.packages("Mcomp"))
library(Mcomp)
n <- vapply(M1, function(x) length(x[["x"]]), integer(1))
short <- M1[n < 20]
out <- do.call(rbind, lapply(names(short), function(id) {
  x <- short[[id]][["x"]]
  data.frame(id = id, t = seq_along(x), value = as.numeric(x), frequency = frequency(x))
}))
write.csv(out, "m1_short_series.csv", row.names = FALSE)
cat("wrote", length(short), "series\n")
