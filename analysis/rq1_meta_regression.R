# Cross-check of analysis/rq1_meta_regression.py with metafor.
#   Rscript analysis/rq1_meta_regression.R results/tables/rq1_event_drops__tfidf_lr__macro_f1.csv
# install.packages("metafor") once.
suppressPackageStartupMessages(library(metafor))

args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d <- subset(d, comparison == "True" | comparison == TRUE)
d <- subset(d, !is.na(delta) & income %in% c("HIC", "LMIC"))
d$lmic <- as.numeric(d$income == "LMIC")
d$type <- factor(d$type)
d$vi <- pmax(d$vi, 1e-6)

fit <- rma(yi = delta, vi = vi, mods = ~ lmic + type, data = d, method = "REML", test = "knha")
print(fit)
cat(sprintf("\nGap (lmic coefficient): %.4f, 95%% CI [%.4f, %.4f], k = %d\n",
            coef(fit)["lmic"], fit$ci.lb[2], fit$ci.ub[2], fit$k))
