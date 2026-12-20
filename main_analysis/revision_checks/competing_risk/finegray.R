# Fine-Gray subdistribution hazard for RRT (status 1) with death/ICU discharge (status 2) as competing events
suppressMessages(library(survival))
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
d <- read.csv(file.path(here, "finegray_input_local_only.csv"))
d <- d[complete.cases(d), ]
d$ev <- factor(d$status, levels = c(0, 1, 2), labels = c("censor", "rrt", "competing"))
fg <- finegray(Surv(time_h, ev) ~ ., data = d[, c("time_h", "ev", "d_creat_z", "d_uo_z")], etype = "rrt")
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ d_creat_z + d_uo_z, weights = fgwt, data = fg)
s <- summary(fit)$coefficients; ci <- summary(fit)$conf.int
res <- data.frame(term = rownames(s), sHR = ci[, "exp(coef)"], lo = ci[, "lower .95"], hi = ci[, "upper .95"], p = s[, "Pr(>|z|)"])
print(res, digits = 4); cat("n =", nrow(d), " events =", sum(d$status == 1), "\n")
write.csv(res, file.path(here, "finegray_results.csv"), row.names = FALSE)
