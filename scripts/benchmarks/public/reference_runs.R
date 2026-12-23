# Targets in R for the whole runs of runs.py (docs/VALIDATION_PUBLIC_DATA.md): the same
# tables (features.csv, labels.csv) and the predictions of reference_cv.py go in, nothing
# that breathlab computed.
#
#   podman run --rm --network none -v "$HOME/data/breathlab/benchmarks":/data \
#     -v "$PWD/scripts/benchmarks/public":/scripts:ro breathlab-reference-public \
#     Rscript /scripts/reference_runs.R /data
#
# Writes /data/runs/reference/<project>__<table>.csv with the column names of the tables
# in the reports of breathlab.
suppressPackageStartupMessages({
  library(pROC); library(lme4); library(lmerTest); library(vegan); library(limma)
})
runs <- file.path(commandArgs(trailingOnly = TRUE)[1], "runs")
out <- file.path(runs, "reference")
save <- function(x, project, table) {
  write.csv(format(x, digits = 17, trim = TRUE),
            file.path(out, paste0(project, "__", table, ".csv")), row.names = FALSE)
}
load <- function(project) {
  X <- read.csv(file.path(runs, project, "features.csv"), check.names = FALSE)
  L <- read.csv(file.path(runs, project, "labels.csv"))
  list(id = X$Sample, X = as.matrix(X[, -1]), L = L)
}
num <- as.numeric
bh <- function(p) p.adjust(p, "BH")
# documented default: log(x + half the smallest positive value of the table)
lg <- function(X) if (any(X < 0)) X else log(X + min(X[X > 0]) / 2)

# --- blocks ----------------------------------------------------------------------------------
auc_of <- function(y, s, interval = "wald") {  # AUC, lower and upper limit
  r <- roc(y, s, levels = c(0, 1), direction = "<", quiet = TRUE)
  if (interval == "wald") return(c(ci.auc(r, method = "delong"))[c(2, 1, 3)])
  a <- num(auc(r))  # pROC's variance on the logit scale; no interval for an AUC of 1 or 0
  if (a == 0 || a == 1) return(c(a, NA, NA))
  half <- qnorm(0.975) * sqrt(var(r, method = "delong")) / (a * (1 - a))
  c(a, plogis(qlogis(a) - half), plogis(qlogis(a) + half))
}
effect_sizes <- function(X, y, interval) {
  # rank based on the values, parametric on the logarithms
  V <- lg(X); n1 <- sum(y == 1); n0 <- sum(y == 0)
  d <- t(sapply(colnames(X), function(f) {
    a <- X[y == 1, f]; b <- X[y == 0, f]; u <- V[y == 1, f]; v <- V[y == 0, f]
    ci <- auc_of(y, X[, f], interval)
    sp <- sqrt(((n1 - 1) * var(u) + (n0 - 1) * var(v)) / (n1 + n0 - 2))
    g <- (mean(u) - mean(v)) / sp * (1 - 3 / (4 * (n1 + n0) - 9))
    se <- sqrt((n1 + n0) / (n1 * n0) + g^2 / (2 * (n1 + n0)))
    c(auc_univariate = ci[1], cliffs_delta = 2 * ci[1] - 1, delta_low = 2 * ci[2] - 1,
      delta_high = 2 * ci[3] - 1, median_case = median(a), median_control = median(b),
      p_mwu = wilcox.test(a, b, exact = FALSE)$p.value, hedges_g = g,
      g_low = g - qnorm(0.975) * se, g_high = g + qnorm(0.975) * se,
      p_welch = t.test(u, v)$p.value)
  }))
  d <- data.frame(feature = colnames(X), d, row.names = NULL)
  d$q_mwu <- bh(d$p_mwu); d$q_welch <- bh(d$p_welch)
  d
}
shifts <- function(X, y, features) {  # exact interval, only defined without ties
  rows <- lapply(features, function(f) {
    a <- X[y == 1, f]; b <- X[y == 0, f]
    if (anyDuplicated(c(a, b))) return(NULL)
    w <- wilcox.test(a, b, conf.int = TRUE, exact = TRUE)
    data.frame(feature = f, hl_shift = num(w$estimate), hl_low = w$conf.int[1],
               hl_high = w$conf.int[2])
  })
  do.call(rbind, rows)
}
components <- function(X) {
  v <- prcomp(scale(lg(X)))$sdev^2
  data.frame(component = c("PC1", "PC2"), explained = (100 * v / sum(v))[1:2])
}
location <- function(X, group, case, control) {
  Z <- scale(lg(X)); Z <- Z * sqrt(nrow(Z) / (nrow(Z) - 1))  # divided by the SD with n
  D <- dist(Z); a <- adonis2(D ~ group, permutations = 99)
  b <- betadisper(D, factor(group), type = "centroid")
  m <- tapply(b$distances, group, mean)
  data.frame(test = c("PERMANOVA (location)", "PERMDISP (spread)"),
             value = c(a$F[1], anova(b)$`F value`[1]), r2 = c(a$R2[1], NA),
             distance_case = c(NA, m[[case]]), distance_control = c(NA, m[[control]]))
}
adjusted <- function(X, design) {
  E <- eBayes(lmFit(t(lg(X)), design))
  d <- data.frame(feature = colnames(X), effect = E$coefficients[, 2],
                  ratio = exp(E$coefficients[, 2]),
                  se = E$stdev.unscaled[, 2] * sqrt(E$s2.post), t = E$t[, 2], df = E$df.total,
                  p = E$p.value[, 2], row.names = NULL)
  d$q <- bh(d$p); d
}
wilson <- function(k, n) c(k / n, k, n, num(suppressWarnings(
  prop.test(k, n, correct = FALSE)$conf.int)))
accuracy <- function(y, p) {
  tp <- sum(y == 1 & p == 1); fn <- sum(y == 1 & p == 0)
  fp <- sum(y == 0 & p == 1); tn <- sum(y == 0 & p == 0)
  d <- as.data.frame(rbind(wilson(tp, tp + fn), wilson(tn, tn + fp), wilson(tp, tp + fp),
                           wilson(tn, tn + fn), wilson(tp + tn, length(y))))
  names(d) <- c("estimate", "numerator", "denominator", "ci_low", "ci_high")
  sens <- tp / (tp + fn); spec <- tn / (tn + fp); z <- qnorm(0.975)
  if (fp > 0) {  # likelihood ratios with the interval of Simel et al. 1991
    r <- sens / (1 - spec); s <- sqrt(1 / tp - 1 / (tp + fn) + 1 / fp - 1 / (fp + tn))
    d <- rbind(d, c(r, NA, NA, r * exp(-z * s), r * exp(z * s)))
    r <- (1 - sens) / spec; s <- sqrt(1 / fn - 1 / (tp + fn) + 1 / tn - 1 / (fp + tn))
    d <- rbind(d, c(r, NA, NA, r * exp(-z * s), r * exp(z * s)))
  }
  names <- c("sensitivity", "specificity", "ppv", "npv", "accuracy", "lr_positive", "lr_negative")
  cbind(measure = names[seq_len(nrow(d))], d)
}
recalibrate <- function(y, p) {
  lp <- qlogis(pmin(pmax(p, 1e-6), 1 - 1e-6))  # documented limit of the probabilities
  free <- suppressWarnings(glm(y ~ lp, family = binomial))
  separated <- min(p[y == 1]) > max(p[y == 0])
  c(citl = num(coef(glm(y ~ offset(lp), family = binomial))),
    slope = if (separated) NA else num(coef(free)[2]), brier = mean((y - p)^2))
}

# --- sacurine --------------------------------------------------------------------------------
s <- load("sacurine"); L <- s$L; y <- as.integer(L$Group == "male")
two <- function(v) {
  a <- v[y == 1]; b <- v[y == 0]
  c(p = wilcox.test(a, b, exact = FALSE)$p.value,
    smd = (mean(a) - mean(b)) / sqrt((var(a) + var(b)) / 2), cliffs_delta = 2 * auc_of(y, v)[1] - 1)
}
save(data.frame(variable = c("age", "bmi"), rbind(two(L$age), two(L$bmi))), "sacurine",
     "characteristics")
save(components(s$X), "sacurine", "pca")
save(location(s$X, L$Group, "male", "female"), "sacurine", "permanova")
save(effect_sizes(s$X, y, "logit"), "sacurine", "univariate")
save(shifts(s$X, y, colnames(s$X)), "sacurine", "shifts")
design <- cbind(1, y, L$age, L$bmi)
save(adjusted(s$X, design), "sacurine", "adjusted")
save(adjusted(load("sacurine_constant")$X, design), "sacurine_constant", "adjusted")
rest <- function(v) residuals(lm(rank(v) ~ rank(L$bmi)))  # partial correlation of the ranks
r <- t(sapply(colnames(s$X), function(f) {
  v <- s$X[, f]; r <- suppressWarnings(cor.test(v, L$age, method = "spearman", exact = FALSE))
  rho <- num(r$estimate); half <- qnorm(0.975) * sqrt((1 + rho^2 / 2) / (length(v) - 3))
  pr <- cor(rest(v), rest(L$age)); df <- length(v) - 3
  c(rho = rho, rho_low = tanh(atanh(rho) - half), rho_high = tanh(atanh(rho) + half),
    p = r$p.value, partial_rho = pr, p_partial = 2 * pt(-abs(pr * sqrt(df / (1 - pr^2))), df))
}))
r <- data.frame(feature = colnames(s$X), r, row.names = NULL)
r$q <- bh(r$p); r$q_partial <- bh(r$p_partial)
save(r, "sacurine", "with_age")

# --- golub -----------------------------------------------------------------------------------
s <- load("golub"); y <- as.integer(s$L$Group == "aml")
save(components(s$X), "golub", "pca")
save(location(s$X, s$L$Group, "aml", "all"), "golub", "permanova")
save(effect_sizes(s$X, y, "wald"), "golub", "univariate")
save(shifts(s$X, y, colnames(s$X)), "golub", "shifts")

# --- khan ------------------------------------------------------------------------------------
s <- load("khan"); g <- factor(s$L$Group, levels = c("bl", "ews", "nb", "rms")); N <- length(g)
k <- t(apply(s$X, 2, function(v) {
  t <- kruskal.test(v, g)
  c(h = num(t$statistic), epsilon2 = num(t$statistic) / (N - 1),
    setNames(num(tapply(v, g, median)), paste0("median_", levels(g))), p = t$p.value)
}))
k <- data.frame(feature = colnames(s$X), k, row.names = NULL); k$q <- bh(k$p)
save(k, "khan", "kruskal")
pairs <- combn(levels(g), 2)
dunn <- lapply(k$feature[k$q < 0.05], function(f) {
  v <- s$X[, f]; r <- rank(v); ties <- table(v); n <- table(g); m <- tapply(r, g, mean)
  s2 <- N * (N + 1) / 12 - sum(ties^3 - ties) / (12 * (N - 1))
  z <- apply(pairs, 2, function(q) (m[[q[1]]] - m[[q[2]]]) /
               sqrt(s2 * (1 / n[[q[1]]] + 1 / n[[q[2]]])))
  p <- 2 * pnorm(-abs(z))
  data.frame(feature = f, group_a = pairs[1, ], group_b = pairs[2, ], z = z, p = p,
             p_holm = p.adjust(p, "holm"))
})
save(do.call(rbind, dunn), "khan", "dunn")
o <- read.csv(file.path(out, "khan__oof_cv.csv")); P <- as.matrix(o[, -(1:2)])
hit <- max.col(P) - 1
save(do.call(rbind, lapply(0:3, function(c) {
  d <- as.data.frame(rbind(wilson(sum(o$y_true == c & hit == c), sum(o$y_true == c)),
                           wilson(sum(o$y_true == c & hit == c), sum(hit == c))))
  names(d) <- c("estimate", "numerator", "denominator", "ci_low", "ci_high")
  cbind(measure = paste(c("sensitivity", "precision"), levels(g)[c + 1]), d)
})), "khan", "classification")
colnames(P) <- levels(g)
save(data.frame(estimate = "pooled out-of-fold AUC (Hand & Till)",
                value = num(multiclass.roc(levels(g)[o$y_true + 1], P, quiet = TRUE)$auc)),
     "khan", "discrimination")

# --- mixed models ----------------------------------------------------------------------------
s <- load("orthodont"); V <- lg(s$X); who <- sub("_.*", "", s$id)
time <- factor(sub(".*_", "", s$id))
male <- as.integer(s$L$Group[match(who, s$L$Person)] == "male")
points <- levels(time)
m <- do.call(rbind, lapply(colnames(V), function(f) {
  fit <- lmerTest::lmer(V[, f] ~ male * time + (1 | who))
  a <- contest(fit, cbind(matrix(0, 3, 5), diag(3)), joint = TRUE)
  d <- data.frame(feature = f, F = a$`F value`, df1 = a$NumDF, df2 = a$DenDF, p = a$`Pr(>F)`)
  for (j in seq_along(points)) {
    l <- c(0, 1, rep(0, 6)); if (j > 1) l[4 + j] <- 1
    r <- contest1D(fit, l)
    d[[paste0("diff:", points[j])]] <- r$Estimate; d[[paste0("p:", points[j])]] <- r$`Pr(>|t|)`
  }
  d
}))
m$q <- bh(m$p); for (t in points) m[[paste0("q:", t)]] <- bh(m[[paste0("p:", t)]])
save(m, "orthodont", "mixed")

s <- load("sleepstudy"); V <- lg(s$X); late <- as.integer(grepl("late", s$id))
who <- substr(s$id, 1, 4)
m <- do.call(rbind, lapply(colnames(V), function(f) {
  fit <- lmerTest::lmer(V[, f] ~ late + (1 | who)); c <- summary(fit)$coefficients[2, ]
  v <- as.data.frame(VarCorr(fit))$vcov
  data.frame(feature = f, effect = c[[1]], ratio = exp(c[[1]]), se = c[[2]], df = c[[3]],
             t = c[[4]], p = c[[5]], person_share = v[1] / sum(v))
}))
m$q <- bh(m$p); save(m, "sleepstudy", "mixed")
w <- do.call(rbind, lapply(colnames(s$X), function(f) {
  M <- tapply(s$X[, f], list(who, late), mean); d <- M[, "1"] - M[, "0"]
  t <- wilcox.test(d, conf.int = TRUE, exact = TRUE); n <- length(d); V <- num(t$statistic)
  data.frame(feature = f, median_diff = median(d), hl_shift = num(t$estimate),
             hl_low = t$conf.int[1], hl_high = t$conf.int[2],
             r_rank_biserial = 2 * V / (n * (n + 1) / 2) - 1, p = t$p.value)
}))
w$q <- bh(w$p); save(w, "sleepstudy", "within")

# --- evaluation of the predictions of reference_cv.py ------------------------------------------
read <- function(project, id) read.csv(file.path(out, paste0(project, "__oof_", id, ".csv")))
delong <- function(o, project, interval) {
  a <- auc_of(o$y_true, o$oof_prob, interval)
  save(data.frame(estimate = "pooled out-of-fold AUC",
                  method = c(logit = "DeLong, logit scale", wald = "DeLong")[[interval]],
                  value = a[1], ci_low = a[2], ci_high = a[3]), project, "discrimination")
}
for (project in c("wdbc", "sonar")) {
  o <- read(project, "cv"); delong(o, project, c(wdbc = "logit", sonar = "wald")[[project]])
  save(accuracy(o$y_true, o$y_pred), project, "classification")
  c <- recalibrate(o$y_true, o$oof_prob)
  save(data.frame(measure = c("calibration_intercept", "calibration_slope", "brier"),
                  value = num(c)), project, "calibration")
  th <- seq(0.05, 0.95, by = 0.05)
  nb <- as.data.frame(dcurves::dca(y ~ p, data.frame(y = o$y_true, p = o$oof_prob),
                                   thresholds = th)$dca)
  save(data.frame(threshold = th, net_benefit_model = nb$net_benefit[nb$variable == "p"],
                  net_benefit_treat_all = nb$net_benefit[nb$variable == "all"]), project,
       "decision")
  first <- roc(o$y_true, o$oof_prob, levels = c(0, 1), direction = "<", quiet = TRUE)
  save(do.call(rbind, lapply(c(cv_rf = "Random forest", cv_svm = "Support vector machine",
                               cv_enet = "Elastic net"), function(label) {
    id <- c("Random forest" = "cv_rf", "Support vector machine" = "cv_svm",
            "Elastic net" = "cv_enet")[[label]]
    q <- read(project, id); stopifnot(identical(q$row_id, o$row_id))
    r <- roc(q$y_true, q$oof_prob, levels = c(0, 1), direction = "<", quiet = TRUE)
    b <- sum(o$y_pred == o$y_true & q$y_pred != q$y_true)
    c <- sum(o$y_pred != o$y_true & q$y_pred == q$y_true)
    data.frame(model = label, pooled_oof_auc = num(auc(r)),
               auc_difference = num(auc(r)) - num(auc(first)),
               p_delong = roc.test(first, r, method = "delong", paired = TRUE)$p.value,
               mcnemar_only_primary = b, mcnemar_only_model = c,
               p_mcnemar = min(1, 2 * pbinom(min(b, c), b + c, 0.5) - dbinom(min(b, c), b + c, 0.5)))
  })), project, "compare")
}
delong(read("gas_drift", "cv"), "gas_drift", "logit")
save(do.call(rbind, lapply(c("b01", "b02", "b03"), function(b) {
  o <- read.csv(file.path(out, paste0("gas_drift__left_out_", b, ".csv")))
  c <- recalibrate(o$y_true, o$prob)
  data.frame(cluster = b, persons = nrow(o), cases = sum(o$y_true), controls = sum(1 - o$y_true),
             auc = auc_of(o$y_true, o$prob)[1], citl = c[["citl"]], slope = c[["slope"]],
             sensitivity = mean(o$y_pred[o$y_true == 1]),
             specificity = mean(1 - o$y_pred[o$y_true == 0]))
})), "gas_drift", "batches")
o <- read.csv(file.path(out, "gas_drift_later__predictions.csv"))
c <- recalibrate(o$y_true, o$prob)
extra <- read.csv(file.path(out, "gas_drift_later__scores.csv"))
save(data.frame(
  estimate = c("AUC (c-statistic)", "average precision (PR AUC)",
               "calibration-in-the-large (intercept, slope fixed at 1)",
               "observed / expected cases (O/E)", "Brier score"),
  value = c(auc_of(o$y_true, o$prob)[1], extra$average_precision, c[["citl"]],
            sum(o$y_true) / sum(o$prob), c[["brier"]])), "gas_drift_later", "validation")
save(accuracy(o$y_true, o$y_pred), "gas_drift_later", "classification")
o <- read("gasoline", "cv"); e <- o$y_true - o$oof_pred
save(data.frame(measure = c("r2", "rmse", "mae", "citl", "slope"),
                value = c(1 - sum(e^2) / sum((o$y_true - mean(o$y_true))^2), sqrt(mean(e^2)),
                          mean(abs(e)), mean(e), coef(lm(o$y_true ~ o$oof_pred))[[2]])),
     "gasoline", "regression")
cat("written:", length(list.files(out)), "tables\n")
