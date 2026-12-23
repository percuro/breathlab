# R reference values for the validation dossier (DESIGN §9 M24 B).
#   podman run --rm -v "$PWD":/work:Z -w /work breathlab-reference-r \
#       Rscript scripts/reference_r/reference.R
# Reads tests/fixtures/reference_r/*.csv, writes tests/fixtures/reference_r/expected.json.
suppressPackageStartupMessages({
  library(pROC); library(lmerTest); library(vegan); library(irr); library(jsonlite)
})
dir <- "tests/fixtures/reference_r"
read <- function(name) read.csv(file.path(dir, paste0(name, ".csv")))
out <- list()

# --- AUC: DeLong variance and interval, paired DeLong test (pROC) ---------------------
d <- read("roc")
# pROC's variance on the logit scale (pROC itself gives the plain interval only)
logit_ci <- function(r) {
  a <- as.numeric(auc(r))
  plogis(qlogis(a) + c(-1, 1) * qnorm(0.975) * sqrt(var(r, method = "delong")) / (a * (1 - a)))
}
ra <- roc(d$y, d$score_a, levels = c(0, 1), direction = "<", quiet = TRUE)
rb <- roc(d$y, d$score_b, levels = c(0, 1), direction = "<", quiet = TRUE)
cia <- ci.auc(ra, method = "delong")
test <- roc.test(ra, rb, method = "delong", paired = TRUE)
out$roc <- list(
  auc_a = as.numeric(auc(ra)), var_a = var(ra, method = "delong"),
  ci_a = c(cia[1], cia[3]), ci_a_logit = logit_ci(ra), ci_b_logit = logit_ci(rb),
  auc_b = as.numeric(auc(rb)), var_b = var(rb, method = "delong"),
  paired_z = unname(test$statistic), paired_p = test$p.value,
  paired_ci = if (!is.null(test$conf.int)) as.numeric(test$conf.int) else NULL
)

# --- linear mixed model, Satterthwaite (lmerTest) ---------------------------------------
m <- read("mixed")
fit <- lmer(y ~ group + condition + (1 | person), data = m, REML = TRUE)
co <- summary(fit)$coefficients
vc <- as.data.frame(VarCorr(fit))
both <- contest(fit, L = rbind(c(0, 1, 0), c(0, 0, 1)), joint = TRUE)
out$mixed <- list(
  estimate = unname(co[, "Estimate"]), se = unname(co[, "Std. Error"]),
  df = unname(co[, "df"]), t = unname(co[, "t value"]), p = unname(co[, "Pr(>|t|)"]),
  var_person = vc$vcov[1], var_residual = vc$vcov[2],
  joint_F = both$`F value`, joint_df2 = both$DenDF, joint_p = both$`Pr(>F)`
)

# --- PERMANOVA and PERMDISP (vegan) -------------------------------------------------------
x <- read("multivariate")
X <- as.matrix(x[, -1]); g <- factor(x$group)
mv <- list()
for (metric in c("euclidean", "bray")) {
  D <- vegdist(X, method = metric)
  a <- adonis2(D ~ g, permutations = 0)
  bd <- betadisper(D, g, type = "centroid")
  mv[[metric]] <- list(
    pseudo_f = a$F[1], r2 = a$R2[1],
    distances = unname(bd$distances), permdisp_f = anova(bd)$`F value`[1]
  )
}
out$multivariate <- mv

# --- ICC with interval (irr) ---------------------------------------------------------------
v <- as.matrix(read("icc"))
ia <- icc(v, model = "twoway", type = "agreement", unit = "single")
ic <- icc(v, model = "twoway", type = "consistency", unit = "single")
out$icc <- list(
  agreement = c(ia$value, ia$lbound, ia$ubound),
  consistency = c(ic$value, ic$lbound, ic$ubound)
)

# --- Hodges-Lehmann estimates and intervals (wilcox.test) ----------------------------------
s <- read("shifts")
a <- na.omit(s$a); b <- na.omit(s$b); dd <- na.omit(s$d)
w2e <- wilcox.test(a, b, conf.int = TRUE, exact = TRUE)
w2n <- wilcox.test(a, b, conf.int = TRUE, exact = FALSE, correct = FALSE)
w1e <- wilcox.test(dd, conf.int = TRUE, exact = TRUE)
w1n <- wilcox.test(dd, conf.int = TRUE, exact = FALSE, correct = FALSE)
out$hodges_lehmann <- list(
  two_exact = c(unname(w2e$estimate), w2e$conf.int),
  two_normal = c(unname(w2n$estimate), w2n$conf.int),
  paired_exact = c(unname(w1e$estimate), w1e$conf.int),
  paired_normal = c(unname(w1n$estimate), w1n$conf.int)
)

# --- calibration intercept and slope (glm) --------------------------------------------------
cdat <- read("calibration")
lp <- qlogis(cdat$prob)
citl <- glm(y ~ 1 + offset(lp), family = binomial, data = cdat)
slope <- glm(y ~ lp, family = binomial, data = cdat)
out$calibration <- list(
  citl = unname(coef(citl)[1]), intercept = unname(coef(slope)[1]),
  slope = unname(coef(slope)[2])
)

out$versions <- list(
  R = R.version.string,
  packages = sapply(c("pROC", "lme4", "lmerTest", "vegan", "irr"),
                    function(p) as.character(packageVersion(p)), simplify = FALSE)
)
write_json(out, file.path(dir, "expected.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
cat("written", file.path(dir, "expected.json"), "\n")
