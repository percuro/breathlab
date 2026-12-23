# Reference values from R for the comparison with public data sets
# (docs/VALIDATION_PUBLIC_DATA.md). Exports the data sets that come with R packages and
# computes every target that is not printed in a publication.
#
#   podman build -t breathlab-reference-public scripts/benchmarks/public
#   podman run --rm --network none -v "$HOME/data/breathlab/benchmarks":/data \
#     -v "$PWD/scripts/benchmarks/public":/scripts:ro breathlab-reference-public \
#     Rscript /scripts/reference.R /data
#
# Writes /data/r-packages/*.csv and /data/r-packages/reference.json, never the repository.
suppressPackageStartupMessages({
  library(jsonlite); library(pROC); library(lme4); library(lmerTest); library(vegan)
  library(limma); library(pamr); library(pls); library(dcurves)
})
root <- commandArgs(trailingOnly = TRUE)[1]
dir <- file.path(root, "r-packages")
dir.create(dir, showWarnings = FALSE)
save <- function(x, name) write.csv(x, file.path(dir, paste0(name, ".csv")), row.names = FALSE)
num <- function(x) as.numeric(x)
ref <- list()

# --- vegan: PERMANOVA and PERMDISP ----------------------------------------------------------
data(dune); data(dune.env); data(varespec)
save(cbind(Management = as.character(dune.env$Management), dune), "dune")
grazing <- c(rep("grazed", 16), rep("ungrazed", 8))  # example(betadisper)
save(cbind(grazing = grazing, varespec), "varespec")
one <- function(X, g, method) {
  D <- vegdist(X, method = method)
  a <- adonis2(D ~ g, permutations = 9999)
  b <- betadisper(D, factor(g), type = "centroid")
  list(F = a$F[1], R2 = a$R2[1], p = a$`Pr(>F)`[1], disp_F = anova(b)$`F value`[1],
       disp_distances = num(b$distances),
       disp_F_median = anova(betadisper(D, factor(g)))$`F value`[1])
}
set.seed(1)
ref$dune_bray <- one(dune, dune.env$Management, "bray")
ref$dune_euclidean <- one(dune, dune.env$Management, "euclidean")
ref$varespec_bray <- one(varespec, grazing, "bray")

# --- pROC: AUC, DeLong, paired DeLong, several classes ----------------------------------------
data(aSAH)
save(aSAH, "aSAH")
y <- as.integer(aSAH$outcome == "Poor")
roc1 <- function(x) roc(y, num(x), levels = c(0, 1), direction = "<", quiet = TRUE)
for (v in c("s100b", "ndka", "wfns")) {
  r <- roc1(aSAH[[v]]); ci <- ci.auc(r, method = "delong")
  a <- num(auc(r)); s <- sqrt(var(r, method = "delong"))
  # pROC's variance on the logit scale (pROC itself gives the plain interval only)
  logit <- plogis(qlogis(a) + c(-1, 1) * qnorm(0.975) * s / (a * (1 - a)))
  ref[[paste0("asah_", v)]] <- list(auc = a, var = var(r, method = "delong"),
                                    low = ci[1], high = ci[3],
                                    logit_low = logit[1], logit_high = logit[2])
}
t <- roc.test(roc1(aSAH$s100b), roc1(aSAH$wfns), method = "delong", paired = TRUE)
ref$asah_paired <- list(z = num(t$statistic), p = t$p.value, conf = num(t$conf.int))
# iris: leave-one-out class probabilities of LDA -> Hand & Till
prob <- MASS::lda(Species ~ Sepal.Length + Sepal.Width, iris, CV = TRUE)$posterior
save(data.frame(Species = iris$Species, prob, check.names = FALSE), "iris_lda")
ref$iris_hand_till <- list(auc = num(multiclass.roc(iris$Species, prob)$auc))

# --- lmerTest: random intercept, Satterthwaite -------------------------------------------------
data(sleepstudy); data(Dyestuff); data(Dyestuff2); Orthodont <- as.data.frame(nlme::Orthodont)
holes <- seq(3, 180, by = 7)  # an unbalanced version: every seventh row left out
save(sleepstudy, "sleepstudy"); save(Dyestuff, "Dyestuff"); save(Dyestuff2, "Dyestuff2")
save(Orthodont, "Orthodont")
effect <- function(fit, k) {
  co <- summary(fit)$coefficients[k, ]; v <- as.data.frame(VarCorr(fit))$vcov
  list(effect = co[["Estimate"]], se = co[["Std. Error"]], df = co[["df"]], t = co[["t value"]],
       p = co[["Pr(>|t|)"]], var_person = v[1], var_residual = v[2])
}
ref$sleepstudy <- effect(lmerTest::lmer(Reaction ~ Days + (1 | Subject), sleepstudy), 2)
ref$sleepstudy_holes <- effect(
  lmerTest::lmer(Reaction ~ Days + (1 | Subject), sleepstudy[-holes, ]), 2)
ref$dyestuff <- effect(lmerTest::lmer(Yield ~ 1 + (1 | Batch), Dyestuff), 1)
ref$dyestuff2 <- effect(lmerTest::lmer(Yield ~ 1 + (1 | Batch), Dyestuff2), 1)
course <- function(d) {
  d$g <- as.integer(d$Sex == "Male"); d$time <- factor(d$age)
  fit <- lmerTest::lmer(distance ~ g * time + (1 | Subject), d)
  L <- rbind(c(0,0,0,0,0,1,0,0), c(0,0,0,0,0,0,1,0), c(0,0,0,0,0,0,0,1))
  f <- contest(fit, L, joint = TRUE)
  points <- lapply(0:3, function(j) {
    l <- c(0,1,0,0,0,0,0,0); if (j > 0) l[5 + j] <- 1
    r <- contest1D(fit, l); list(diff = r$Estimate, se = r$`Std. Error`, df = r$df, p = r$`Pr(>|t|)`)
  })
  list(F = f$`F value`, df1 = f$NumDF, df2 = f$DenDF, p = f$`Pr(>F)`,
       diff = sapply(points, `[[`, "diff"), p_time = sapply(points, `[[`, "p"))
}
ref$orthodont <- course(Orthodont)
ref$orthodont_holes <- course(Orthodont[-seq(4, 108, by = 9), ])
ref$satterthwaite_f_df <- list(
  source = deparse(getFromNamespace("get_Fstat_ddf", "lmerTest")))

# --- R stats: rank tests, tables, intervals ----------------------------------------------------
x <- c(1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30)  # example(wilcox.test)
z <- c(0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29)
w <- wilcox.test(x, z, paired = TRUE, conf.int = TRUE)
ref$depression <- list(p = w$p.value, shift = num(w$estimate), conf = num(w$conf.int),
                       V = num(w$statistic))
save(data.frame(x = x, y = z), "depression")
xt <- c(0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46)
yt <- c(1.15, 0.88, 0.90, 0.74, 1.21)
w <- wilcox.test(xt, yt, conf.int = TRUE); a <- wilcox.test(xt, yt, exact = FALSE)
ref$permeability <- list(U = num(w$statistic), p_exact = w$p.value, p_normal = a$p.value,
                         shift = num(w$estimate), conf = num(w$conf.int))
save(PlantGrowth, "PlantGrowth")  # 10 and 10 values without ties
w <- with(PlantGrowth, wilcox.test(weight[group == "ctrl"], weight[group == "trt2"],
                                   conf.int = TRUE))
ref$plant_growth <- list(shift = num(w$estimate), conf = num(w$conf.int))
oz <- na.omit(airquality[, c("Ozone", "Solar.R", "Wind", "Temp", "Month")])
save(airquality, "airquality")
two <- subset(airquality, Month %in% c(5, 8) & !is.na(Ozone))
w <- wilcox.test(two$Ozone[two$Month == 5], two$Ozone[two$Month == 8], exact = FALSE)
ref$ozone_two <- list(U = num(w$statistic), p = w$p.value)
o1 <- airquality[!is.na(airquality$Ozone), ]
k <- kruskal.test(Ozone ~ Month, o1)
ref$ozone_kruskal <- list(H = num(k$statistic), p = k$p.value,
                          epsilon2 = num(k$statistic) / (nrow(o1) - 1))
sink(tempfile())
d <- dunn.test::dunn.test(o1$Ozone, o1$Month, method = "none", altp = TRUE)
sink()
ref$ozone_dunn <- list(pairs = d$comparisons, z = d$Z, p = d$altP,
                       p_holm = p.adjust(d$altP, "holm"))
rounding <- matrix(c(5.40, 5.50, 5.55, 5.85, 5.70, 5.75, 5.20, 5.60, 5.50, 5.55, 5.50, 5.40,
  5.90, 5.85, 5.70, 5.45, 5.55, 5.60, 5.40, 5.40, 5.35, 5.45, 5.50, 5.35, 5.25, 5.15, 5.00,
  5.85, 5.80, 5.70, 5.25, 5.20, 5.10, 5.65, 5.55, 5.45, 5.60, 5.35, 5.45, 5.05, 5.00, 4.95,
  5.50, 5.50, 5.40, 5.45, 5.55, 5.50, 5.55, 5.55, 5.35, 5.45, 5.50, 5.55, 5.50, 5.45, 5.25,
  5.65, 5.60, 5.40, 5.70, 5.65, 5.55, 6.30, 6.30, 6.25), nrow = 22, byrow = TRUE,
  dimnames = list(1:22, c("Round Out", "Narrow Angle", "Wide Angle")))  # example(friedman.test)
f <- friedman.test(rounding)
save(data.frame(runner = 1:22, rounding, check.names = FALSE), "rounding_times")
ref$rounding <- list(chi2 = num(f$statistic), p = f$p.value,
                     W = num(f$statistic) / (22 * 2))
s <- t.test(extra ~ group, sleep)
g1 <- sleep$extra[sleep$group == 1]; g2 <- sleep$extra[sleep$group == 2]
sp <- sqrt((var(g1) + var(g2)) / 2); J <- 1 - 3 / (4 * 20 - 9)
save(sleep, "sleep")
ref$sleep_welch <- list(p = s$p.value, hedges_g = (mean(g1) - mean(g2)) / sp * J)
r <- suppressWarnings(cor.test(oz$Ozone, oz$Temp, method = "spearman", exact = FALSE))
rr <- function(v, D) residuals(lm(rank(v) ~ D))
pr <- cor(rr(oz$Ozone, cbind(oz$Wind, oz$Solar.R)), rr(oz$Temp, cbind(oz$Wind, oz$Solar.R)))
dfp <- nrow(oz) - 2 - 2
ref$ozone_spearman <- list(rho = num(r$estimate), p = r$p.value, partial = pr,
                           p_partial = 2 * pt(-abs(pr * sqrt(dfp / (1 - pr^2))), dfp))
lines <- utils::example("ci.spear", package = "statpsych", character.only = TRUE,
                        give.lines = TRUE)
shown <- NULL  # the printed example, computed again
suppressPackageStartupMessages(library(statpsych))
for (e in parse(text = lines)) shown <- eval(e)
ref$ci_spear_example <- list(values = num(shown), columns = colnames(shown))
b <- 86; n <- 86 + 150  # example(mcnemar.test), Agresti (1990) p. 350
ref$approval <- list(mid_p = 2 * pbinom(b, n, 0.5) - dbinom(b, n, 0.5))
hs <- margin.table(HairEyeColor, c(1, 3)); cs <- chisq.test(hs, correct = FALSE)
ref$hair_sex <- list(p = cs$p.value, V = sqrt(num(cs$statistic) / sum(hs)))
convictions <- matrix(c(2, 10, 15, 3), nrow = 2)  # example(fisher.test)
ref$convictions <- list(p = fisher.test(convictions)$p.value)

# --- ICC (Shrout & Fleiss 1979, table 2) --------------------------------------------------------
sf <- matrix(c(9,2,5,8, 6,1,3,2, 8,4,6,8, 7,1,2,6, 10,5,6,9, 6,2,4,7), 6, byrow = TRUE)
icc <- function(type) {
  i <- irr::icc(sf, model = "twoway", type = type, unit = "single")
  c(i$value, i$lbound, i$ubound)
}
save(as.data.frame(sf), "shrout_fleiss")
ref$shrout_fleiss <- list(agreement = icc("agreement"), consistency = icc("consistency"))

# --- limma: moderated t, one factor and with covariates ---------------------------------------
moderated <- function(E, design, coef, rows) {
  fit <- lmFit(E, design); eb <- eBayes(fit)
  s <- list(prior_df = eb$df.prior[1], prior_var = eb$s2.prior[1], df_total = eb$df.total[1],
            rows = rows, effect = num(eb$coefficients[rows, coef]),
            se = num((eb$stdev.unscaled[, coef] * sqrt(eb$s2.post))[rows]),
            t = num(eb$t[rows, coef]), p = num(eb$p.value[rows, coef]),
            significant = sum(p.adjust(eb$p.value[, coef], "BH") < 0.05),
            p_ordinary = num((2 * pt(-abs(fit$coefficients[, coef] /
              (fit$stdev.unscaled[, coef] * fit$sigma)), fit$df.residual))[rows]))
  list(summary = s, all = data.frame(effect = eb$coefficients[, coef], t = eb$t[, coef],
       p = eb$p.value[, coef], q = p.adjust(eb$p.value[, coef], "BH")))
}
data(golub, package = "multtest")
colnames(golub) <- NULL
save(data.frame(class = golub.cl, t(golub)), "golub")
m <- moderated(golub, cbind(1, golub.cl), 2, seq(1, 3051, by = 150))
ref$golub <- m$summary; save(m$all, "golub_limma")
sac <- file.path(root, "sacurine", "ropls", "inst", "extdata")
S <- as.matrix(read.delim(file.path(sac, "sacurine_dataMatrix.tsv"), row.names = 1,
                          check.names = FALSE))
info <- read.delim(file.path(sac, "sacurine_sampleMetadata.tsv"), row.names = 1)
if (!identical(colnames(S), rownames(info))) S <- t(S)
stopifnot(identical(colnames(S), rownames(info)))
male <- as.integer(info$gender == "M")
save(data.frame(male = male, age = info$age, bmi = info$bmi, t(S), check.names = FALSE),
     "sacurine")
m <- moderated(S,  # the file holds log10 intensities
                cbind(1, male, info$age, info$bmi), 2, seq(1, nrow(S), by = 9))
ref$sacurine_adjusted <- m$summary; save(m$all, "sacurine_limma")
sp <- apply(S, 1, function(v) suppressWarnings(
  cor.test(v, info$age, method = "spearman", exact = FALSE))[c("estimate", "p.value")])
ref$sacurine_age <- list(rho = num(sapply(sp, `[[`, "estimate")),
                         p = num(sapply(sp, `[[`, "p.value")))
w <- apply(S, 1, function(v) wilcox.test(v[male == 1], v[male == 0], exact = FALSE)$p.value)
ref$sacurine_gender <- list(p = num(w), q = num(p.adjust(w, "BH")),
                            significant = sum(p.adjust(w, "BH") < 0.05))
# a constant row among the features: how limma treats a variance of zero
con <- rbind(golub, 1)
mc <- suppressWarnings(eBayes(lmFit(con, cbind(1, golub.cl))))
ref$golub_constant <- list(prior_df = mc$df.prior[1], prior_var = mc$s2.prior[1])
few <- golub[1:12, ]; me <- eBayes(lmFit(few, cbind(1, golub.cl)))
ref$golub_twelve <- list(prior_df = me$df.prior[1], prior_var = me$s2.prior[1],
                         df_total = me$df.total[1], p = num(me$p.value[, 2]))
ref$limma_prior_source <- deparse(limma::fitFDist)

# --- pamr: nearest shrunken centroids -----------------------------------------------------------
Khan <- ISLR2::Khan
save(data.frame(class = c(Khan$ytrain, Khan$ytest), part = rep(c("train", "test"), c(63, 20)),
                rbind(Khan$xtrain, Khan$xtest)), "khan")
sink(tempfile())
tr <- pamr.train(list(x = t(Khan$xtrain), y = factor(Khan$ytrain)))
sink()
within <- sapply(1:4, function(k) rowSums((t(Khan$xtrain)[, Khan$ytrain == k] -
  rowMeans(t(Khan$xtrain)[, Khan$ytrain == k]))^2))
s <- sqrt(rowSums(within) / (63 - 4)); n.k <- num(table(Khan$ytrain))
centre <- sapply(1:4, function(k) rowMeans(t(Khan$xtrain)[, Khan$ytrain == k]))
d <- (centre - colMeans(Khan$xtrain)) / outer(s + median(s), sqrt(1 / n.k - 1 / 63))
nsc <- list()
for (q in c(0, 0.5, 0.9, 0.99)) {
  delta <- if (q == 0) 0 else num(quantile(abs(d), q))
  sink(tempfile())
  fit <- pamr.train(list(x = t(Khan$xtrain), y = factor(Khan$ytrain)), threshold = delta)
  sink()
  post <- pamr.predict(fit, t(Khan$xtest), threshold = delta, type = "posterior")
  nsc[[paste0("q", q)]] <- list(delta = delta, genes = fit$nonzero[1],
    errors = sum(num(pamr.predict(fit, t(Khan$xtest), threshold = delta)) != Khan$ytest),
    posterior = num(post))
}
ref$khan <- nsc
ref$pamr_mk_source <- grep("1/n|mk", deparse(getFromNamespace("nsc", "pamr")), value = TRUE)

# --- pls: scaled PLS regression -----------------------------------------------------------------
data(gasoline); data(yarn)
save(data.frame(octane = gasoline$octane, unclass(gasoline$NIR), check.names = FALSE), "gasoline")
save(data.frame(density = yarn$density, train = yarn$train, unclass(yarn$NIR),
                check.names = FALSE), "yarn")
plsfit <- function(X, y, Xn, yn) {
  X <- unclass(X); Xn <- unclass(Xn)
  fit <- plsr(y ~ X, ncomp = 5, scale = TRUE, method = "oscorespls")
  P <- predict(fit, newdata = list(X = Xn), ncomp = 1:5)[, 1, ]
  list(rmsep = sqrt(colMeans((P - yn)^2)), pred3 = num(P[, 3]))
}
ref$gasoline <- plsfit(gasoline$NIR[1:50, ], gasoline$octane[1:50], gasoline$NIR[51:60, ],
                       gasoline$octane[51:60])
ref$yarn <- plsfit(yarn$NIR[yarn$train, ], yarn$density[yarn$train], yarn$NIR[!yarn$train, ],
                   yarn$density[!yarn$train])

# --- dcurves: net benefit; glm: calibration -------------------------------------------------------
b <- as.data.frame(dcurves::df_binary)[, c("cancer", "cancerpredmarker", "famhistory", "age")]
b$cancer <- as.integer(b$cancer)
save(b, "df_binary")
th <- c(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35)
nb <- as.data.frame(dca(cancer ~ cancerpredmarker, b, thresholds = th)$dca)
lp <- qlogis(b$cancerpredmarker)
cal <- coef(glm(b$cancer ~ lp, family = binomial))
ref$df_binary <- list(thresholds = th, model = nb$net_benefit[nb$variable == "cancerpredmarker"],
  all = nb$net_benefit[nb$variable == "all"], slope = cal[[2]], intercept = cal[[1]],
  citl = coef(glm(b$cancer ~ offset(lp), family = binomial))[[1]],
  brier = mean((b$cancer - b$cancerpredmarker)^2))

# --- stabm: stability of a selection ---------------------------------------------------------------
set.seed(7); sel <- lapply(1:12, function(i) sort(unique(c(1:4, sample(5:40, 6)))))
ref$stability <- list(selections = sel, features = 40,
                      phi = stabm::stabilityNogueira(sel, p = 40))

# --- pmp: PQN, RSD of the QC samples ---------------------------------------------------------------
suppressPackageStartupMessages(library(pmp))
data(MTBLS79)
M <- SummarizedExperiment::assay(MTBLS79)
meta <- as.data.frame(SummarizedExperiment::colData(MTBLS79))
save(data.frame(sample = colnames(M), meta, t(M), check.names = FALSE), "mtbls79")
full <- M[rowSums(is.na(M)) == 0, ]
pq <- pqn_normalisation(full, classes = meta$Class, qc_label = "QC")
ref$mtbls79_pqn <- list(features = nrow(full), factor = num((full / pq)[1, ]))
fl <- filter_peaks_by_rsd(M, max_rsd = 30, classes = meta$Class, qc_label = "QC",
                          remove_peaks = FALSE)
rsd <- attributes(fl)$flags
ref$mtbls79_rsd <- list(names = colnames(rsd), rsd = num(rsd[, 1]), kept = sum(rsd[, 2]))
ref$pqn_source <- deparse(pqn_normalisation)

# --- ptw, MetaboCoreUtils: baseline, alignment, retention index --------------------------------
suppressPackageStartupMessages(library(ptw))
data(gaschrom)
save(as.data.frame(t(gaschrom)), "gaschrom")
at <- seq(1, 5000, by = 100)
ref$gaschrom_baseline <- list(at = at, z = num(asysm(gaschrom[1, ], lambda = 1e7, p = 0.001,
                                                    maxit = 50)[at]))
al <- ptw(gaschrom[1, ], gaschrom[16, ], init.coef = c(0, 1, 0), optim.crit = "RMS")
wa <- num(al$warped.sample); ok <- !is.na(wa)
ref$gaschrom_align <- list(before = cor(gaschrom[1, ], gaschrom[16, ]),
                           after = cor(gaschrom[1, ok], wa[ok]))
alkanes <- data.frame(rtime = c(120, 185, 262, 349, 441), rindex = seq(800, 1200, 100))
rt <- c(130, 200.5, 262, 300, 440)
ref$retention_index <- list(alkane_rt = alkanes$rtime, rt = rt,
                            ri = num(MetaboCoreUtils::indexRtime(rt, alkanes)))

packages <- c("vegan", "pROC", "lme4", "lmerTest", "limma", "pamr", "pls", "dcurves", "stabm",
              "pmp", "ptw", "MetaboCoreUtils", "irr", "dunn.test", "ISLR2", "multtest")
ref$versions <- c(R = R.version.string,
                  sapply(packages, function(p) as.character(packageVersion(p))))
ref$versions <- as.list(ref$versions)
write_json(ref, file.path(dir, "reference.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("written:", length(ref), "blocks\n")
