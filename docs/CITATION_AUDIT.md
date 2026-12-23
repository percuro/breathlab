# Citation audit (M24 part A, 2026-11-26)

Every source that the code or the docs marked **unverified** was looked up. A mark is
removed only when

- **R** - the bibliographic record (authors, journal, volume, first page or article
  number, year) was seen at Crossref, the publisher, JMLR or arXiv, **and** the title
  names the method the step attributes to the source (e.g. "Individual comparisons by
  ranking methods" for the Wilcoxon test), or
- **A** - the abstract (PubMed) states the specific claim made here.

A source whose record was seen but whose specific claim (a number, a range, a default)
was not is kept as **unverified** (status **R-**). Nothing in the analysis changed: no
default, threshold or computation depends on this audit. Lookups sent only the citation
text (Crossref API, PubMed E-utilities, publisher pages, web search), never project data.

## Corrected

| Where | Was | Now | Evidence |
|---|---|---|---|
| `ml/evaluate.py` (`cv_ci`), module note | Bates, Hastie, Tibshirani. J Am Stat Assoc 2023 | J Am Stat Assoc 2024;119:1434-45 (online 2023) | Crossref 10.1080/01621459.2023.2197686 |
| dev log M16 (clustered AUC) | Obuchowski 1998 | Obuchowski 1997, Biometrics 53:567 ("Nonparametric analysis of clustered ROC curve data"); the 1998 paper (Stat Methods Med Res 7:371) is on sample size | Crossref 10.2307/2533958, 10.1177/096228029800700405 |

## Mark removed (R or A)

| Source | Used for | Status |
|---|---|---|
| Wilcoxon 1945, Biometrics Bull 1:80 | Wilcoxon / Mann-Whitney test | R |
| Welch 1947, Biometrika 34:28 | Welch t-test | R |
| Wilson 1927, J Am Stat Assoc 22:209 | Wilson interval | R |
| Spearman 1904, Am J Psychol 15:72 | Spearman correlation | R |
| Kruskal & Wallis 1952, J Am Stat Assoc 47:583 | Kruskal-Wallis test | R |
| McNemar 1947, Psychometrika 12:153 | McNemar test | R |
| Holm 1979, Scand J Stat 6:65 | Holm adjustment | R (JSTOR 4615733) |
| Benjamini & Hochberg 1995, J R Stat Soc B 57:289 | FDR adjustment | R |
| Benjamini & Yekutieli 2001, Ann Stat 29:1165 | FDR under dependence | R |
| Dunn 1961, J Am Stat Assoc 56:52 | Bonferroni | R |
| Dunn 1964, Technometrics 6:241 | Dunn test | R |
| Cliff 1993, Psychol Bull 114:494 | Cliff's delta | R |
| Kendall & Babington Smith 1939, Ann Math Stat 10:275 | Kendall's W | R |
| Kerby 2014, Compr Psychol 3:11.IT.3.1 | rank-biserial correlation | R |
| Tomczak & Tomczak 2014, Trends Sport Sci 21:19 | epsilon squared | R (journal page) |
| Austin 2009, Stat Med 28:3083 | standardised mean difference | R |
| Satterthwaite 1946, Biometrics Bull 2:110 | degrees of freedom | R |
| Laird & Ware 1982, Biometrics 38:963 | linear mixed model | R |
| Hills & Armitage 1979, Br J Clin Pharmacol 8:7 | crossover analysis | R |
| Shrout & Fleiss 1979; McGraw & Wong 1996 | ICC forms | R |
| Koo & Li 2016, J Chiropr Med 15:155 | ICC bands (< 0.5, 0.5-0.75, 0.75-0.9, > 0.9) | A (PMID 27330520) |
| Bland & Altman 1986, Lancet; 1999, Stat Methods Med Res 8:135 | limits of agreement | R |
| DeLong et al. 1988, Biometrics 44:837; Sun & Xu 2014, IEEE SPL 21:1389 | AUC comparison, fast algorithm | R |
| Hanley & McNeil 1982, Radiology 143:29 | AUC and its SE | R |
| Brier 1950, Mon Weather Rev 78:1 | Brier score | R |
| Saito & Rehmsmeier 2015, PLoS ONE 10:e0118432 | precision-recall | R |
| Van Calster et al. 2019, BMC Med 17:230 | calibration (citation string) | R |
| Ojala & Garriga 2010, J Mach Learn Res 11:1833 | permutation test of a classifier | R (jmlr.org) |
| Phipson & Smyth 2010, Stat Appl Genet Mol Biol 9:39 | (b + 1) / (m + 1) | R |
| Varma & Simon 2006, BMC Bioinformatics 7:91 | nested CV | R |
| Cawley & Talbot 2010, J Mach Learn Res 11:2079 | selection bias | R (jmlr.org) |
| Krstajic et al. 2014, J Cheminform 6:10 | repeating the CV (setting text) | A (PMID 24678909) |
| Zou & Hastie 2005, J R Stat Soc B 67:301 | elastic net | R |
| Kingma & Ba, arXiv 1412.6980 | Adam | R (arXiv) |
| Collins et al. 2016, Stat Med 35:214 (citation string) | validation sample size | R |
| Riley et al. 2024, BMJ 384:e074821 | validation sample size | R |
| Collins et al. 2024, BMJ 385:e078378 | TRIPOD+AI | R |
| Bossuyt et al. 2015, BMJ 351:h5527 | STARD 2015 | R |
| Debray et al. 2015, J Clin Epidemiol 68:279 (citation string) | case mix | R |
| Albert & Anderson 1984, Biometrika 71:1 | no finite logistic slope under separation | R |
| Arulvasan et al. 2024, Metabolomics 20:102 | room-air criteria (section 2.4); internal-standard normalisation of breath TD-GC-MS (section 2.3) | full text seen (open access). The room-air step differs from the source (paired room-air value + 3 SD instead of the mean of all backgrounds + 3 SD, no fold difference, corrected p-values, AUC > 0.8 instead of >= 0.8); the step says so in its notes. Replaces Sysi-Aho et al. 2007 as the source of `features.internal_standard` |
| Anderson 2001, Austral Ecol 26:32; 2006, Biometrics 62:245; Anderson & Walsh 2013, Ecol Monogr 83:557 | PERMANOVA, PERMDISP | R |
| Rousseeuw & van Zomeren 1990; Rousseeuw & Van Driessen 1999 | robust distances, MCD | R |
| Leek et al. 2010, Nat Rev Genet 11:733 | batch effects | R |
| Ritchie et al. 2015, Nucleic Acids Res 43:e47 | limma | R |
| Dieterle et al. 2006, Anal Chem 78:4281 | PQN | R |
| van den Berg et al. 2006, BMC Genomics 7:142 | scaling | R |
| Lazic 2010, BMC Neurosci 11:5 | pseudo-replication | R |
| Weissgerber et al. 2015, PLoS Biol 13:e1002128 | show the data | R |
| Galesic et al. 2009, Health Psychol 28:210 | icon arrays | R |
| Kerr et al. 2014, Epidemiology 25:114 | critique of NRI | R |
| Wei et al. 2018, Sci Rep 8:663 | QRILC for left-censored values | A (PMID 29330539) |
| van den Dool & Kratz 1963, J Chromatogr 11:463 | linear retention index | R |
| Eilers 2004, Anal Chem 76:404; Bloemberg et al. 2010, Chemom Intell Lab Syst 104:65 | PTW (citation string) | R |

## Still unverified (with the reason)

| Source | Claim kept marked | Why |
|---|---|---|
| Eilers & Boelens 2005 (Leiden report) | p 0.001-0.1, lambda 1e2-1e9, 5-10 iterations | the report itself could not be opened; secondary sources differ (one names lambda 1e4-1e8). The values are help texts only - `lam` and `p` have no default |
| Bloemberg et al. 2010 / R package ptw | quadratic warp as the default | record seen, default not seen |
| Savorani et al. 2010 (icoshift) | start from the cross-correlation shift | record seen (J Magn Reson 202:190), method detail not seen |
| Bates et al. 2024 | CV intervals too narrow | record seen, abstract not seen |
| Probst et al. 2019, WIREs 9:e1301 | 500 trees, not tuned | record seen, claim not seen |
| Krstajic et al. 2014 (`final_fit`) | final model on all data | abstract covers repeated CV only |
| Van Calster et al. 2019 (DESIGN) | "calibration hierarchy" | the hierarchy may be Van Calster et al. 2016; to check |
| Debray et al. 2015 (DESIGN) | shifted mean -> calibration offset | specific claim not seen |
| Collins et al. 2016; Vergouwe et al. 2005 | 100 events and 100 non-events | number not seen |
| Hedges & Olkin 1985; Cramér 1946; Hastie et al. 2009 (ESL 7.10) | SE of g, Cramér's V, 5 / 10 folds | books, not looked up |
| Tibshirani 1996 (J R Stat Soc B 58:267); Parker et al. 2007 (BMC Bioinformatics 8:326) | lasso, below-chance AUC | not reached (Crossref rate limit) |
| Royston 2004, Steyerberg & Harrell 2016, Hines 1999, Marco & Gutierrez-Galvez 2012, Vautz 2009, Swann 2025, Broadhurst / Dunn QC values | see DESIGN | not reached or primary text not seen; Vautz 2009 is checked with M21 |
| ASTM E2077, Metabolomics Workbench, RO-Crate profile, Material Design, Okabe & Ito, vegan, LIBSVM guide, dl-4-tsc code | layouts, versions, defaults | standards, software and guides - not literature records |

## Reference values (M24 part A, second half; 2026-11-26)

`tests/test_reference_values.py`, besides the earlier reference tests (ICC on the
Shrout & Fleiss 1979 example with the pingouin intervals, the mixed model against
statsmodels REML, Wilson 8/10):

| Computation | Reference | Result |
|---|---|---|
| Bland-Altman bias, SD, CI of the bias | Bland & Altman 1986, PEFR data (17 subjects, published table): -2.1, 38.8, -22.0 to 17.8 | equal |
| CI of the limits of agreement | same paper, SE "about root(3 s^2/n)" = 16.3 | 16.4 (breathlab uses the formula of Bland & Altman 1999; the 1986 value is an approximation) |
| Wilson interval | statsmodels `proportion_confint(method="wilson")`, all k of n = 1, 5, 20, 263 | equal |
| Cramér's V | scipy `contingency.association` | equal |
| McNemar mid-p | statsmodels exact McNemar minus the point probability | equal (the symmetric case is 1 by definition; statsmodels caps the exact p at 1) |
| Hodges-Lehmann (two samples, paired) | median of pairwise differences / of Walsh averages | equal |
| Hedges' g | pooled t of scipy x sqrt(1/n1 + 1/n2) x J | equal |
| DeLong AUC with ties | Mann-Whitney U of scipy / (n1 n2) | equal |

Covered since M24 B (2026-11-27) against R 4.4.2 in a container (`tests/test_reference_r.py`,
`scripts/reference_r/`): DeLong variance and interval and the paired DeLong test (pROC),
Satterthwaite degrees of freedom and the joint F test in an unbalanced design (lmerTest),
PERMANOVA pseudo-F / R2 and PERMDISP distances / F with Euclidean and Bray-Curtis
distances (vegan), the ICC with its interval (irr), Hodges-Lehmann estimates and exact
intervals (wilcox.test), calibration intercept and slope (glm). Still not covered: the
Bonett-Wright interval (formula seen only in secondary copies; no R implementation used).

## Second audit and the reference register (R1, 2026-11-30)

Since R1 every source lives once in `src/breathlab/references.py` (key, printed text,
DOI, status, what the check saw). The first audit covered only sources that were marked
unverified; 26 cited sources had never been looked at. All of them, and the sources
added in R1, were looked up: the record at Crossref by citation text (JMLR at jmlr.org),
the abstract at Europe PMC or PubMed by DOI. Only the citation text or the DOI was sent.
The rule for removing a mark is the one above (R or A); the register's `seen` field
says which.

| Result | Sources |
|---|---|
| Record seen, title names the method (R) | Bauer 1972; Bonett & Wright 2000; Borras et al. 2015; Fagerland et al. 2013; Freeman 1989; Friedman 1937; Hand & Till 2001; Hedges 1981; Hodges & Lehmann 1963; Ismail Fawaz et al. 2019; Kim 2015; Kuznetsova et al. 2017; Lakens 2017; Ledoit & Wolf 2004; Luke 2017; Marco & Gutierrez-Galvez 2012; Nogueira et al. 2018 (jmlr.org); Savitzky & Golay 1964; Schulz et al. 2025; Smyth 2004; Steyerberg & Harrell 2016; Tibshirani et al. 2002; Wang et al. 2017; Do et al. 2018; Stein & Scott 1994; Sumner et al. 2007 |
| Abstract states the claim (A) | Bates et al. 2024 (the usual variance estimate of cross-validation is too small: the mark is removed); Collins et al. 2016 (a minimum of 100 events); Archer et al. 2021 (R2, calibration-in-the-large, calibration slope); Nygaard et al. 2016 (unbalanced batches); Royston et al. 2004 (internal-external cross-validation); Debray et al. 2015 (case mix); Simel et al. 1991 (intervals of likelihood ratios); Vickers & Elkin 2006 (net benefit); Steegen et al. 2016; Simonsohn et al. 2020 |
| New sources, checked | Breiman 2001 (random forest, R); Cortes & Vapnik 1995 (support vector machine, R); Wold et al. 2001 (PLS regression, R); van den Berg et al. 2006 (transformation and scaling, R, first audit); Yan et al. 2015 (eNose features from the response curve, A); Gutierrez-Osuna 2002 (machine olfaction review, R); Strobl et al. 2007 (importance of random forests, A); Christmann et al. 2022 (gc-ims-tools, the paper of the software, R) |
| Still unverified | Cramér 1946 and Hedges & Olkin 1985 (books: record seen, formula not); Eilers & Boelens 2005 (report could not be opened); Platt 1999 (book chapter, no record found at Crossref); Probst et al. 2019 (record seen, "500 trees, not tuned" not seen); Vautz et al. 2009 (record seen, the RIP-relative axis not seen) |
| Checked source, claim of this use not seen | Krstajic et al. 2014 for the final model on all data (`model.freeze`); Sumner et al. 2007 for the definition of the annotation levels (`explain.annotate`); Gutierrez-Osuna 2002 for the response as a ratio to the baseline (`enose.ratio`); Lazic 2010 for the mean of a person's repeats (`features.aggregate`); Breiman 2001 for the impurity importance (`explain.importance`) |

Seen in abstracts and not used by a step yet (they belong to defaults, R1 part 2):
Vergouwe et al. 2005 ("a minimum of 100 events and 100 nonevents", PMID 15845334);
Parker et al. 2007 (AUC below 0.5 on random data with pooled cross-validation, PMID
17764577); Tibshirani 1996 (record seen).

`tests/test_references.py` holds the last two rows as lists that may only shrink, and
the steps that still name no evidence (`gcms.bin`; `model.plsda`, which R2 removes).

## Third round (2026-11-30): sources for the default values

For every default without a published source a source was searched (abstracts at PubMed, Crossref
and jmlr.org).

| Value | Result |
|---|---|
| 5 outer / 5 inner folds | Molinaro, Simon & Pfeiffer 2005, Bioinformatics 21:3301 (A, PMID 15905277): "LOOCV, 5- and 10-fold CV, and the .632+ bootstrap have the lowest mean square error" in small studies with many features |
| repeating the outer split | Braga-Neto & Dougherty 2004, Bioinformatics 20:374 (A, PMID 14960464): cross-validation "displays excessive variance" in small samples; Krstajic et al. 2014 (A). No source for the number of repeats: asked |
| trees of a forest, not tuned | Probst & Boulesteix 2018, J Mach Learn Res 18(181) (A, jmlr.org): "setting T to a computationally feasible large number" |
| tuning a forest at all | Probst, Wright & Boulesteix 2019 (A, Crossref abstract): forests work "reasonably well with the default values of the hyperparameters", tuning can improve them. The mark is removed; the tuning grid itself has no source: asked |
| bootstrap resamples, permutations, prevalence share, top-k, bin width, window detection, grids | nothing found in the abstracts read: asked |
