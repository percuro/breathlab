"""Reference register (dev log R1): every source breathlab names, once.

The evidence rule (2026-11-30): everything breathlab can do is *backed or
labelled*. A method or a default names

- checked literature (``verified``): the bibliographic record was seen and its title
  names the method, or the abstract or full text states the claim (``seen`` says which;
  the audit is ``docs/CITATION_AUDIT.md``),
- a named standard or guideline (``standard``),
- a named open implementation whose behaviour is followed (``software``), or
- breathlab itself (``own``): a method or default of breathlab without a published source.

``unverified`` marks a source that has not been checked yet; it is printed as
"[unverified]" wherever the source appears. A step may also use a verified source for a
specific claim that was not seen in it (``Evidence.claim``); that use is printed as
unverified as well. ``tests/test_references.py`` keeps the list of both.

Steps name their sources by key (``Step.evidence``); texts, the methods section and
``references.bib`` are built from this register, so a source is written in one place.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Status = Literal["verified", "standard", "software", "own", "unverified"]
UNVERIFIED = "[unverified]"


@dataclass(frozen=True)
class Reference:
    text: str  # as printed
    status: Status
    doi: str = ""
    seen: str = ""  # what the check saw: record, abstract, full text, page of the standard


@dataclass(frozen=True)
class Evidence:
    """One use of a source: with a note on how it is used, or with a specific claim of
    this use that has not been seen in the source yet."""

    key: str
    note: str = ""
    claim: str = ""


def reference(key: str) -> Reference:
    try:
        return REFERENCES[key]
    except KeyError:
        raise KeyError(f"no reference '{key}' in the register (breathlab/references.py)") from None


def cite(source: str | Evidence, note: str = "") -> str:
    """The printed form of a source: its text, the note of this use, and the mark for
    what has not been checked."""
    use = source if isinstance(source, Evidence) else Evidence(source, note)
    ref = reference(use.key)
    text = ref.text
    if use.note:
        text += f" [{use.note}]"
    if ref.status == "unverified":
        text += f" {UNVERIFIED}"
    elif use.claim:
        text += f" [unverified: {use.claim}]"
    return text


def cited(evidence: Iterable[str | Evidence]) -> tuple[str, ...]:
    return tuple(cite(item) for item in evidence)


def key_of(printed: str) -> str | None:
    """The key of a printed source (the longest reference text it starts with)."""
    best = None
    for key, ref in REFERENCES.items():
        if printed.startswith(ref.text) and (best is None or len(ref.text) > len(best[1])):
            best = (key, ref.text)
    return best[0] if best else None


def _v(text: str, doi: str = "", seen: str = "record") -> Reference:
    return Reference(text, "verified", doi, seen)


def _u(text: str, doi: str = "", seen: str = "") -> Reference:
    return Reference(text, "unverified", doi, seen)


# "record": authors, journal, volume, first page or article number and year were seen
# (Crossref, the publisher, JMLR or arXiv) and the title names the method the source is
# used for. "abstract" / "full text": the claim itself was read there.
REFERENCES: dict[str, Reference] = {
    # --- tests, effect sizes, multiple testing --------------------------------------------
    "wilcoxon1945": _v("Wilcoxon F. Biometrics Bull 1945;1:80-3", "10.2307/3001968"),
    "welch1947": _v("Welch BL. Biometrika 1947;34:28-35", "10.1093/biomet/34.1-2.28"),
    "kruskal1952": _v(
        "Kruskal WH, Wallis WA. J Am Stat Assoc 1952;47:583-621", "10.1080/01621459.1952.10483441"
    ),
    "dunn1964": _v("Dunn OJ. Technometrics 1964;6:241-52", "10.1080/00401706.1964.10490181"),
    "friedman1937": _v(
        "Friedman M. J Am Stat Assoc 1937;32:675-701", "10.1080/01621459.1937.10503522"
    ),
    "kendall1939": _v(
        "Kendall MG, Babington Smith B. Ann Math Stat 1939;10:275-87", "10.1214/aoms/1177732186"
    ),
    "hodges1963": _v(
        "Hodges JL, Lehmann EL. Ann Math Stat 1963;34:598-611", "10.1214/aoms/1177704172"
    ),
    "bauer1972": _v("Bauer DF. J Am Stat Assoc 1972;67:687-90", "10.1080/01621459.1972.10481279"),
    "spearman1904": _v("Spearman C. Am J Psychol 1904;15:72-101", "10.2307/1412159"),
    "bonett2000": _v("Bonett DG, Wright TA. Psychometrika 2000;65:23-8", "10.1007/bf02294183"),
    "kim2015": _v("Kim S. Commun Stat Appl Methods 2015;22:665-74", "10.5351/csam.2015.22.6.665"),
    "benjamini1995": _v(
        "Benjamini Y, Hochberg Y. J R Stat Soc B 1995;57:289-300",
        "10.1111/j.2517-6161.1995.tb02031.x",
    ),
    "benjamini2001": _v(
        "Benjamini Y, Yekutieli D. Ann Stat 2001;29:1165-88", "10.1214/aos/1013699998"
    ),
    "holm1979": _v("Holm S. Scand J Stat 1979;6:65-70", seen="record (JSTOR 4615733)"),
    "dunn1961": _v("Dunn OJ. J Am Stat Assoc 1961;56:52-64", "10.1080/01621459.1961.10482090"),
    "austin2009": _v("Austin PC. Stat Med 2009;28:3083-107", "10.1002/sim.3697"),
    "cliff1993": _v("Cliff N. Psychol Bull 1993;114:494-509", "10.1037/0033-2909.114.3.494"),
    "tomczak2014": _v(
        "Tomczak M, Tomczak E. Trends Sport Sci 2014;21:19-25", seen="record (journal page)"
    ),
    "kerby2014": _v("Kerby DS. Compr Psychol 2014;3:11.IT.3.1", "10.2466/11.it.3.1"),
    "hedges1981": _v("Hedges LV. J Educ Stat 1981;6:107-28", "10.2307/1164588"),
    "hedges1985": _u(
        "Hedges LV, Olkin I. Statistical Methods for Meta-Analysis. 1985",
        seen="book; the record was seen, the formula was not",
    ),
    "cramer1946": _u(
        "Cramer H. Mathematical Methods of Statistics. 1946",
        "10.1515/9781400883868",
        "book; the record was seen, the formula was not",
    ),
    "lakens2017": _v(
        "Lakens D. Soc Psychol Personal Sci 2017;8:355-62", "10.1177/1948550617697177"
    ),
    "nogueira2018": _v(
        "Nogueira S, Sechidis K, Brown G. J Mach Learn Res 2018;18(174):1-54",
        seen="record (jmlr.org)",
    ),
    # --- mixed models, crossover ----------------------------------------------------------
    "laird1982": _v("Laird NM, Ware JH. Biometrics 1982;38:963-74", "10.2307/2529876"),
    "luke2017": _v("Luke SG. Behav Res Methods 2017;49:1494-502", "10.3758/s13428-016-0809-y"),
    "kuznetsova2017": _v(
        "Kuznetsova A, Brockhoff PB, Christensen RHB. J Stat Softw 2017;82(13)",
        "10.18637/jss.v082.i13",
    ),
    "satterthwaite1946": _v("Satterthwaite FE. Biometrics Bull 1946;2:110-4", "10.2307/3002019"),
    "hills1979": _v(
        "Hills M, Armitage P. Br J Clin Pharmacol 1979;8:7-20",
        "10.1111/j.1365-2125.1979.tb05903.x",
    ),
    "freeman1989": _v("Freeman PR. Stat Med 1989;8:1421-32", "10.1002/sim.4780081202"),
    # --- multivariate structure, outliers, batch ------------------------------------------
    "anderson2001": _v(
        "Anderson MJ. Austral Ecol 2001;26:32-46", "10.1111/j.1442-9993.2001.01070.pp.x"
    ),
    "anderson2006": _v(
        "Anderson MJ. Biometrics 2006;62:245-53", "10.1111/j.1541-0420.2005.00440.x"
    ),
    "anderson2013": _v("Anderson MJ, Walsh DCI. Ecol Monogr 2013;83:557-74", "10.1890/12-2010.1"),
    "phipson2010": _v(
        "Phipson B, Smyth GK. Stat Appl Genet Mol Biol 2010;9:39", "10.2202/1544-6115.1585"
    ),
    "vegan": _u(
        "Oksanen J et al. vegan: Community Ecology Package (R package)",
        seen="the package documentation was not looked up",
    ),
    "leek2010": _v("Leek JT et al. Nat Rev Genet 2010;11:733-9", "10.1038/nrg2825"),
    "rousseeuw1990": _v(
        "Rousseeuw PJ, Van Zomeren BC. J Am Stat Assoc 1990;85:633-9",
        "10.1080/01621459.1990.10474920",
    ),
    "rousseeuw1999": _v(
        "Rousseeuw PJ, Van Driessen K. Technometrics 1999;41:212-23",
        "10.1080/00401706.1999.10485670",
    ),
    "smyth2004": _v("Smyth GK. Stat Appl Genet Mol Biol 2004;3:Article3", "10.2202/1544-6115.1027"),
    "ritchie2015": _v("Ritchie ME et al. Nucleic Acids Res 2015;43:e47", "10.1093/nar/gkv007"),
    "nygaard2016": _v(
        "Nygaard V, Rodland EA, Hovig E. Biostatistics 2016;17:29-39",
        "10.1093/biostatistics/kxv027",
        "abstract: batch adjustment with unbalanced groups induces false differences",
    ),
    # --- agreement of repeats -------------------------------------------------------------
    "shrout1979": _v(
        "Shrout PE, Fleiss JL. Psychol Bull 1979;86:420-8", "10.1037/0033-2909.86.2.420"
    ),
    "mcgraw1996": _v(
        "McGraw KO, Wong SP. Psychol Methods 1996;1:30-46", "10.1037/1082-989x.1.1.30"
    ),
    "koo2016": _v(
        "Koo TK, Li MY. J Chiropr Med 2016;15:155-63",
        "10.1016/j.jcm.2016.02.012",
        "abstract (PMID 27330520)",
    ),
    "bland1986": _v(
        "Bland JM, Altman DG. Lancet 1986;1(8476):307-10", "10.1016/s0140-6736(86)90837-8"
    ),
    "bland1999": _v(
        "Bland JM, Altman DG. Stat Methods Med Res 1999;8:135-60", "10.1191/096228099673819272"
    ),
    # --- performance of a model -----------------------------------------------------------
    "hanley1982": _v(
        "Hanley JA, McNeil BJ. Radiology 1982;143:29-36", "10.1148/radiology.143.1.7063747"
    ),
    "delong1988": _v(
        "DeLong ER, DeLong DM, Clarke-Pearson DL. Biometrics 1988;44:837-45", "10.2307/2531595"
    ),
    "sun2014": _v(
        "Sun X, Xu W. IEEE Signal Process Lett 2014;21:1389-93", "10.1109/lsp.2014.2337313"
    ),
    "obuchowski2002": _v(
        "Obuchowski NA, Lieber ML. Acad Radiol 2002;9:526-30",
        "10.1016/s1076-6332(03)80329-x",
        "abstract: for an AUC of 1 neither asymptotic nor resampling methods give a "
        "standard error or a lower bound",
    ),
    "qin2008": _v(
        "Qin G, Hotilovac L. Stat Methods Med Res 2008;17:207-21",
        "10.1177/0962280207087173",
        "abstract: compares intervals of the AUC, names no best one; full text not read",
    ),
    "kottas2014": _v(
        "Kottas M, Kuss O, Zapf A. BMC Med Res Methodol 2014;14:26",
        "10.1186/1471-2288-14-26",
        "abstract: the plain Wald interval is poor in small samples, recommends a modified "
        "one (not used here); full text not read",
    ),
    "hand2001": _v("Hand DJ, Till RJ. Mach Learn 2001;45:171-86", "10.1023/a:1010920819831"),
    "wilson1927": _v("Wilson EB. J Am Stat Assoc 1927;22:209-12", "10.1080/01621459.1927.10502953"),
    "simel1991": _v(
        "Simel DL, Samsa GP, Matchar DB. J Clin Epidemiol 1991;44:763-70",
        "10.1016/0895-4356(91)90128-v",
        "abstract (PMID 1941027): confidence intervals of likelihood ratios",
    ),
    "mcnemar1947": _v("McNemar Q. Psychometrika 1947;12:153-7", "10.1007/bf02295996"),
    "fagerland2013": _v(
        "Fagerland MW, Lydersen S, Laake P. BMC Med Res Methodol 2013;13:91",
        "10.1186/1471-2288-13-91",
    ),
    "brier1950": _v(
        "Brier GW. Mon Weather Rev 1950;78:1-3",
        "10.1175/1520-0493(1950)078<0001:vofeit>2.0.co;2",
    ),
    "vancalster2019": _v("Van Calster B et al. BMC Med 2019;17:230", "10.1186/s12916-019-1466-7"),
    "saito2015": _v(
        "Saito T, Rehmsmeier M. PLoS ONE 2015;10:e0118432", "10.1371/journal.pone.0118432"
    ),
    "vickers2006": _v(
        "Vickers AJ, Elkin EB. Med Decis Making 2006;26:565-74",
        "10.1177/0272989x06295361",
        "abstract (PMID 17099194): net benefit over threshold probabilities",
    ),
    "ojala2010": _v(
        "Ojala M, Garriga GC. J Mach Learn Res 2010;11:1833-63", seen="record (jmlr.org)"
    ),
    "bates2024": _v(
        "Bates S, Hastie T, Tibshirani R. J Am Stat Assoc 2024;119:1434-45",
        "10.1080/01621459.2023.2197686",
        "abstract: the usual variance estimate of cross-validation is too small",
    ),
    "parker2007": _v(
        "Parker BJ, Gunter S, Bedo J. BMC Bioinformatics 2007;8:326",
        "10.1186/1471-2105-8-326",
        "abstract (PMID 17764577): pooled cross-validation gives AUC below 0.5 without signal",
    ),
    "archer2021": _v(
        "Archer L, Snell KIE, Ensor J, et al. Stat Med 2021;40:133-46",
        "10.1002/sim.8766",
        "abstract: R2, calibration-in-the-large and calibration slope of a continuous outcome",
    ),
    "galesic2009": _v(
        "Galesic M, Garcia-Retamero R, Gigerenzer G. Health Psychol 2009;28:210-6",
        "10.1037/a0014474",
    ),
    # --- cross-validation, models ---------------------------------------------------------
    "molinaro2005": _v(
        "Molinaro AM, Simon R, Pfeiffer RM. Bioinformatics 2005;21:3301-7",
        "10.1093/bioinformatics/bti499",
        "abstract (PMID 15905277): 5- and 10-fold cross-validation have the lowest mean "
        "square error in small studies with many features",
    ),
    "braganeto2004": _v(
        "Braga-Neto UM, Dougherty ER. Bioinformatics 2004;20:374-80",
        "10.1093/bioinformatics/btg419",
        "abstract (PMID 14960464): cross-validation has excessive variance in small samples",
    ),
    "varma2006": _v("Varma S, Simon R. BMC Bioinformatics 2006;7:91", "10.1186/1471-2105-7-91"),
    "cawley2010": _v(
        "Cawley GC, Talbot NLC. J Mach Learn Res 2010;11:2079-107", seen="record (jmlr.org)"
    ),
    "krstajic2014": _v(
        "Krstajic D, Buturovic LJ, Leahy DE, Thomas S. J Cheminform 2014;6:10",
        "10.1186/1758-2946-6-10",
        "abstract (PMID 24678909): repeated cross-validation",
    ),
    "christodoulou2019": _v(
        "Christodoulou E, Ma J, Collins GS, et al. J Clin Epidemiol 2019;110:12-22",
        "10.1016/j.jclinepi.2019.02.004",
        "abstract (PMID 30763612): no performance benefit of machine learning over "
        "logistic regression in comparisons at low risk of bias",
    ),
    "vanderploeg2014": _v(
        "van der Ploeg T, Austin PC, Steyerberg EW. BMC Med Res Methodol 2014;14:137",
        "10.1186/1471-2288-14-137",
        "record: modern modelling techniques (SVM, neural nets, random forests) are data hungry",
    ),
    "moscovich2022": _v(
        "Moscovich A, Rosset S. J R Stat Soc B 2022;84:1474-1502",
        "10.1111/rssb.12537",
        "abstract: unsupervised preprocessing before cross-validation (variance-based "
        "feature selection, rescaling) can bias its estimates",
    ),
    "zou2005": _v(
        "Zou H, Hastie T. J R Stat Soc B 2005;67:301-20", "10.1111/j.1467-9868.2005.00503.x"
    ),
    "ledoit2004": _v(
        "Ledoit O, Wolf M. J Multivar Anal 2004;88:365-411", "10.1016/s0047-259x(03)00096-4"
    ),
    "tibshirani2002": _v(
        "Tibshirani R, Hastie T, Narasimhan B, Chu G. PNAS 2002;99:6567-72",
        "10.1073/pnas.082099299",
    ),
    "tibshirani2003": _v(
        "Tibshirani R, Hastie T, Narasimhan B, Chu G. Stat Sci 2003;18:104-17",
        "10.1214/ss/1056397488",
        "full text",
    ),
    "breiman2001": _v("Breiman L. Mach Learn 2001;45:5-32", "10.1023/a:1010933404324"),
    "cortes1995": _v("Cortes C, Vapnik V. Mach Learn 1995;20:273-97", "10.1023/a:1022627411411"),
    "platt1999": _u(
        "Platt JC. Probabilistic outputs for support vector machines and comparisons to "
        "regularized likelihood methods. In: Advances in Large Margin Classifiers. MIT "
        "Press, 1999:61-74",
        seen="book chapter; no record found at Crossref",
    ),
    "wold2001": _v(
        "Wold S, Sjostrom M, Eriksson L. Chemom Intell Lab Syst 2001;58:109-30",
        "10.1016/s0169-7439(01)00155-1",
    ),
    "strobl2007": _v(
        "Strobl C, Boulesteix AL, Zeileis A, Hothorn T. BMC Bioinformatics 2007;8:25",
        "10.1186/1471-2105-8-25",
        "abstract (PMID 17254353): importance measures of random forests and their bias",
    ),
    "probst2018": _v(
        "Probst P, Boulesteix AL. To tune or not to tune the number of trees in random "
        "forest. J Mach Learn Res 2018;18(181):1-18",
        seen="abstract (jmlr.org): set the number of trees to a computationally feasible "
        "large number",
    ),
    "probst2019": _v(
        "Probst P, Wright MN, Boulesteix AL. WIREs Data Min Knowl Discov 2019;9:e1301",
        "10.1002/widm.1301",
        "abstract: random forests work reasonably well with the default hyperparameters; "
        "tuning can improve them",
    ),
    "do2018": _v(
        "Do KT, Wahl S, Raffler J, et al. Characterization of missing values in untargeted "
        "MS-based metabolomics data and evaluation of missing data handling strategies. "
        "Metabolomics 2018;14:128",
        "10.1007/s11306-018-1420-2",
    ),
    "wang2017": _v(
        "Wang Z, Yan W, Oates T. IJCNN 2017:1578-85 (arXiv 1611.06455)",
        "10.1109/ijcnn.2017.7966039",
    ),
    "ismailfawaz2019": _v(
        "Ismail Fawaz H et al. Data Min Knowl Discov 2019;33:917-63", "10.1007/s10618-019-00619-1"
    ),
    "kingma2015": _v("Kingma DP, Ba J. ICLR 2015 (arXiv 1412.6980)", seen="record (arXiv)"),
    # --- validation of a frozen model -----------------------------------------------------
    "collins2016": _v(
        "Collins GS, Ogundimu EO, Altman DG. Stat Med 2016;35:214-26",
        "10.1002/sim.6787",
        "abstract: a minimum of 100 events, ideally 200 or more",
    ),
    "vergouwe2005": _v(
        "Vergouwe Y, Steyerberg EW, Eijkemans MJC, Habbema JDF. J Clin Epidemiol 2005;58:475-83",
        "10.1016/j.jclinepi.2004.06.017",
        "abstract (PMID 15845334): a minimum of 100 events and 100 nonevents",
    ),
    "riley2024": _v("Riley RD et al. BMJ 2024;384:e074821", "10.1136/bmj-2023-074821"),
    "debray2015": _v(
        "Debray TPA et al. J Clin Epidemiol 2015;68:279-89",
        "10.1016/j.jclinepi.2014.06.018",
        "abstract (PMID 25179855): case-mix differences of development and validation",
    ),
    "royston2004": _v(
        "Royston P, Parmar MKB, Sylvester R. Stat Med 2004;23:907-26",
        "10.1002/sim.1691",
        "abstract (PMID 15027080): internal-external cross-validation",
    ),
    "steyerberg2016": _v(
        "Steyerberg EW, Harrell FE. J Clin Epidemiol 2016;69:245-7",
        "10.1016/j.jclinepi.2015.04.005",
    ),
    # --- reporting ------------------------------------------------------------------------
    "collins2024": _v(
        "Collins GS et al. TRIPOD+AI. BMJ 2024;385:e078378", "10.1136/bmj-2023-078378"
    ),
    "bossuyt2015": _v("Bossuyt PM et al. STARD 2015. BMJ 2015;351:h5527", "10.1136/bmj.h5527"),
    "lazic2010": _v("Lazic SE. BMC Neurosci 2010;11:5", "10.1186/1471-2202-11-5"),
    "weissgerber2015": _v(
        "Weissgerber TL et al. PLoS Biol 2015;13:e1002128", "10.1371/journal.pbio.1002128"
    ),
    "steegen2016": _v(
        "Steegen S, Tuerlinckx F, Gelman A, Vanpaemel W. Increasing transparency through a "
        "multiverse analysis. Perspect Psychol Sci 2016;11:702-12",
        "10.1177/1745691616658637",
        "abstract: all analyses over the reasonable processing choices",
    ),
    "simonsohn2020": _v(
        "Simonsohn U, Simmons JP, Nelson LD. Specification curve analysis. Nat Hum Behav "
        "2020;4:1208-14",
        "10.1038/s41562-020-0912-z",
        "abstract (PMID 32719546): specification curve",
    ),
    # --- preprocessing, quality control ---------------------------------------------------
    "dieterle2006": _v(
        "Dieterle F, Ross A, Schlotterbeck G, Senn H. Probabilistic quotient normalization "
        "as robust method to account for dilution of complex biological mixtures. Anal Chem "
        "2006;78:4281-90",
        "10.1021/ac051632c",
    ),
    "vandenberg2006": _v(
        "van den Berg RA, Hoefsloot HCJ, Westerhuis JA, Smilde AK, van der Werf MJ. "
        "Centering, scaling, and transformations: improving the biological information "
        "content of metabolomics data. BMC Genomics 2006;7:142",
        "10.1186/1471-2164-7-142",
    ),
    "broadhurst2018": _v(
        "Broadhurst D, Goodacre R, Reinke SN, et al. Guidelines and considerations for the "
        "use of system suitability and quality control samples in mass spectrometry assays "
        "applied in untargeted clinical metabolomic studies. Metabolomics 2018;14:72",
        "10.1007/s11306-018-1367-3",
    ),
    "dunn2011": _v(
        "Dunn WB, Broadhurst D, Begley P, et al. Procedures for large-scale metabolic "
        "profiling of serum and plasma using gas chromatography and liquid chromatography "
        "coupled to mass spectrometry. Nat Protoc 2011;6:1060-83",
        "10.1038/nprot.2011.335",
    ),
    "arulvasan2024": _v(
        "Arulvasan W, et al. High-quality identification of volatile organic compounds "
        "(VOCs) originating from breath. Metabolomics 2024;20:102",
        "10.1007/s11306-024-02163-6",
        "full text (2026-11-26)",
    ),
    "schulz2025": _v(
        "Schulz E, Maciel M, Wang Z, et al. Parallel offline breath sampling for "
        "cross-validated analysis of volatile organic compound metabolites. Metabolomics "
        "2025;21:138",
        "10.1007/s11306-025-02340-1",
    ),
    "borras2015": _v(
        "Borras E, Ferre J, Boque R, et al. Anal Chim Acta 2015;891:1-14",
        "10.1016/j.aca.2015.04.042",
    ),
    "gutierrez2002": _v(
        "Gutierrez-Osuna R. Pattern analysis for machine olfaction: a review. IEEE Sens J "
        "2002;2:189-202",
        "10.1109/jsen.2002.800688",
    ),
    "yan2015": _v(
        "Yan J, Guo X, Duan S, et al. Electronic nose feature extraction methods: a review. "
        "Sensors 2015;15:27804-31",
        "10.3390/s151127804",
        "abstract (PMID 26540056): features from the original response curves",
    ),
    "marco2012": _v(
        "Marco S, Gutierrez-Galvez A. IEEE Sens J 2012;12:3189-214", "10.1109/jsen.2012.2192920"
    ),
    # --- GC-MS, GC-IMS --------------------------------------------------------------------
    "eilers2005": _u(
        "Eilers PHC, Boelens HFM. Baseline correction with asymmetric least squares "
        "smoothing. Leiden University Medical Centre report, 2005",
        seen="the report could not be opened; secondary sources differ",
    ),
    "vandendool1963": _v(
        "van den Dool H, Kratz PD. A generalization of the retention index system including "
        "linear temperature programmed gas-liquid partition chromatography. J Chromatogr "
        "1963;11:463-471",
        "10.1016/s0021-9673(01)80947-x",
    ),
    "eilers2004": _v(
        "Eilers PHC. Parametric time warping. Anal Chem 2004;76:404-411", "10.1021/ac034800e"
    ),
    "bloemberg2010": _v(
        "Bloemberg TG et al. Improved parametric time warping for proteomics. Chemom Intell "
        "Lab Syst 2010;104:65-74",
        "10.1016/j.chemolab.2010.04.008",
    ),
    "savitzky1964": _v(
        "Savitzky A, Golay MJE. Smoothing and differentiation of data by simplified least "
        "squares procedures. Anal Chem 1964;36:1627-39",
        "10.1021/ac60214a047",
    ),
    "christmann2022": Reference(
        "Christmann J, Rohn S, Weller P. gc-ims-tools - a new Python package for "
        "chemometric analysis of GC-IMS data. Food Chem 2022;394:133476 (BSD-3-Clause, "
        "github.com/Charisma-Mannheim/gc-ims-tools)",
        "software",
        "10.1016/j.foodchem.2022.133476",
        "record; the code was read for the RIP-relative drift axis",
    ),
    "vautz2009": _u(
        "Vautz W, Bodeker B, Baumbach JI, et al. Int J Ion Mobil Spectrom 2009;12:47-57",
        "10.1007/s12127-009-0018-9",
        "record",
    ),
    "stein1994": _v(
        "Stein SE, Scott DR. Optimization and testing of mass spectral library search "
        "algorithms for compound identification. J Am Soc Mass Spectrom 1994;5:859-66",
        "10.1016/1044-0305(94)87009-8",
    ),
    "sumner2007": _v(
        "Sumner LW et al. Proposed minimum reporting standards for chemical analysis. "
        "Metabolomics 2007;3:211-21",
        "10.1007/s11306-007-0082-2",
    ),
    # --- no published source ---------------------------------------------------------------
    "own_method": Reference("Method of breathlab without a published source", "own"),
}
