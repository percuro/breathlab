# GC-MS and GC-IMS

Raw GC-MS (ANDI-MS `.cdf`, mzML / mzXML of GC runs) and GC-IMS (G.A.S. `.mea`) runs are
turned into features one run at a time, so nothing of one run depends on the others or
on the groups: window in retention time (and m/z or drift time), baseline (GC-MS:
asymmetric least squares per ion trace), retention index or alignment to an external
reference run, then a fixed grid or windows at given positions.

Several values have **no default**, because they follow your laboratory's method: the
retention window, the m/z range, the baseline's smoothness and asymmetry, the grid. The
card *Analysis* lists them as "to set". Take them from the method and from a few runs on
the review page - never from a comparison of the groups.

**Which compound could it be?** (additional analysis, GC-MS) matches the most important
features against a spectral library you give (MSP format, e.g. exported from MassBank or
MoNA): the mean apex spectrum of each feature against every library spectrum, optionally
within a retention-index window. A candidate is a putative annotation (MSI level 2), not
an identification; nothing of it feeds the model.

The per-run steps use several worker processes, within the cores breathlab may use
(`breathlab resources`; their number: `BREATHLAB_N_JOBS`).
