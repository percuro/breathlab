# Intended use

breathlab is **research software** for the statistical analysis of exhaled-breath
measurements in studies: describing data, comparing groups, developing and validating
classification models, and reporting how that was done.

**It is not a medical device.** It is not intended to diagnose, monitor, predict or
treat disease in individual patients, and its outputs must not be used for decisions
about the care of a person. A model developed with breathlab is a research result; using
such a model in patient care would make it (and the software that applies it) subject to
medical-device regulation in most jurisdictions, with requirements breathlab does not
meet.

Why this is stated explicitly: whether software is a medical device depends on the
purpose its maker states for it (EU: Regulation (EU) 2017/745 and 2017/746, guidance
MDCG 2019-11). This statement is that purpose. It was written by the developers and has
not been reviewed by a regulatory professional.

Data protection: breathlab runs on your computer, binds to 127.0.0.1 and
collects no telemetry. Its only network request asks GitHub for the latest version; it
sends no data and can be switched off. Console output, logs marked shareable and reports
contain aggregates only; outputs that name samples or persons are written to the
`private/` folder of a run. Whether you may process a data set at all is governed by
your study's ethics approval and data-protection rules, not by the software.
