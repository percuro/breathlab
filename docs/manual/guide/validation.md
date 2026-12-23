# Validating a frozen model

The cross-validation estimates how well the *procedure* works. To apply a model to new
data, breathlab first **freezes** it: the same procedure fitted once on all development
persons, saved unchanged with every state it learnt (feature list, normalisation,
threshold).

1. On the results page of a finished analysis: **Freeze this model**. Only the final
   fit runs; the other steps come from the cache.
2. **Validate this model**: on *another dataset* (other site, device or period - an
   external validation) or on *the held-out part of the development data* (when the
   development run used a split; this is not an external validation).
3. breathlab writes a validation project next to yours and opens it; check the files and
   the groups and start it. The report shows the AUC, calibration-in-the-large and slope,
   sensitivity and specificity at the frozen threshold, the case mix of development vs
   validation data and the drift of the scores.

The frozen model is stored with skops: loading it builds only types breathlab trusts.
An older package stored as a pickle runs code when it is loaded; breathlab asks "I trust
the source of this package" before it loads one (`breathlab trust-model` on the command
line).
