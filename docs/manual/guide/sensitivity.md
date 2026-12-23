# Sensitivity analyses

Does the result depend on choices without a single right value - a bin width, a
baseline, a threshold? A sensitivity analysis repeats the analysis with other reasonable
choices. The **primary analysis stays the result**; the variants show how much it
depends on the choices. They are not independent tests: no test or correction across
them, and the best-looking variant is not a better analysis.

1. Card *Analysis* -> **Sensitivity analyses (optional)** -> a variant: a name, why, and
   one or more changes - a new value of one parameter of one step, or leaving a step out.
   Each value is checked by the step itself.
   The comparisons ticked at the questions of the Plan screen are variants too
   (`cmp-...`); they are listed here and changed at their question.
2. Write the variants before the first full analysis and before locking the plan: they
   are part of the plan.
3. **Start analysis** queues the variants together with the primary analysis. A variant
   that has not run (e.g. added later) is started from the results page of the primary
   analysis: **Run the variants**. When all have finished, the section *Sensitivity
   analyses* shows the AUC with its interval, the permutation p, the number of features
   and the overlap of the ten most important features for every variant.

In YAML the variants are the section `sensitivity:`; `breathlab sensitivity run CONFIG`
runs them on the command line.
