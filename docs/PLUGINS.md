# Writing a breathlab plugin (plugin API 1)

A plugin adds pipeline steps or file readers to breathlab without changing breathlab
itself. It is an ordinary Python distribution that breathlab finds through an entry
point. The full reference follows with the documentation milestone (dev log M26);
this page is the short version. Decisions: dev log M23 B.

## The rules

1. **Import only `breathlab.api`.** Everything else in breathlab is internal and may
   change in any release. `breathlab.api` changes only together with its version number.
2. **Check the version first.** The first statement after the imports is
   `api.require(1)`. A breathlab with another plugin API raises in that line, so nothing
   of an incompatible plugin is registered.
3. **Declare an entry point** in the group `breathlab.steps` (steps) or
   `breathlab.readers` (readers); its value is the module that registers them.
4. **Follow the leakage rules.** A step declares its `stage` and `scope`; a step that
   uses the labels outside the cross-validation loop is refused when it registers
   (DESIGN §5.5). In-fold transforms and models subclass `api.InFoldStep`.
5. **Frozen models.** If a model step's estimator is your own class, name it with
   `api.trust_types("yourpackage.module.YourEstimator")`; otherwise freezing a model that
   holds it stops (models are stored with skops and only trusted types are rebuilt when
   they are loaded). Name only classes whose loading runs no code of its own.

## Example

`pyproject.toml` of the plugin:

```toml
[project]
name = "breathlab-negate"
version = "0.1.0"
dependencies = ["breathlab"]

[project.entry-points."breathlab.steps"]
negate = "breathlab_negate.steps"
```

`breathlab_negate/steps.py`:

```python
from typing import Any

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from breathlab import api

api.require(1)


@api.register_step("negate.values")
class Negate(api.InFoldStep):
    """Negates every value, fitted (trivially) in each training fold."""

    stage = api.Stage.PREPROCESS
    role = "transform"

    def build(self, seed: int = 0) -> Any:
        return FunctionTransformer(np.negative)
```

Step names need a namespace (`negate.values`); use the plugin's name, never `ms.`,
`model.` or another of breathlab's own.

## While you write it

A plugin need not be installed while it is being written. Name its module in the
environment variable `BREATHLAB_PLUGINS` (comma-separated; the module must be
importable, e.g. through `PYTHONPATH`):

```bash
PYTHONPATH=. BREATHLAB_PLUGINS=breathlab_negate.steps uv run breathlab plugins
```

The module is loaded like an installed plugin, also by the processes that run queued
jobs, and `breathlab plugins` lists it under `BREATHLAB_PLUGINS`. breathlab's own tests
load their engine test steps this way.

## What breathlab does with a plugin

- `uv run breathlab plugins` lists the installed plugins, what each registered and
  the ones that failed to load (with the reason); the project page of the UI shows the
  same list. A failing plugin is skipped, breathlab goes on without it.
- Every run records in its `manifest.json` (`plugins`) which steps of its pipeline came
  from a plugin, with the distribution and its version; a frozen model package records
  the same in `package.json`. A result therefore names the code that computed it.
- The cache key of a step contains its `version`: bump it when your step's results
  change.
