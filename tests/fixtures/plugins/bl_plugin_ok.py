"""A plugin written against breathlab.api version 1 (dev log M23 B, tests only)."""

from typing import Any

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from breathlab import api

api.require(1)


@api.register_step("plugin_demo.negate")
class Negate(api.InFoldStep):
    """Negates every value (test plugin)."""

    stage = api.Stage.PREPROCESS
    role = "transform"
    hidden = True

    def build(self, seed: int = 0) -> Any:
        return FunctionTransformer(np.negative)
