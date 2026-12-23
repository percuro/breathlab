"""Names vulture cannot see being used (``uv run vulture``; see [tool.vulture])."""

from breathlab import preflight
from breathlab.ml.models import NearestShrunkenCentroids
from breathlab.planning import addons
from breathlab.preprocess.ms import features

preflight.all_texts  # test seam: every finding text is translated (test_i18n)
addons.REASONS  # test seam: every reason a package is not offered is translated (test_i18n)
features.run_features  # the whole chain in one call, used by the tests

# fitted attributes of NearestShrunkenCentroids (scikit-learn convention: public
# results of fit; active_ is read by the selection-stability report, M17 part B)
NearestShrunkenCentroids.threshold_
NearestShrunkenCentroids.active_
