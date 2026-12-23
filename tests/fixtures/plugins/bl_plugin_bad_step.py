"""A plugin whose step breaks the class rules of the leakage checks (tests only)."""

from breathlab import api

api.require(1)


@api.register_step("plugin_bad.uses_labels")
class UsesLabelsGlobally(api.Step):
    """Uses the labels outside the CV loop: refused at registration."""

    stage = api.Stage.PREPROCESS
    scope = api.Scope.GLOBAL_UNSUPERVISED
    requires = frozenset({"labels"})
