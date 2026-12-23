"""A plugin written for a plugin API breathlab does not offer (tests only)."""

from breathlab import api

api.require(99)


@api.register_step("plugin_old.step")
class Never(api.Step):
    """Never registered: the version check comes first."""

    stage = api.Stage.DESCRIBE
    scope = api.Scope.DESCRIPTIVE
