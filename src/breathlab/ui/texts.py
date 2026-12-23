"""Shared UI texts by key (English source; translated through ``ui.i18n``)."""

from __future__ import annotations

from breathlab.i18n import tr

EN: dict[str, str] = {
    "app_title": "breathlab",
    "save": "Save",
    "saved": "Saved",
    "unsaved": "unsaved changes",
    "valid": "valid",
    "invalid": "errors",
    "no_file": "no config file",
    "apply": "Apply",
    "reload": "Reload from file",
    "preview": "Preview",
    "check": "Check",
    "remove": "Remove",
    "submit": "Start analysis",
    "cancel": "Cancel",
    "project_help": "One YAML file defines a run. Edit it here or on the other pages; "
    "nothing is computed in this window - runs go to the job queue.",
    "files_help": "Where the measurement files are and how metadata is read from their "
    "paths. Preview shows what each layout matches (this screen may show IDs; it stays local).",
    "pipeline_help": "Every computation is a step. Select a step to edit its parameters; "
    "the graph updates live and shows problems in red.",
    "runs_help": "Queued and finished runs. The worker runs each job in its own process.",
    "results_help": "Result tables and the report of finished runs (aggregates only).",
    "template_expanded": "The pipeline template was expanded into an explicit step list.",
}


class _Texts:
    """``T[key]``: the text of ``key`` in the current UI language."""

    def __getitem__(self, key: str) -> str:
        return tr(EN[key])

    def __contains__(self, key: str) -> bool:
        return key in EN


T = _Texts()
