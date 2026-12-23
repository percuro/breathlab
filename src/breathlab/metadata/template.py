"""Path templates -> anchored regular expressions (DESIGN §3.1).

Syntax:

* ``{field}``          field with its registry pattern (named group)
* ``{field:REGEX}``    inline pattern (braces inside REGEX must be balanced)
* ``{_}``, ``{_name}`` matched and discarded (default ``[^/]*?``)
* ``[ ... ]``          optional part (may nest)
* ``*``                any characters except ``/``
* ``**/``              any number of folder levels (also none); ``**`` at the end: anything
* ``regex:<RE>``       the whole template is a raw regex with named groups

A template without ``/`` is matched against the file name only, otherwise against
the path relative to the source root (posix separators).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class CompiledTemplate:
    source: str
    regex: re.Pattern[str]
    fields: tuple[str, ...]  # captured field names, in order
    match_path: bool  # True: relative path; False: file name only

    def match(self, relative_path: str) -> dict[str, str] | None:
        target = relative_path if self.match_path else relative_path.rsplit("/", 1)[-1]
        m = self.regex.fullmatch(target)
        if m is None:
            return None
        return {k: v for k, v in m.groupdict().items() if v is not None}


def _read_braced(text: str, start: int) -> tuple[str, int]:
    """Content of ``{...}`` starting at ``start`` (index of '{'); nested braces allowed."""
    depth, i = 0, start
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    raise TemplateError(f"unbalanced '{{' at position {start}")


def compile_template(
    template: str, patterns: Mapping[str, str], *, ignore_case: bool = False
) -> CompiledTemplate:
    """Compile ``template``; ``patterns`` maps known field names to their regex."""
    flags = re.IGNORECASE if ignore_case else 0
    if template.startswith("regex:"):
        raw = template[len("regex:") :]
        try:
            regex = re.compile(raw, flags)
        except re.error as exc:
            raise TemplateError(f"invalid regex: {exc}") from None
        unknown = [g for g in regex.groupindex if g not in patterns]
        if unknown:
            raise TemplateError(f"unknown field(s) in regex: {', '.join(unknown)}")
        return CompiledTemplate(template, regex, tuple(regex.groupindex), "/" in raw)

    out: list[str] = []
    fields: list[str] = []
    depth = 0
    i = 0
    while i < len(template):
        char = template[i]
        if char == "{":
            body, i = _read_braced(template, i)
            name, sep, inline = body.partition(":")
            if not _IDENT.match(name):
                raise TemplateError(f"invalid placeholder '{{{body}}}'")
            if name.startswith("_"):
                out.append(f"(?:{inline})" if sep else "[^/]*?")
                continue
            if name not in patterns:
                raise TemplateError(f"unknown field '{name}' (declare it under 'fields:')")
            if name in fields:
                raise TemplateError(f"field '{name}' appears twice")
            pattern = inline if sep else patterns[name]
            out.append(f"(?P<{name}>{pattern})")
            fields.append(name)
            continue
        if char == "[":
            out.append("(?:")
            depth += 1
        elif char == "]":
            if depth == 0:
                raise TemplateError(f"unmatched ']' at position {i}")
            out.append(")?")
            depth -= 1
        elif template.startswith("**/", i):
            out.append("(?:[^/]+/)*")
            i += 3
            continue
        elif template.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        elif char == "*":
            out.append("[^/]*")
        elif char == "}":
            raise TemplateError(f"unmatched '}}' at position {i}")
        else:
            out.append(re.escape(char))
        i += 1
    if depth:
        raise TemplateError("unclosed '['")
    source = "".join(out)
    try:
        regex = re.compile(source, flags)
    except re.error as exc:
        raise TemplateError(f"invalid pattern: {exc}") from None
    return CompiledTemplate(template, regex, tuple(fields), "/" in template)
