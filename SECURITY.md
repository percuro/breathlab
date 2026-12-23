# Security

breathlab runs locally: it binds to 127.0.0.1, makes no network calls and sends no
telemetry. Please report security problems privately through GitHub's "Report a
vulnerability" (Security tab) instead of a public issue.

Things to know (review of the local mode: `docs/SECURITY_REVIEW.md`):

- Frozen model packages are stored with skops (`model.skops`): loading builds only
  trusted types. A package stored as a pickle (`model.joblib`, older packages or
  `format: pickle`) runs code when it is loaded; breathlab loads it only when the
  validation config says `trust_pickle: true` **and** the package was trusted on this
  computer (`breathlab trust-model`, or the validate dialog). The file's hash is always
  checked against `package.json`.
- The local UI binds to 127.0.0.1 and answers only requests addressed to `127.0.0.1` or
  `localhost` (protection against DNS rebinding). It has no login: other accounts on
  the same computer can reach it while it runs.
- Plugins are code: install only plugins you trust (`docs/PLUGINS.md`).
- Format descriptions are data (YAML), not code, and are validated before use.
- Never post study data, sample IDs or files from a run's `private/` folder in an issue.
