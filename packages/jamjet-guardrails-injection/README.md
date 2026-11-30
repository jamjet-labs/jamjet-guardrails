# jamjet-guardrails-injection

This release holds the name. It installs no code and adds no check.

The name is for an optional model check for
[jamjet-guardrails](https://github.com/jamjet-labs/jamjet-guardrails). That check
is not released yet.

Installing this version changes nothing. In jamjet-guardrails 0.6.0,
`Guard("default+model")` raises `GuardrailUnavailableError` and says to use
`default`, with this installed or without it.

For checks that work today:

```
pip install jamjet-guardrails
```
