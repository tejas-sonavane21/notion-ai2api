# tools/register/ — ISOLATED bulk account creation

**Not part of the proxy. Never wired to `/v1`.**

The email/MSA + IMAP account-registration flow stays as the **external Go
binary** from `notion_manager` (`cmd/register`, `internal/msalogin`,
`internal/regjob`). Re-implementing it in Python is thousands of lines for zero
inference benefit.

## Usage policy (manual, gapped)
- Create only a few accounts (4–5), **one at a time**, spaced **2–3 days** apart.
- Run the Go binary manually and outside the inference path.
- Keep the produced credentials wherever you manage secrets; the proxy never
  stores them — you pass them per request as the composite Bearer key.

This README is a pointer only; the Go sources are not vendored into this
Python project to preserve isolation.
