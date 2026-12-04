# rust-simulation-tools

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues (msinclair-py/rust-simulation-tools) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created lazily. See `docs/agents/domain.md`.

## Git workflow

- `develop` is the integration branch. Branch features and bug fixes off `develop` and open PRs back onto `develop`.
- `main` receives periodic release PRs from `develop` merged with `--merge` (preserving commit history). Don't open feature or fix PRs directly against `main`.
- Use Conventional Commits (`feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `test:`, `ci:`, `chore:`, with `!` for breaking changes) on commit messages and PR titles so `release-please` derives releases and `CHANGELOG.md` entries on `main`.
