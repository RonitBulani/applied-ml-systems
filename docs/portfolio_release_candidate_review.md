# Portfolio release-candidate review — 2026-12-13

> **Historical review, retained for the audit trail.** This assessment was written before the merge. PR #1 was subsequently merged into `main` (merge commit `5717bb7c`). The user confirmed that all 279 Windows tests passed and the local saved-model Docker smoke returned `NYC311_DOCKER_REAL_MODEL_SMOKE_PASS`. A Gitleaks history scan examined 128 commits and reported no leaks. GitHub Actions passed on the merge commit. Repository visibility and source-code licensing are separate publication decisions. The original pre-merge checklist below is preserved as a record of what we checked.

**Scope:** GitHub repository inspection and linked development reports. This is a release **assessment**, not a publication, security certification or production-model approval. No existing experimental results are changed.

## Assessment

| Area | Verified evidence | Remaining condition |
| --- | --- | --- |
| Two differentiated ML case studies | NYC 311 retrospective completed-request model with local FastAPI/Docker; Olist retrospectively delivered-order ranking with actual-fit MLflow | State restrictions clearly at the README entry point |
| Automated testing | GitHub Actions runs unit tests and Docker image build; the container health job explicitly checks unavailable readiness without a mounted model | CI alone does not test a real saved model or prove source-value provenance |
| Local integration | Documented NYC real-model Docker smoke and aggregate-only cross-study walkthrough; prior local smoke validation recorded | Preserve a reproducible, non-sensitive terminal receipt for a release review |
| Experimental discipline | Fixed retrospective development windows, explicit 2026/2018 previously-inspected periods, calibration negative result, NYC investigation decision | Obtain genuinely later independent evaluation before operational reliability claims |
| Data and attribution | Raw datasets, SQLite databases and saved models excluded by `.gitignore`; source and scope documentation exists | Check *all tracked files and Git history* for leaked credentials/data before visibility change; ignore rules do not clean earlier commits |
| Software supply chain | Distinct API/CI/experiment dependency manifests; Docker context narrowly allowlisted | Confirm dependencies and vulnerabilities, license notices, GitHub security settings |
| Reviewer entry point | README now links to [walkthrough](portfolio_evidence_walkthrough.md) and case-study decisions | Reduce cognitive load of root-level experimental scripts; reorganise only if justified |
| Publication state | Repository is **private** on 2026-12-13; default branch is `main` | No normal recruiter access until publication or explicit access |
| Integration state | `feature/predictive-systems-v2` is **44 commits ahead and 8 behind** `main` in GitHub compare as checked on 2026-12-13 | Reconcile branch divergence and review changes before merge; no blind fast-forward |

## Decision

**Not yet an externally inspectable release candidate.** Development documentation and integration checks are strong, but visibility and branch integration remain unresolved, and a complete Git-history/security/license review has not been done. No release tag, merge, repository visibility change or public deployment is authorised by this record.

## Reviewer demonstration (existing evidence only)

1. Follow the repository [walkthrough](portfolio_evidence_walkthrough.md) using pre-existing local JSON reports. Expected status: `APPLIED_ML_SYSTEMS_DEVELOPMENT_WALKTHROUGH` with NYC decision `INVESTIGATE` and the provisional Olist promise-only ranking candidate.
2. Run `python -m unittest discover -s tests -v`; compare output with GitHub Actions. The test suite uses synthetic fixtures and mocked API interactions, not the absent historical datasets.
3. If Docker Desktop and a trusted NYC model are available, [set the metadata hash](nyc311_release_check.md) and [run the local Docker test](local_reproducibility_and_docker_smoke.md). Record the model hash, probability, threshold and decision alongside `NYC311_DOCKER_REAL_MODEL_SMOKE_PASS`. This checks one example request.
4. Discuss [data provenance](data_sources_and_provenance.md), [prediction-time limits](prediction_time_and_maturity_gates.md), [NYC reliability](nyc311_monitoring_decision_record.md), and [Olist business utility](olist_model_readiness_gate.md).

## Before sharing with recruiters

- Review the current branch against `main` and resolve the **8-behind/44-ahead** divergence, including any changes to code, CI and requirements.
- Inspect committed files **and full Git history**, workflow permissions, secrets, accidental tokens, customer-level records and model binaries. No comprehensive history scan is claimed here.
- Verify rights to distribute source code, graphics and any derived artifacts; the Olist upstream dataset terms/version remain unverified. Keep the raw CSVs out of Git.
- Ensure the default branch reflects the intended reviewed release. Create a pull request and review the complete diff; do not merge merely to obtain a green badge.
- Decide whether the repository should become public. Changing visibility is a separate, explicit user decision.
- Capture a concise, human-readable walkthrough and architectural explanation; do not inflate model claims or build a production-looking Olist API.
- Verify that the final clone, dependency install, tests, Docker integration and read-only walkthrough instructions work on a clean local environment.

## Engineering scope control

The next work should be a **focused integration and presentation pass**. Avoid more experiment scripts, speculative retraining, or refactoring all scripts into a shared framework. The case studies intentionally have different lifecycle maturity, and that is part of the technical story.
