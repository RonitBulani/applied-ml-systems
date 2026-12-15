# Deployment readiness and reviewer setup

There are two ways to use the portfolio. The local prediction demo uses the independently verified data and model artifacts. The evidence-only interface shows the historical comparisons without those artifacts. Neither establishes an operational prediction service.

## Review without source data

From a new checkout, use Node.js 22.12 or later (Node 24 in CI):

```powershell
git clone https://github.com/RonitBulani/applied-ml-systems.git applied-ml-review
cd applied-ml-review/frontend
npm ci
npm test
npm run build:review
npm run preview:review
```

Open http://127.0.0.1:4173/. Select each dataset and compare its methods, evaluation and limitations. The reviewer view does not offer prediction forms or issue requests to the prediction APIs. It uses the committed aggregate evidence snapshot and links to the source datasets and usage notes. Stop the preview with Ctrl+C.

The review build uses relative asset paths and a separate output directory (`frontend/dist-review/`), so the files can be tested under a repository subdirectory as well as at the server root. Before building, the script checks that `frontend/public` contains only `evidence.json`. After building, it checks the expected static file layout and compares the copied JSON with the original. These checks catch accidental extra files; they are not a substitute for reviewing the contents of the evidence or source code.

To verify the normal prediction interface and the built reviewer interface using synthetic browser tests, stop any preview or development server first:

```powershell
npx playwright install chromium
npm run test:browser
```

The browser suite starts its own servers and checks the reviewer build under a subdirectory, including missing evidence and the absence of prediction API requests. No backend or data is required.

## Full prediction demo

The [frontend setup guide](frontend_setup.md) describes the original local service configuration and launcher. On a clean checkout, prepare the separate NYC and NASA images and an isolated Olist Python environment. For example, from the repository root:

```powershell
py -3.14 -m venv .venv-ci
.\.venv-ci\Scripts\python.exe -m pip install --upgrade --no-deps pip==26.3.1
.\.venv-ci\Scripts\python.exe -m pip install -r requirements-ci.txt
$env:OLIST_PYTHON = (Resolve-Path ".\.venv-ci\Scripts\python.exe").Path

docker build --tag nyc311-development-api:local .
Get-Content -Raw Dockerfile.nasa | docker build --platform linux/amd64 -t nasa-rul-development:local -
Get-Content -Raw Dockerfile.nasa-lookup | docker build --platform linux/amd64 -t nasa-rul-lookup:local -
```

Use the original Olist CSVs and locally obtained or trained trusted NYC and NASA artifacts, and set the absolute file paths and independently retained metadata hashes listed in the setup guide. A fresh dependency install is not proof of identical historical metrics; the services verify their input bytes and, for Olist, the historical fold results on first prediction. Keep the original environments and receipts. The launcher does not modify them or the NYC prospective pilot.

The local services bind to loopback. They are not configured as internet-facing APIs. The Olist API performs historical fitting and exposes results by order identifier, NYC uses the completed-case classifier, and NASA accepts simulated engine identifiers. There is no authentication or public-service workload policy. Joblib loading relies on trusted artifacts; a checksum does not turn an untrusted pickle into a safe file. See [Joblib's loading warning](https://joblib.readthedocs.io/en/stable/generated/joblib.load.html).

## Hosting decision

| Option | Approach | Remaining conditions |
| --- | --- | --- |
| Local evidence-only review | Build and preview the aggregate evidence | No model or data setup; review the source attribution |
| Public static evidence | Host only the reviewed contents of `dist-review/` | Review rights to share the aggregate material and dependencies, check the exact release files, and approve publication |
| Public live prediction | Not approved | Independent data and model rights review, authentication, request and workload limits, audit/logging policies, vulnerability review and independent operational evaluation |

[Vite's preview command](https://vite.dev/guide/static-deploy.html) checks a build locally; it is not a production server. Do not expose the launcher or dev server on a public interface. A public static release would not contain any model-serving process. The current repository source is public, but no reviewer site or live service is published by these instructions.

The Olist source lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Retain the attribution and examine how the terms apply to any planned public artifact or use. Do not assume that the MIT source-code licence grants rights over any dataset, trained model, record-level output or derived material. Keep raw archives, saved models, experiment stores and prospective records out of distribution. The [provenance guide](data_sources_and_provenance.md) records the original sources and qualifications.

## Installer security review

The local dependency audit on 15 December 2026 identified advisories affecting pip 25.2 in the experiment environment and pip 25.0.1 in the NASA lookup image. NYC's installed packages returned no known vulnerabilities. The affected package in the two failed audits was pip, not a scientific estimator. A separate audit of pip 26.3.1 returned no known vulnerabilities.

The NASA Dockerfiles pin that installer version and the hash of its wheel before installing scientific or service dependencies. When updating an already verified image, build a candidate using the existing image as its base rather than immediately rebuilding from a mutable Python tag. Retain the old images and compare the installed package inventories excluding pip. Use the [saved NASA model verification](nasa_remaining_life.md#save-and-use-a-model) to confirm that the candidate reproduces the recorded endpoint predictions. Promote a candidate only after the comparison, audit and model verification pass.

The local experiment environment was updated to pip 26.3.1. Its before/after inventory differed only in pip, and the dependency audit and all 425 Python regression tests passed. Both pip-reviewed NASA images returned no known Python vulnerabilities and reproduced the original saved-model prediction checksum. Do not use automatic vulnerability fixes to upgrade the scientific packages. These steps address installer advisories; they do not scan the image operating system.

## Container security review

Docker Scout reported no critical findings when filtered to high and critical severity on 15 December 2026. The NYC image reported two high findings and both pip-updated NASA candidates reported seven. The Python audit and image audit inspect different package inventories.

- NYC already contained the reviewed fixed Debian releases for glibc and OpenSSL.
- NASA contained glibc 2.41-12+deb13u5 and OpenSSL 3.5.9-1~deb13u1. The Debian security tracker identifies fixed Trixie releases in [DSA-6693-1](https://security-tracker.debian.org/tracker/CVE-2026-136270) and [DSA-6682-1](https://security-tracker.debian.org/tracker/CVE-2026-107493). The NASA Dockerfiles check the five installed binary packages against those release minimums and upgrade only that group if needed. The build fails if the fixed versions are unavailable or the Debian codename changes.
- Scout's setuptools [CVE-2025-47273](https://github.com/advisories/GHSA-5rjg-fvgr-3xxf) finding originated from pip's vendored component SBOM. The inspected pip 26.3 and 26.3.1 wheels contain vendored pkg_resources attributed to setuptools 70.3.0, but not setuptools' affected package_index module. Read-only probes in the NYC image and both NASA OS-reviewed images confirmed no importable setuptools, no vendored setuptools directory and no package_index.py in pip. Vendored pkg_resources remains present. The specific affected setuptools code was not found; the component finding remains visible in Scout. Do not delete the SBOM, suppress the finding or install an unrelated setuptools copy to change the scanner output.
- Debian Trixie still tracks [CVE-2026-148636](https://security-tracker.debian.org/tracker/CVE-2026-148636) against Perl. The installed binary package was perl-base. Read-only module probes in all three images reported CPAN::Meta::YAML absent. Retain the essential package and the unresolved source-package finding for review.

The separate OS-reviewed candidates built successfully from their pip-reviewed bases. The subsequent high/critical Scout scans reported zero critical and two high findings in each image (down from seven high), with no OpenSSL or glibc findings. The two remaining component findings are the setuptools and Perl findings above. Both candidates reproduced all 707 saved-model predictions with SHA-256 `634516799535acd487250c32d629f27d7e95a4a794a39fc9c27a35b74fa8243f`. This was an inference replay without refitting or reading endpoint labels. The reviewed refs at that point were `nasa-rul-development:os-review` (manifest digest prefix `627e40ca79b7`) and `nasa-rul-lookup:os-review` (`75133dfa1a2a`).

The final inventories showed no Python dependency changes from the pip-reviewed bases and only the five intended Debian binary package updates. Original local image tags were preserved under timestamped recovery tags before promoting the OS-reviewed candidates. Check the launcher and live local lookup again after promotion. These scans are dated observations, not a claim of zero vulnerabilities or a production security certification. The absent-code probes address specific findings; they do not prove the absence of other affected code or vulnerabilities. Local research use does not establish public deployment readiness.

## Verification before an external release

- Review the current tracked files and history for accidentally committed data, artifacts and credentials. A redacted Gitleaks 8.30.1 history scan on 15 December 2026 covered 171 commits and reported no leaks. This is a dated scan result, not an exhaustive guarantee; repeat the staged scan before committing and the history scan before a release. Ignore rules do not remove earlier commits.
- Build from the intended commit. Check the static file allowlist, the evidence source and the browser tests. The dependency lock and build checks support reproducibility, not a security guarantee.
- Run `npm audit` from the frontend folder and review any advisories before changing dependencies. On 15 December 2026, the review-build dependency audit reported no known npm vulnerabilities. This result applies only to that dependency audit. Scan the Python environments, pinned image dependencies and built container images separately before proposing public serving.
- Preserve the known limitations in the UI: delivered-only Olist, completed-case NYC, simulated NASA engines and previously inspected historical endpoints.
- Keep the local launcher and pilot independent. Publication requires a separate decision.

This review establishes a local evidence demonstration, not a production security assessment or a public model deployment. No full dependency/image vulnerability scan or security certification is claimed.
