# Security

The public deployment is a demonstration. Use synthetic or non-sensitive data only. The application has no application-level sign-in and is not designed for confidential customer data.

## Uploads

CSV uploads are limited to 50 MB per file, 500,000 rows, 64 columns, and 65,536 characters per field. The application parses at most one row beyond the row limit and checks in chunks. These limits reduce resource use but do not eliminate denial-of-service risks from concurrent users or expensive analysis.

Upload data is processed on the server and held in the current session. **Clear uploaded data from this session** clears the active session state and resets upload controls. This is not a guarantee of immediate deletion from hosting infrastructure, backups or logs. The demo should not be used to assess privacy for real customer information.

## Deployment and dependencies

Use Streamlit Community Cloud's app visibility settings to restrict access if needed. Private access alone does not establish production readiness or a complete data-protection policy. Keep authentication, hosting retention, logging and access permissions under review.

Run `python -m pip_audit -r requirements.txt` after installing pip-audit, and review the dependency audit workflow in GitHub Actions. The audit resolves transitive dependencies and can fail because of vulnerable packages or unavailable package and advisory services. Check compatibility with saved models and the test suite before upgrading dependencies. As of 29 December 2026, the current Streamlit 1.63.0 constraint requires Pillow below 13. A dependency scan resolved Pillow 12.3.0 and reported 43 advisories, including one without a listed fixed release. The security workflow is expected to fail while those advisories remain. This scan does not establish that those vulnerable image-processing paths are reachable through this CSV-only application.

Only load model artifacts obtained from a trusted source. Model artifacts use joblib serialization and must not be accepted from untrusted users. Never commit secrets. Use a local ignored secrets file or your hosting platform's secret manager.

Report suspected vulnerabilities privately to the project maintainer, without including real customer data in a public issue.
