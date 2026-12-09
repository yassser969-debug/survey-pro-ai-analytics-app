# Security

## Reporting a vulnerability

Please report security issues privately through GitHub's **Report a vulnerability** option on this repository's Security tab (if enabled), or by contacting the maintainer through their GitHub profile. Do not open a public issue for vulnerabilities.

## Scope and known considerations

- **API keys:** never commit `.streamlit/secrets.toml` or `.env`. If `OPENAI_API_KEY` is configured as a deployment secret, every visitor of that deployment can trigger requests billed to it. Use secrets only on private deployments and set a spending limit.
- **Data sent to OpenAI:** AI buttons send aggregated tables, which may include raw open-text responses. See the README section "Privacy and AI data handling".
- **Uploaded files:** processed in memory for the session only; the app has no database.

This project has not been independently security-audited.
