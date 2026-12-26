# Security Policy

## Reporting a vulnerability

Please report security issues privately through the repository's GitHub
Security Advisories rather than opening a public issue. Include reproduction
steps, affected versions, and a minimal proof of concept when possible.

## Operational guidance

- Keep provider keys in environment variables or a local, access-controlled
  JSON configuration file.
- Do not expose the server beyond a trusted network without setting
  `ROUTER_API_KEY` and using TLS at the edge.
- `/health` and `/v1/models` intentionally omit secrets, but logs and process
  environments should still be protected on shared hosts.
