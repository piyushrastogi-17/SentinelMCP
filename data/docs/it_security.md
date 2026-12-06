---
doc_name: it_security.md
allowed_roles:
  - intern
  - employee
  - hr_admin
updated_at: "2026-02-01"
---

# Acme Corp IT Security Policy

All Acme Corp employees, interns, and contractors must comply with the following information security standards to protect company and customer systems.

## VPN Setup
All remote connections to internal engineering networks, staging environments, and administrative portals require the **Acme WireGuard Corporate VPN**.
- Download the approved VPN client from the internal IT Self-Service Portal and authenticate using corporate SSO plus hardware MFA (FIDO2/YubiKey or Okta Verify).
- Split tunneling is disabled on managed laptops for production network access.
- Never use public Wi-Fi without an active corporate VPN tunnel.

## Password Rotation
Corporate Single Sign-On (SSO), local disk encryption, and privileged service passwords must follow strict rotation and complexity standards.
- Passwords must be **rotated every 90 days**; automated reminders are sent 14 days prior to expiration.
- Minimum length is 16 characters, using a passphrase or company-issued password manager (1Password Enterprise).
- Password reuse across the previous 10 passwords is blocked automatically. Multi-Factor Authentication (MFA) is mandatory on all accounts.

## Incident Reporting
Any suspected phishing email, lost or stolen device, unauthorized data access, or malware alert must be reported immediately—within **1 hour of discovery**.
- Submit an official security incident report using **Form SEC-101** in the IT Security Portal (`Security > Incident Reporting > Form SEC-101`).
- For urgent active breaches (P0/P1), also contact the 24/7 Security Operations Center (SOC) hotline and open an incident channel with `@sec-oncall`.
- Do not attempt to wipe, shut down, or modify a suspected compromised device before the SOC team inspects it.

## Hardware Policy
Acme Corp provides company-managed laptops with full-disk encryption (FileVault / BitLocker) and Endpoint Detection & Response (EDR) pre-installed.
- Personal devices (BYOD) may not access production databases, source code repositories, or confidential HR/finance files.
- Company laptops must remain locked whenever unattended (auto-lock timeout is enforced at 5 minutes).
- All company hardware must be returned to IT Operations on or before the final day of employment or internship.
