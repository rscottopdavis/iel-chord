# Chord — commercial decision intelligence (release source)

Minimal runtime source for Chord, a prototype by Scott Davis for the fictional company Common Chord Global. All data is synthetic, and the as-of date is fixed at 2026-11-24.

A deterministic engine handles partner eligibility, exact margin calculations and policy-based approval routing. AI is optional and manual: you copy a briefing out, and the app validates any response you paste back. The app makes no API calls, needs no keys and sends nothing externally. A human makes every decision.

## Contents
- `streamlit_app.py`: the Streamlit UI (entry point).
- `chord/`: the deterministic engine, validation, presentation, and the AI briefing and response validator.
- `data/`: synthetic CSV datasets. `policies/commercial_policy.json`: approval thresholds.
- `.streamlit/config.toml`: theme. Usage statistics are disabled.
- `requirements.txt`: runtime packages pinned to the tested Python 3.13 environment.

## Run locally (Windows)
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8502 --server.address 127.0.0.1
```

## Streamlit Community Cloud (only after owner approval)
1. Push this folder as the root of a separate, reviewed GitHub repository with fresh history.
2. On share.streamlit.io, choose Create app, then pick the repository and branch. Main file path: `streamlit_app.py`.
3. Under Advanced settings, set Python version to **3.13**. Leave Secrets empty; none are needed.
4. Choose a custom subdomain, if you want one, before sharing the URL.
5. If the repository is public, the app is public. If it is private, set the app's sharing so anyone with the link can view it, if the account allows that.
6. Verify in a signed-out browser: no login prompt, the Sweden, Austria and Finland demo scenarios work, and JSON download works. After inactivity the app sleeps, and the first visitor has to wake it, which can take up to a minute.

**Hosted-demo note.** The decision record shows short policy and data identifiers, which are byte hashes of the policy and data files. On a Linux host such as Streamlit Community Cloud they differ from the identifiers in the Windows test evidence, because the files have different line endings. The calculations, eligibility and review routing are the same.

The full test suite, evaluation evidence and development history stay in the private source repository.
