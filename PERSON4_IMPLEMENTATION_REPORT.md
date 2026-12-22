# Person 4 implementation report
## Built
A separate Streamlit app (`frontend/dashboard.py`): sign-in with MFA, cameras and health, events with filters, timeline, evidence status, review and export, tracks, cases, reviews, audit, outbox replay, assistant, account.
No existing file was modified. New: `frontend/`, `knowledge/sop/`, `tests/test_person4_frontend.py`, `requirements-frontend.txt`, two Person 4 documents.

## Backend, auth, permissions
REST calls to `/api/v1`. Tokens live in Streamlit session memory; expired access tokens are refreshed once with rotation. Pages and actions follow `/auth/me` permissions; the backend enforces roles and site scope.

## Assistant and restrictions
Sources: confirmed events linked to the chosen case (allowlisted fields, first 20 links) and approved SOP sections (keyword search). The module receives only a GET function and the model has no tools. The LLM URL must be loopback. A draft citing no source or an unknown ID is withheld. No SOP content ships.

## Tests run (Linux, Python 3.12)
- 32 passed: 3 new tests plus backend tests, excluding `test_p1_p2_p3_full_integration.py`.
- That file failed at collection: torch not installed.
- Live smoke test against the backend (mock VMS, empty database, admin user): each page loaded without errors; logout worked.

## Not verified
Windows, a real LLM, pages with real records, review/replay/export/MFA clicks, token expiry, non-admin roles in the UI, Person 1/2 tests under `tests/`.

## Limitations
- Citation check confirms IDs only, not that the text supports the claim. A reviewer must check it.
- Keyword search does not match Arabic questions to English SOPs. Arabic/English quality is not evaluated.
- Interface is mostly English, left-to-right.
- No case creation/editing, password change/reset, recovery-code MFA disable, registration, OIDC or video playback screens.
- Audit view has no actor filter; event filters have no date range.
- Assistant lists the first 50 cases; no time-range selection or audit of questions.
