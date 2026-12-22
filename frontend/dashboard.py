import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import streamlit as st
from frontend.api import Client, ApiError, seg
from frontend.assistant import answer
st.set_page_config(page_title="SENTINEL Operations", layout="wide")
api = st.session_state.setdefault("api", Client())
if not api.tokens:
    st.title("SENTINEL sign in / تسجيل الدخول")
    with st.form("login"):
        u = st.text_input("Username"); p = st.text_input("Password", type="password"); c = st.text_input("MFA code (if enabled)")
        if st.form_submit_button("Sign in"):
            try: api.login(u, p, c); st.rerun()
            except ApiError as e: st.error(str(e))
    st.stop()
def table(rows, empty="No records match."):
    st.dataframe(rows) if rows else st.info(empty)
def paged(path, **f):
    off = st.number_input("Offset", 0, step=50, key=path)
    d = api.get(path, limit=50, offset=off, **f); st.caption(f"{d['total']} total"); table(d["items"]); return d["items"]
def pick(label, rows, key):
    return st.selectbox(label, [r[key] for r in rows], index=None) if rows else None
def cameras():
    if "vms:read" in perms:
        v = api.get("/vms/health")
        if v.get("is_mock"): st.warning("MOCK VMS in use. No real VMS is connected.")
        st.json(v, expanded=False)
    cid = pick("Camera", paged("/cameras"), "camera_id")
    if cid:
        h = api.get(f"/cameras/{seg(cid)}/health")
        if not h.get("clock_sync_verified"): st.warning("Clock sync unverified. Do not compare times across cameras.")
        if not h.get("bridge_snapshot_fresh"): st.error("Stale telemetry: the bridge snapshot is not fresh.")
        st.json(h)
def events():
    a, b, c = st.columns(3)
    f = dict(site_id=a.text_input("Site"), camera_id=b.text_input("Camera ID"), review_state=c.selectbox("Review state", ["", "pending", "confirmed", "rejected", "uncertain"]))
    eid = pick("Event", paged("/events", **f), "event_id")
    if "events:export" in perms and st.button("Prepare export (audited)"):
        st.download_button("Download JSON", json.dumps(api.get("/events/export", **f)), "events.json")
    if not eid: return
    t = api.get(f"/events/{seg(eid)}/timeline"); e = t["event"]
    st.info("Identity verified by a reviewer." if e.get("identity_verified") else "identity_verified=false. A track is not a person's identity.")
    st.json(e, expanded=False); st.subheader("Track segment (local to one camera)"); st.json(t.get("segment") or {})
    st.subheader("Reviews"); table(t.get("reviews"), "No decisions yet.")
    if "evidence:read" in perms:
        st.subheader("Evidence")
        for v in t.get("evidence") or []:
            state = v["status"] if v.get("available") or v["status"] != "available" else "unavailable"
            st.write(f"{v['evidence_id']}: {state}. {v.get('unavailability_reason') or ''} Expires: {v.get('expires_at') or 'not set'}")
        if not t.get("evidence"): st.info("No evidence registered.")
    if "events:review" in perms:
        with st.form("review"):
            s = st.radio("Decision", ["confirmed", "rejected", "uncertain", "pending"], index=None); n = st.text_area("Reason")
            if st.form_submit_button("Save decision") and s and n.strip():
                api.post(f"/events/{seg(eid)}/review", {"review_state": s, "note": n}); st.success("Decision saved")
def tracks():
    paged("/tracks", camera_id=st.text_input("Camera ID"))
def cases():
    cid = pick("Case", paged("/cases", status=st.selectbox("Status", ["", "open", "in_review", "closed", "archived"])), "case_id")
    if cid: st.json(api.get(f"/cases/{seg(cid)}"))
def reviews():
    paged("/reviews", event_id=st.text_input("Event ID"))
def audit():
    paged("/audit-logs", action=st.text_input("Action"), resource_type=st.text_input("Resource type"))
def outbox():
    rows = paged("/outbox", status=st.selectbox("Status", ["", "pending", "failed", "dead_letter", "delivered"]))
    oid = pick("Replay record", [r for r in rows if r["status"] in ("failed", "dead_letter")], "id")
    if oid and st.checkbox("I confirm this audited replay") and st.button("Replay"):
        api.post(f"/outbox/{seg(oid)}/replay"); st.success("Re-queued")
def assistant():
    st.caption("Read-only. Uses confirmed events in one case and approved SOPs.")
    cid = pick("Case", api.get("/cases", limit=50)["items"], "case_id")
    q = st.text_input("Question / السؤال", max_chars=500)
    if cid and q and st.button("Ask"):
        try:
            r = answer(api.get, cid, q); st.write(f"Draft ({r['status']})"); st.text(r["text"])
            for s in r["sources"]: st.expander(s["id"]).text(s["text"])
        except Exception: st.error("Assistant unavailable. Use the Cases and Events pages.")
def account():
    st.json(me)
    if not me["mfa_enabled"]:
        if st.button("Start MFA enrollment"): st.code(api.post("/auth/mfa/enroll")["provisioning_uri"])
        code = st.text_input("Authenticator code")
        if code and st.button("Enable MFA"): st.code("\n".join(api.post("/auth/mfa/enable", {"code": code})["recovery_codes"]))
PAGES = {"Cameras / الكاميرات": (cameras, "cameras:read"), "Events / الأحداث": (events, "events:read"), "Tracks": (tracks, "tracks:read"), "Cases / الحالات": (cases, "cases:read"), "Reviews": (reviews, "events:read"), "Audit": (audit, "audit:read"), "Outbox": (outbox, "system:manage"), "Assistant / المساعد": (assistant, "cases:read"), "Account": (account, None)}
try:
    me = api.get("/auth/me"); perms = set(me["permissions"])
    name = st.sidebar.radio("SENTINEL", [k for k, (_, p) in PAGES.items() if p is None or p in perms])
    st.sidebar.caption(f"{me['username']} | sites: {'all' if me['allowed_sites'] is None else ', '.join(me['allowed_sites']) or 'none'}")
    if st.sidebar.button("Sign out"):
        try: api.logout()
        finally: st.session_state.clear(); st.rerun()
    st.header(name); PAGES[name][0]()
except ApiError as e:
    st.error(str(e))
    if not api.tokens: st.button("Sign in again")
