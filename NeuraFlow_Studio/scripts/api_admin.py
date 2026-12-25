"""Look after the online API: its secrets, its users and their keys, and what it has spent.

    python scripts/api_admin.py init                        make the server's two secrets (once, before it goes online)
    python scripts/api_admin.py user shlok --budget 2       a new user; the key goes into a file, never on the screen
    python scripts/api_admin.py key shlok                   another key for that user
    python scripts/api_admin.py list                        users, budgets, what they spent, their keys' prefixes
    python scripts/api_admin.py revoke 1a2b3c4d             switch a key off by its prefix
    python scripts/api_admin.py budget shlok 1.5            change a monthly budget
    python scripts/api_admin.py usage                       the whole server this month
    python scripts/api_admin.py smoke                       health, a study and its shortlist, with a user made for it
    python scripts/api_admin.py rehearse --checks 2         before a demo: the New study page's own study, and its best
                                                            designs solved with CFD (20 to 30 minutes, $0.25 to $0.45
                                                            each; seconds and nothing for a design solved before)

Keys and the admin token are kept in ~/.neuraflow, outside the project folder, so they are never exported, synced or
committed. A key file holds one key: open it, paste the key into the Studio's New study page, and send it to its
person privately. `init` refuses to run twice, because a new pepper would switch off every key already given out.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://shlokrikki--neuraflow-api.modal.run"
HOME = Path.home() / ".neuraflow"
ADMIN = HOME / "api_admin_token.txt"
SECRET = "neuraflow-api"


def call(method: str, path: str, body: dict | None = None, *, key: str | None = None, admin: bool = False,
         ok: tuple[int, ...] = ()) -> tuple[int, dict | list | None]:
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    if admin:
        h["X-Admin-Token"] = ADMIN.read_text().strip()
    req = urllib.request.Request(URL + path, method=method, headers=h,
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            answer = json.loads(raw)
        except ValueError:
            answer = {"detail": raw[:300].decode(errors="replace")}
        if e.code in ok:
            return e.code, answer
        raise SystemExit(f"{method} {path}: {e.code} {answer}") from None


def save_key(name: str, key: str) -> Path:
    p = HOME / f"api_key_{name}.txt"
    if p.exists():
        p = HOME / f"api_key_{name}_{dt.datetime.now():%Y%m%d_%H%M%S}.txt"
    p.write_text(key + "\n")
    return p


def find(name: str) -> dict:
    users = call("GET", "/v1/admin/users", admin=True)[1]
    hit = [u for u in users if u["email"] == name.lower()]
    if not hit:
        raise SystemExit(f"no user called {name}; there are: {', '.join(u['email'] for u in users) or 'none'}")
    return hit[0]


def init() -> None:
    import modal
    HOME.mkdir(exist_ok=True)
    if ADMIN.exists():
        raise SystemExit(f"{ADMIN} exists already, so the server has its secrets")
    token = secrets.token_urlsafe(32)
    modal.Secret.objects.create(SECRET, {"NEURAFLOW_API_PEPPER": secrets.token_urlsafe(32),
                                         "NEURAFLOW_ADMIN_TOKEN": token})
    ADMIN.write_text(token + "\n")
    print(f"made the Modal secret {SECRET}; the admin token is in {ADMIN}")


# what the New study page sends when nothing on it was changed (runState and serverSpec in web/studio/app.js)
PAGE_SPEC = {"space": {"family": 4, "m": [0, 6], "p4": [2, 6], "l": [0, 4], "p5": [3, 8], "q_values": [0],
                       "xx": [12, 18], "reynolds": [3e6, 3e6], "aoa": [0, 8],
                       "constraints": [{"quantity": "thickness", "kind": "min", "bound": 0.12},
                                       {"quantity": "cl", "kind": "min", "bound": 0.5}]},
             "objective": "max_ld", "n_initial": 64, "batch_size": 16, "max_evaluations": 1000, "shortlist_size": 5,
             "diversity": 0.05, "patience_batches": 1000, "require_mesh_ok": False, "seed": 11,
             "robust": "calibrated", "calibrator": "airfrans-emulator-v3"}


def temporary_user(name: str, budget: float) -> str:
    return call("POST", "/v1/admin/users", {"email": f"{name}_{int(time.time())}", "name": name,
                                            "monthly_budget_usd": budget}, admin=True)[1]["api_key"]


def switch_off(key: str) -> None:
    call("POST", f"/v1/admin/keys/{key.split('_')[1]}/revoke", {}, admin=True)
    assert call("GET", "/v1/me", key=key, ok=(401,))[0] == 401, "a revoked key still works"


def page_study(key: str, name: str) -> tuple[dict, list[dict]]:
    """The study as the web page runs it, with every design it screened."""
    p, t = call("POST", "/v1/projects", {"name": "Studio"}, key=key)[1], time.time()
    st = call("POST", f"/v1/projects/{p['id']}/studies", {"name": name, "spec": PAGE_SPEC, "budget_usd": 1,
                                                          "screening": "emulator"}, key=key)[1]["study"]
    while st["status"] in ("queued", "running") and time.time() - t < 300:
        time.sleep(2)
        st = call("GET", f"/v1/studies/{st['id']}", key=key)[1]
    assert st["status"] == "succeeded", st["status"]
    trials: list[dict] = []
    while len(trials) % 500 == 0 and len(trials) < PAGE_SPEC["max_evaluations"]:
        trials += call("GET", f"/v1/studies/{st['id']}/trials?offset={len(trials)}&limit=500", key=key)[1]["items"]
    b = trials[st["shortlist"][0]]
    print(f"study of {len(trials)} designs in {time.time() - t:.0f} s ({st['summary']['seconds']:.0f} s of search,"
          f" ${st['summary']['cost_usd']}); best {b['design']['label']} at {b['design']['aoa_deg']} degrees,"
          f" L/D {b['uq']['ld']:.1f}")
    return st, trials


def rehearse(checks: int) -> None:
    """Every solved design is kept by its geometry, so when the same study is run on the page during a demo, the check
    of these designs comes back at once with the stored result, and the page says when it was solved."""
    key = temporary_user("rehearsal", 0.45 * checks + 0.05)
    try:
        st, trials = page_study(key, "rehearsal")
        chosen = st["shortlist"][:checks]
        call("POST", f"/v1/studies/{st['id']}/verify", {"trials": chosen}, key=key)
        t = time.time()
        print(f"solving trials {chosen} with OpenFOAM", flush=True)
        while any(c["status"] == "running" for c in st["checks"] or [{"status": "running"}]):
            time.sleep(45)
            st = call("GET", f"/v1/studies/{st['id']}", key=key)[1]
        for c in st["checks"]:
            print(f"trial {c['trial']}: {c['status']} {c['error_kind'] or ''} ${c['cost_usd']}")
        for v in st["summary"].get("verifications", []):
            e, b = v["error_calibrated"], v["bounds_hold"]
            print(f"  {v['design']['label']}: CFD Cl {v['verified']['cl']:.4f} Cd {v['verified']['cd']:.5f}"
                  f" L/D {v['verified']['ld']:.2f}; screening off by Cl {100 * e['cl']:+.2f} %, Cd {100 * e['cd']:+.2f}"
                  f" %; bounds hold {b}; converged {v['converged']}; {v['wall_seconds'] / 60:.0f} min;"
                  f" stored result {v['reused']}")
        print("best design by CFD:", st["summary"].get("recommendation"))
        print(f"done in {(time.time() - t) / 60:.0f} min")
    finally:
        switch_off(key)


def smoke() -> None:
    """The way through the server that the web page takes, except the CFD solve. The user it makes loses its key at
    the end."""
    t0 = time.time()
    print("health", call("GET", "/healthz")[1], f"{time.time() - t0:.1f} s (with the container's start)")
    assert call("GET", "/v1/me", ok=(401,))[0] == 401, "a route answered without a key"
    assert call("GET", "/v1/me", key="nfs_00000000_wrong", ok=(401,))[0] == 401, "a wrong key was accepted"
    key = temporary_user("smoke", 0.05)
    try:
        st, _ = page_study(key, "smoke")
        code, answer = call("POST", f"/v1/studies/{st['id']}/verify", {"trials": st["shortlist"][:1]}, key=key,
                            ok=(402,))
        assert code == 402, "a check above the user's budget was started"
        print("a check above the budget is refused:", answer["detail"])
        assert call("POST", f"/v1/projects/{st['project_id']}/studies",
                    {"name": "x", "spec": PAGE_SPEC, "screening": "field"}, key=key, ok=(422,))[0] == 422
    finally:
        switch_off(key)
    print("the test key is switched off; everything passed in", f"{time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("init", "list", "usage", "smoke"):
        sub.add_parser(name)
    p = sub.add_parser("user")
    p.add_argument("name")
    p.add_argument("--full-name", default="")
    p.add_argument("--budget", type=float, default=2.0, help="US dollars a month")
    sub.add_parser("rehearse").add_argument("--checks", type=int, default=2)
    sub.add_parser("key").add_argument("name")
    sub.add_parser("revoke").add_argument("prefix")
    p = sub.add_parser("budget")
    p.add_argument("name")
    p.add_argument("usd", type=float)
    a = ap.parse_args()
    if a.what == "init":
        init()
    elif a.what == "smoke":
        smoke()
    elif a.what == "rehearse":
        rehearse(a.checks)
    elif a.what == "user":
        u = call("POST", "/v1/admin/users", {"email": a.name, "name": a.full_name, "monthly_budget_usd": a.budget},
                 admin=True)[1]
        print(f"made {u['email']} with ${a.budget:.2f} a month; the key is in {save_key(u['email'], u['api_key'])}")
    elif a.what == "key":
        k = call("POST", f"/v1/admin/users/{find(a.name)['id']}/keys", {}, admin=True)[1]
        print("the new key is in", save_key(a.name.lower(), k["api_key"]))
    elif a.what == "revoke":
        print(call("POST", f"/v1/admin/keys/{a.prefix}/revoke", {}, admin=True)[1])
    elif a.what == "budget":
        print(call("POST", f"/v1/admin/users/{find(a.name)['id']}/budget", {"monthly_budget_usd": a.usd},
                   admin=True)[1])
    elif a.what == "usage":
        print(json.dumps(call("GET", "/v1/admin/usage", admin=True)[1], indent=1))
    else:
        for u in call("GET", "/v1/admin/users", admin=True)[1]:
            keys = ", ".join(k["prefix"] + (" (off)" if k["revoked_at"] else "") for k in u["keys"])
            print(f"{u['email']:<24} ${u['spent_this_month_usd']:.2f} of ${u['monthly_budget_usd']:.2f}   keys: {keys}")


if __name__ == "__main__":
    sys.exit(main())
