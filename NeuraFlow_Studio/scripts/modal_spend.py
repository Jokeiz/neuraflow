"""Modal spend this month: the billing cycle's metered total, and the daily report by app.

    python scripts/modal_spend.py [--start 2026-11-01] [--end 2026-12-01] [--out file.json]

The project runs inside Modal's free monthly credit (30 dollars), so every training run is checked against
what is left. total_usd is the billing cycle's metered cost (Workspace.billing.summary), which is current
within minutes; the daily report by app (Workspace.billing.report) can lag by a day or more, so by_day and
by_app may trail the total. (1 December 2026: the old modal.billing.workspace_billing_report is deprecated and
returned nothing for the current day, which is why the summary is used now.) A daily report may span at most
31 days, so the total of a past month needs both --start and --end (11 December 2026).
"""
import argparse
import datetime as dt
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="")
    ap.add_argument("--end", default="", help="end of the report, exclusive; a daily report spans 31 days at most")
    ap.add_argument("--out", default="", help="also write the summary to this JSON file")
    a = ap.parse_args()
    today = dt.datetime.now(dt.timezone.utc)
    start = (dt.datetime.fromisoformat(a.start).replace(tzinfo=dt.timezone.utc) if a.start
             else today.replace(day=1, hour=0, minute=0, second=0, microsecond=0))
    try:
        import modal
        billing = modal.Workspace.from_context().billing
    except Exception as e:
        print("billing not available:", type(e).__name__, str(e)[:300])
        return
    end = dt.datetime.fromisoformat(a.end).replace(tzinfo=dt.timezone.utc) if a.end else None
    summary = {"since": start.date().isoformat(),
               "until": end.date().isoformat() if end else today.isoformat(timespec="minutes")}
    if not end:                 # the same moment on our clocks; Modal's days change at 5:30 in the morning here
        summary["until_ist"] = (today + dt.timedelta(hours=5, minutes=30)).replace(tzinfo=None).isoformat(
            timespec="minutes")
    try:
        if not end:                      # the current billing cycle only means something for the month in progress
            s = billing.summary()
            summary["cycle"] = {"start": s.start.date().isoformat(), "end": s.end.date().isoformat(),
                                "metered_usd": round(float(s.metered_cost), 2),
                                "breakdown": {k: round(float(v), 2) for k, v in s.metered_cost_breakdown.items()},
                                "adjustments": {k: round(float(v), 2) for k, v in s.adjustments.items()}}
    except Exception as e:
        summary["cycle_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    by_app, by_day, total = defaultdict(float), defaultdict(float), 0.0
    try:
        for r in (billing.report(start=start, end=end, resolution="d") if end
                  else billing.report(start=start, resolution="d")):
            c = float(r.cost or 0)
            by_app[r.description or r.object_id or "?"] += c
            by_day[str(r.interval_start)[:10]] += c
            total += c
    except Exception as e:
        summary["report_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    cycle_total = summary.get("cycle", {}).get("metered_usd")
    # the cycle total is the reliable number when the report starts at the cycle start
    summary["total_usd"] = cycle_total if (cycle_total is not None and not a.start and not a.end) else round(total, 2)
    summary["report_total_usd"] = round(total, 2)
    summary["by_day"] = {k: round(v, 2) for k, v in sorted(by_day.items())}
    summary["by_app"] = {k: round(v, 2) for k, v in sorted(by_app.items(), key=lambda kv: -kv[1])[:15]}
    print(json.dumps(summary, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
