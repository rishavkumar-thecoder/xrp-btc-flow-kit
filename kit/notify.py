# -*- coding: utf-8 -*-
"""notify.py — optional Telegram push of a TINY summary. No-op when secrets are absent.

Secrets (GitHub Actions): TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.
This is the only module that talks to a non-market host; it never touches exchange
endpoints and never sends market data — only a few lines of text.
"""
import os, sys, json, urllib.request, urllib.parse


def send(text):
    tok = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("NOTIFY SKIPPED (no TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return False
    data = urllib.parse.urlencode(dict(chat_id=chat, text=text[:4000],
                                       disable_web_page_preview="true")).encode()
    req = urllib.request.Request("https://api.telegram.org/bot%s/sendMessage" % tok, data=data)
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()
    print("NOTIFY SENT (%d chars)" % len(text))
    return True


def summary_text(path):
    r = json.load(open(path, encoding="utf-8"))
    lines = ["FLOW KIT %s" % r.get("status", "?"),
             "days=%d  engine=%s" % (len(r.get("days", [])), r.get("engine_sha256", "")[:12]),
             "certified: %s" % (", ".join(r.get("certified", [])) or "NONE")]
    cells = r.get("cells", {})
    rank = sorted(cells.items(), key=lambda kv: -kv[1]["aggregate"]["net50_total"])[:5]
    for cid, c in rank:
        g = c["aggregate"]
        lines.append("%-20s n=%3d net13=%+8.1f net50=%+8.1f green50=%d/%d rubric=%d/%d"
                     % (cid, g["trades"], g["net13_total"], g["net50_total"],
                        g["days_net50_positive"], g["days"], g["rubric"]["passed"], g["rubric"]["of"]))
    lines.append("descriptive teacher result — not evidence, nothing promoted")
    return "\n".join(lines)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "data/results/results.json"
    send(summary_text(p))
