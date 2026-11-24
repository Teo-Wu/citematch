"""Ask the public OpenAlex API (unauthenticated) about the missing works."""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

S = Path(sys.argv[1])
LIMIT = int(sys.argv[2])
rows = [json.loads(line) for line in open(S / "missing_map.jsonl")]
BASE = "https://api.openalex.org/works/"
SELECT = "id,doi,title,publication_year,type,ids"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


opener = urllib.request.build_opener(NoRedirect)


def get(path):
    url = BASE + path + "?" + urllib.parse.urlencode({"select": SELECT})
    time.sleep(0.5)
    try:
        with opener.open(url, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode()), ""
    except urllib.error.HTTPError as err:
        return err.code, None, err.headers.get("Location", "") or ""
    except Exception as err:  # noqa: BLE001
        return -1, None, type(err).__name__


n = 0
with open(S / "api_check.jsonl", "w") as out:
    # A few id rechecks first, then every DOI lookup.
    for row in rows[:: max(1, len(rows) // 8)][:8]:
        code, body, loc = get(row["old_id"])
        n += 1
        out.write(json.dumps({"kind": "id", "old_id": row["old_id"], "status": code,
                              "location": loc, "body": body}) + "\n")
    for row in rows:
        if not row["doi"] or n >= LIMIT:
            continue
        code, body, loc = get("doi:" + row["doi"])
        n += 1
        out.write(json.dumps({"kind": "doi", "old_id": row["old_id"], "doi": row["doi"],
                              "status": code, "location": loc, "body": body}) + "\n")
print(n)
