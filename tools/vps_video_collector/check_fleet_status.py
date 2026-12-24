#!/usr/bin/env python3
"""Quick one-shot CLI to inspect the 5-VPS MeguvizCAC v4.0 Video Collector status from Windows."""
from __future__ import annotations

import json
import subprocess
import sys


def main() -> None:
    remote = r"""
TOK=$(cat /srv/meguviz-video-collector/hub.token)
curl -sf -H "Authorization: Bearer $TOK" http://127.0.0.1:18899/status
"""
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "sv-cn2", remote],
        capture_output=True, text=True, timeout=20,
    )
    if r.returncode != 0:
        print("ERROR:", r.stderr, file=sys.stderr)
        sys.exit(1)
    d = json.loads(r.stdout)
    print(json.dumps(d, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
