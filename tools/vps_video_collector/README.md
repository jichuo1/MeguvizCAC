# MeguvizCAC v4.0 Distributed Video Metadata & Sponsor-Signal Collector

4-VPS (`sv-cn2` Hub + `sv-cn2`, `sv`, `la`, `gc` Workers) distributed Bilibili video metadata, `up_mid`, 2026 sponsor-danmaku consensus, and HD `videoshot` storyboard collector.

## Architecture
- **Hub (`sv-cn2`, `127.0.0.1:18899`)**: `meguviz-video-hub.service`, SQLite WAL at `/srv/meguviz-video-collector/video_collector.sqlite3`, hard firewall `/srv/meguviz-video-collector/v400_frozen_vid_firewall.json`.
- **Workers (`sv-cn2`, `sv`, `la`, `gc`)**: `meguviz-video-worker.service` (+ `meguviz-video-tunnel.service` on remote nodes forwarding `127.0.0.1:18899` over loopback SSH).
- **Zero-Leakage & Zero-PII**: Strictly blocks all frozen `v320` / `eval_frozen` BVids; `up_mid` is stored only in offline collector SQLite for `0/0/0` UP-disjoint splitting; pinned snippets are PII-redacted.

## Common Operations (run on `sv-cn2`)

### 1. Check Live Fleet Status
```bash
TOKEN=$(cat /srv/meguviz-video-collector/hub.token)
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:18899/status | python3 -m json.tool
```

### 2. Import Legacy BSB Snapshot (CSV / CSV.GZ / SQLite / JSONL)
Automatically applies 5-stage committee washing (`hidden==0`, `shadowHidden==0`, `incorrectVotes==0`, `locked==1 OR (votes>=2 & views>=10)`, separates `actionType=="full"`, separates `sponsor` vs `interaction/selfpromo`, filters frozen firewall) and enqueues at Top Priority (`S0_BSB_SPONSOR`):
```bash
/opt/meguviz-hub/.venv/bin/python /opt/meguviz-video-collector/seed_and_bsb.py \
  --import-bsb /path/to/sponsorTimes.csv
```

### 3. Enqueue Fresh 2026 Bilibili Search Seeds
```bash
/opt/meguviz-hub/.venv/bin/python /opt/meguviz-video-collector/seed_and_bsb.py \
  --discover-fresh --fresh-pages 3
```
