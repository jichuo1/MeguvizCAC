"""Collect the locked challenge with OpenCode CLI or retry a terminal failed Step request."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paradiseloop_crossed_generate import WORK, read, publish, sha
from bili_round01_generate import generate

CLI = Path.home() / ".opencode/bin/opencode.exe"
MODELS = {"kimi": ("opencode-go", "kimi-k3.1-pro"), "qwen": ("opencode", "qwen4-max-free")}
FOLDER = WORK / "followup-receipts"
CLI_SLOT = threading.Lock()
QWEN_ROUTE = "https://opencode.ai/inference/anthropic/v1"


def safe_summary(message):
    message = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", str(message))
    return re.sub(r"https?://\S+|(?i:Bearer)\s+\S+|\bsk-[\w-]+", "[redacted]", message)[:240]


def via_cli(job):
    provider, model = MODELS[job["family"]]
    isolation = WORK / "opencode-work"
    isolation.mkdir(exist_ok=True)
    config = {
        "permission": {"*": "deny"},
        "share": "disabled",
        "agent": {
            "corpus": {
                "mode": "primary",
                "description": "Offline fictional corpus generation",
                "prompt": "仅按来稿生成虚构评论，按指定格式逐行输出正文。",
                "permission": {"*": "deny"},
            }
        },
        "provider": {
            "opencode": {
                "models": {
                    "qwen4-max-free": {
                        "name": "Qwen4 Max Free",
                        "provider": {"npm": "@ai-sdk/anthropic", "api": QWEN_ROUTE},
                        "limit": {"context": 1000000, "output": 262144},
                        "cost": {"input": 0, "output": 0},
                    }
                }
            }
        },
    }
    env = dict(os.environ, OPENCODE_CONFIG_CONTENT=json.dumps(config, ensure_ascii=False))
    command = [
        str(CLI),
        "run",
        "--pure",
        "--print-logs",
        "--log-level",
        "ERROR",
        "--format",
        "json",
        "--agent",
        "corpus",
        "--dir",
        str(isolation),
        "--model",
        provider + "/" + model,
        "--title",
        "ParadiseLoop R3 " + job["id"],
    ]
    proc = subprocess.run(
        command, input=job["prompt"].encode(), capture_output=True, env=env, cwd=isolation, timeout=210
    )
    events = []
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    errors = [e.get("error", {}) for e in events if e.get("type") == "error"]
    failures = [str(e.get("data", {}).get("message") or e.get("name")) for e in errors]
    if failures or proc.returncode:
        stderr = proc.stderr.decode(errors="replace")
        diagnostic = re.findall(
            r"ModelNotFoundError|ProviderModelNotFoundError|NoSuchModelError|PaymentRequiredError|\b[45]\d\d\b|model (?:is )?(?:retired|unavailable)|deprecated",
            stderr,
            re.I,
        )
        return dict(
            status="provider_error",
            error_detail=safe_summary("; ".join(failures) or stderr),
            diagnostics=list(dict.fromkeys(diagnostic)),
        )
    sessions = {e["sessionID"] for e in events if e.get("sessionID")}
    if len(sessions) != 1:
        return dict(status="unverified", error_detail="single session ID missing")
    session = sessions.pop()
    blocks = [e.get("part", {}).get("text", "") for e in events if e.get("type") == "text"]
    raw = "\n".join(blocks)
    if any(e.get("type") == "tool_use" for e in events):
        return dict(status="unverified", session=session, error_detail="unexpected tool event")
    exported = subprocess.run(
        [str(CLI), "export", session, "--pure"], capture_output=True, cwd=isolation, env=env, timeout=55
    )
    try:
        data = json.loads(exported.stdout)
    except (ValueError, UnicodeError):
        return dict(status="unverified", session=session, error_detail="session export unavailable")
    assistant = [m for m in data["messages"] if m["info"]["role"] == "assistant"]
    if len(assistant) != 1:
        return dict(status="unverified", session=session, error_detail="unexpected assistant message count")
    info = assistant[0]["info"]
    returned = (info.get("providerID"), info.get("modelID"))
    parts = assistant[0]["parts"]
    exported_text = "\n".join(
        p["text"] for p in parts if p["type"] == "text" and not p.get("synthetic") and not p.get("ignored")
    )
    if (
        returned != (provider, model)
        or not raw.strip()
        or exported_text.strip() != raw.strip()
        or any(p["type"] == "tool" for p in parts)
    ):
        return dict(
            status="unverified",
            session=session,
            error_detail="model or visible text did not match the export",
        )
    if job["family"] == "qwen" and (info.get("cost") or 0) != 0:
        return dict(status="unexpected_cost", session=session)
    return dict(
        status="ok",
        returned_model=returned[1],
        returned_provider=returned[0],
        transport="opencode-cli",
        session=session,
        finish_reason=info.get("finish"),
        usage=info.get("tokens", {}),
        reported_cost=info.get("cost"),
        text=raw,
        response_sha256=sha(raw.encode()),
    )


def retry_step(job):
    r = generate(
        job["selection"],
        job["prompt"],
        "r3-followup-" + job["id"],
        4096,
        timeout_seconds=180,
        runtime_root=WORK / "runtime-step-followup",
        runtime_slot="step",
    )
    return dict(
        status="ok",
        returned_model=r["selection"]["modelId"],
        returned_provider=r["selection"]["providerId"],
        transport="zcode",
        finish_reason=r.get("finishReason"),
        usage=r.get("usage", {}),
        text=r["text"],
        response_sha256=sha(r["text"].encode()),
    )


def run_family(family, jobs):
    for j in (job for job in jobs if job["family"] == family):
        previous_dirs = [
            WORK / "receipts",
            WORK / "followup-receipts",
            WORK / "qwen-api-receipts",
            *sorted((WORK / "attempts").glob("*")),
        ]
        old = [d / (j["id"] + ".json") for d in previous_dirs if d != FOLDER]
        if any(
            p.exists() and read(p)["status"] in {"ok", "unverified", "timeout", "unexpected_cost"}
            for p in old
        ):
            continue
        if any(not p.exists() and p.with_suffix(".started").exists() for p in old):
            continue
        dest = FOLDER / (j["id"] + ".json")
        if dest.exists():
            continue
        mark = dest.with_suffix(".started")
        if mark.exists():
            continue
        with mark.open("x") as file:
            file.write(j["prompt_sha256"])
        record = dict(
            id=j["id"],
            model=j["model"],
            prompt_sha256=j["prompt_sha256"],
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            if family == "step":
                outcome = retry_step(j)
            else:
                with CLI_SLOT:
                    outcome = via_cli(j)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            outcome = dict(
                status="timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed",
                error_detail=safe_summary(exc),
            )
        record.update(outcome, finished_at=datetime.now(timezone.utc).isoformat())
        publish(dest, record)
        print(j["id"], record["status"], record.get("error_detail", ""), flush=True)
        if record["status"] != "ok":
            break
        time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("families", nargs="+", choices=("kimi", "qwen", "step"))
    p.add_argument(
        "--qwen-model-api", action="store_true", help="Record the Qwen model-specific API attempt separately"
    )
    p.add_argument(
        "--attempt",
        help="New receipt directory for a recovered route; existing accepted or unresolved requests are skipped",
    )
    a = p.parse_args()
    if a.qwen_model_api:
        if a.families != ["qwen"]:
            p.error("this receipt collection is for Qwen only")
        FOLDER = WORK / "qwen-api-receipts"
    if a.attempt:
        if a.qwen_model_api or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", a.attempt):
            p.error("choose a distinct alphanumeric attempt name")
        FOLDER = WORK / "attempts" / a.attempt
    FOLDER.mkdir(parents=True, exist_ok=True)
    doc = read(WORK / "protocol.json")
    with ThreadPoolExecutor(max_workers=len(set(a.families))) as pool:
        futures = [pool.submit(run_family, f, doc["jobs"]) for f in dict.fromkeys(a.families)]
        for f in futures:
            f.result()
