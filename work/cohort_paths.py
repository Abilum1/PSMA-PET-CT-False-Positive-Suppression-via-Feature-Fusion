import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(r"E:\017graduate\TumorReading")
BASE = Path(os.environ.get("BENCHMARK_DATA", ROOT / "lung_model_benchmark"))
WEIGHTS = Path(os.environ.get("BENCHMARK_WEIGHTS", ROOT / "肺肿瘤模型权重"))


def cases(modality, on_invalid=None):
    attempted = set()
    idle = time.monotonic()
    waiting = bool(os.environ.get("BENCHMARK_WAIT"))
    timeout = float(os.environ.get("BENCHMARK_WAIT_TIMEOUT", "1800")) if waiting else 1800
    if not 0 < timeout < float("inf"):
        raise ValueError("BENCHMARK_WAIT_TIMEOUT must be a finite positive number")
    while True:
        finished = "prep.finished" if modality == "ct" else "pet.finished"
        final_pass = not waiting or (BASE / finished).exists()
        for case, inputs in available_cases(modality, on_invalid):
            if case not in attempted:
                attempted.add(case)
                yield case, inputs
                idle = time.monotonic()
        if final_pass:
            break
        remaining = timeout - (time.monotonic() - idle)
        if remaining <= 0:
            raise TimeoutError(f"Waited {timeout:g}s for another case or {finished}")
        time.sleep(min(5, remaining))


def available_cases(modality, on_invalid=None):
    if modality not in ("ct", "petct"):
        raise ValueError(f"Unknown modality: {modality}")
    selected = os.environ.get("BENCHMARK_ONLY")
    seen = set()
    for manifest in sorted((BASE / "images").glob("*/manifest.json")):
        if selected is not None and manifest.parent.name != selected:
            continue
        try:
            info = json.loads(manifest.read_text(encoding="utf-8-sig"))
            case = info["case"]
            if (not isinstance(case, str) or not case or case in (".", "..")
                    or any(ch in case for ch in '/\\:*?"<>|') or case != manifest.parent.name or case in seen):
                raise ValueError("Invalid, duplicate, or inconsistent case ID")
            seen.add(case)

            def local(name):
                if not isinstance(name, str):
                    raise ValueError("Image path must be a string")
                name = name.replace("\\", "/").rsplit("/", 1)[-1]
                if not name or name in (".", ".."):
                    raise ValueError("Image filename is missing")
                return str(manifest.parent / name)

            if modality == "ct":
                groups = info["groups"]
                if not isinstance(groups, list) or not groups:
                    raise ValueError("Missing CT groups")
                index = len(groups) - 1
                item = f"{case}_ct{index}", [local(groups[index]["ct"])]
            elif "petct" in info:
                paired = info["petct"]
                tracer = paired["tracer"]
                if not isinstance(tracer, str) or not tracer.strip():
                    raise ValueError("PET tracer is missing")
                if "fdg" not in tracer.lower() and "fluorodeoxyglucose" not in tracer.lower():
                    continue
                item = case, [local(paired["ct"]), local(paired["pet"])]
            else:
                continue
        except (OSError, ValueError, KeyError, TypeError) as error:
            if on_invalid is None:
                raise ValueError(f"{manifest}: {error}") from error
            on_invalid(manifest, error)
            continue
        yield item


def run_batch(modality, branch, process_case):
    from tumor_reading_core import staged_output

    results, invalid = [], {}

    def report_invalid(manifest, error):
        invalid[manifest.parent.name] = {"case": manifest.parent.name, "status": "invalid_manifest",
                                         "error": str(error)}

    code = 0
    try:
        for case, inputs in cases(modality, report_invalid):
            invalid.pop(case if modality == "petct" else case.rsplit("_ct", 1)[0], None)
            print(branch, case, "started", flush=True)
            try:
                status = process_case(case, inputs)
                results.append({"case":case, "status":status})
                print(branch, case, status, flush=True)
            except Exception as error:
                results.append({"case":case, "status":"failed", "error":f"{type(error).__name__}: {error}"})
                print(f"ERROR {branch} {case}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                if os.environ.get("TUMOR_READING_DEBUG") == "1":
                    import traceback
                    traceback.print_exc()
    except KeyboardInterrupt:
        results.append({"status": "interrupted", "error": "Batch interrupted"})
        code = 130
    except (OSError, ValueError) as error:
        results.append({"status": "batch_error", "error": str(error)})
    results.extend(invalid.values())
    if not results:
        results.append({"status":"empty_batch", "error":"No eligible cases selected"})
    failed = [r for r in results if r["status"] not in ("success", "cached")]
    if failed:
        code = code or 1
        for row in failed:
            if row["status"] != "failed":
                print(f"ERROR {branch}: {row.get('case', '')} {row['error']}", file=sys.stderr, flush=True)
    report = BASE / "inference_reports" / f"{branch}-{uuid4().hex[:12]}.json"
    with staged_output(report) as stage:
        stage.write_text(json.dumps({"branch":branch, "exit_code":code, "cases":results},indent=2),encoding="utf-8")
        stage.replace(report)
    print(f"{branch} report: {report}", flush=True)
    return code
