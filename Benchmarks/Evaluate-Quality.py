"""Paired local quality evaluations for the Qwen4 Spark engine (Python 3.12+, stdlib)."""
import argparse
import ast
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".build" / "quality"
DATA = CACHE / "data"
DRIVER = ROOT / "Benchmarks" / "QualityRunner.swift"
COMPONENTS = ["Sources/" + name for name in
              ("CCudaBridge", "QwenCUDA", "QwenTokenizer", "QwenNGram", "QwenCore")]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def show(*args):
    print(*args, flush=True)


def build(revision):
    """Use the same tiny JSONL entry point, separate SwiftPM outputs and separate NVRTC sources."""
    base = CACHE / "builds"
    if revision == "worktree":
        sources = [ROOT / "Package.swift"]
        for name in COMPONENTS:
            sources.extend(sorted(f for f in (ROOT / name).rglob("*") if f.is_file()))
        entries = {f.relative_to(ROOT).as_posix(): f.read_bytes() for f in sources}
        label = "worktree"
    else:
        commit = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                          revision + "^{commit}"], cwd=ROOT, text=True).strip()
        archive = subprocess.check_output(["git", "archive", commit, "Package.swift", *COMPONENTS], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            entries = {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}
        label = commit[:12]
    entries["Sources/QwenEngineCLI/main.swift"] = DRIVER.read_bytes()
    # Match checkout line endings for the CUDA source cache key and driver build.
    entries = {key: value.replace(b"\r\n", b"\n") for key, value in entries.items()}
    signature = sha(json.dumps({k: sha(v) for k, v in entries.items()}, sort_keys=True).encode())
    dest = base / signature[:16]
    for name, data in entries.items():
        path = dest / name
        if not path.is_file() or path.read_bytes() != data:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    show("Building", label, signature[:16])
    subprocess.run(["swift", "build", "-c", "release", "--product", "qwen-engine"], cwd=dest, check=True)
    exe = dest / ".build" / "release" / ("qwen-engine.exe" if os.name == "nt" else "qwen-engine")
    if not exe.is_file():
        raise FileNotFoundError(exe)
    return label, signature, dest, exe


# Raw source files, except ARC which the HF rows endpoint returns in pages.
DATASETS = {
    "arc.jsonl": ("https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc"
                  "&config=ARC-Challenge&split=test&offset={}&length=100",
                  "c004185f74047b4007e01016779edb03b8b6e48a0dd28444ee4f58af88c5b2fe"),
    "deduction.json": ("https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/"
                       "logical_deduction_five_objects.json",
                       "d2df31394b903b7f0e085d42a69572a092987856eac076799017d70ef266fa8f"),
    "cruxeval.jsonl": ("https://raw.githubusercontent.com/facebookresearch/cruxeval/main/data/cruxeval.jsonl",
                       "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"),
    "gsm8k.jsonl": ("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
                    "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
}


def download(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as resp:
                return resp.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def verify_data():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in DATASETS.items():
        path = DATA / name
        if path.exists():
            blob = path.read_bytes()
        elif name == "arc.jsonl":
            lines = []
            for offset in range(0, 1172, 100):
                page = json.loads(download(url.format(offset)))
                for entry in page["rows"]:
                    lines.append(json.dumps(entry["row"], sort_keys=True, separators=(",", ":")) + "\n")
            blob = "".join(lines).encode()
        else:
            blob = download(url)
        if sha(blob) != digest:
            raise ValueError(f"{name}: SHA-256 mismatch, verify the data before comparing scores")
        if not path.exists():
            path.write_bytes(blob)


def rows(name):
    return [json.loads(line) for line in (DATA / name).read_bytes().splitlines()]


def questions():
    """Yield (request, answer key). Only the request goes to the engine."""
    choice = "Reply with only the letter of the correct answer.\n\n"
    for item in rows("arc.jsonl"):
        labels = item["choices"]["label"]
        options = "\n".join(f"({chr(65 + i)}) {s}" for i, s in enumerate(item["choices"]["text"]))
        prompt = choice + item["question"] + "\n" + options
        yield dict(id="arc:" + item["id"], prompt=prompt, effort="off", limit=16), chr(65 + labels.index(item["answerKey"]))
    for i, item in enumerate(json.loads((DATA / "deduction.json").read_bytes())["examples"]):
        yield dict(id=f"bbh:{i}", prompt=choice + item["input"], effort="off", limit=16), item["target"][1]
    for item in rows("cruxeval.jsonl"):
        prompt = ("Predict the return value of the Python call below. Reply with only the Python literal, "
                  "quoting strings. Do not include a code fence or explanation.\n\n"
                  + item["code"] + "\n\nf(" + item["input"] + ")")
        yield dict(id="crux:" + item["id"], prompt=prompt, effort="off", limit=256), item["output"]
    # Exclude the first problem, which doubles as a performance benchmark.
    problems = list(enumerate(rows("gsm8k.jsonl")))[1:]
    problems.sort(key=lambda p: sha(("spark-quality-v1:" + p[1]["question"]).encode()))
    for i, item in problems[:100]:
        prompt = ("Solve this math problem. End your response with a line containing #### followed by "
                  "only the numerical answer, without units or currency symbols.\n\n" + item["question"])
        yield dict(id=f"gsm8k:{i}", prompt=prompt, effort="high", limit=2048), item["answer"].rsplit("#### ", 1)[1]


def evaluate(engine, requests, models, speculative=True, full_weights=False, fresh=False):
    label, signature, dest, exe = engine
    discriminator = {
        "engine": signature, "requests": sha(json.dumps(requests, sort_keys=True).encode()),
        "dflash2": speculative, "full_weights": full_weights,
        "models": [(str(path), path.stat().st_size, path.stat().st_mtime_ns)
                   for model in models for path in sorted(model.glob("*")) if path.is_file()],
    }
    key = sha(json.dumps(discriminator, sort_keys=True).encode())[:16]
    suffix = f"-{time.time_ns()}" if fresh else ""
    out = CACHE / "runs" / f"{signature[:16]}-{key}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(discriminator, indent=2), encoding="utf-8")
    log = out / "stderr.log"
    results = out / "predictions.jsonl"
    done = {}
    if results.exists():
        for line in results.read_bytes().splitlines():
            response = json.loads(line)
            if response["id"] in done:
                raise ValueError(f"Duplicate prediction in {results}")
            done[response["id"]] = response
    show(label, out.name, f"resuming at {len(done)}/{len(requests)}")
    if not done.keys() <= {req["id"] for req in requests}:
        raise ValueError(f"Unexpected prediction in {results}")
    if len(done) == len(requests):
        return done
    env = os.environ.copy()
    for name in ("QWEN_PACK_BF16", "QWEN_PACK_EXPERT_SCALES", "QWEN_HEAD_INDEX", "QWEN_DRAFT_GAIN", "QWEN_PROMPT_LOOKUP"):
        env.pop(name, None)
    if full_weights:
        env["QWEN_PACK_BF16"] = "0"
        env["QWEN_PACK_EXPERT_SCALES"] = "0"
        env["QWEN_HEAD_INDEX"] = "0"
    start = time.monotonic()
    with log.open("ab") as err, results.open("ab") as output, subprocess.Popen(
            [str(exe), *map(str, models)], cwd=dest, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=err) as proc:
        previous = None
        for req in requests:
            if req["id"] in done:
                continue
            suite = req["id"].split(":")[0]
            if suite != previous:
                show(label, suite, "starting after", len(done), "cases")
                previous = suite
            proc.stdin.write(json.dumps(dict(req, speculative=speculative)).encode() + b"\n")
            proc.stdin.flush()
            raw = proc.stdout.readline()
            if not raw:
                raise RuntimeError(f"Runner stopped on {req['id']}. See {log}")
            response = json.loads(raw)
            if response["id"] != req["id"]:
                raise RuntimeError(f"Mismatched response for {req['id']}")
            ids = response.pop("tokens")
            response["digest"] = sha(struct.pack(f"<{len(ids)}i", *ids))
            response["generated"] = len(ids)
            done[response["id"]] = response
            output.write(json.dumps(response).encode() + b"\n")
            output.flush()
            if len(done) % 100 == 0 or len(done) == 1:
                show(label, f"{len(done)}/{len(requests)}", f"{time.monotonic() - start:.1f}s")
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Runner failed. See {log}")
    show(label, f"finished {len(done)} in {time.monotonic() - start:.1f}s")
    return done


def default_models():
    return [Path.home() / "models" / ("Qwen4-35B-A3B-" + suffix) for suffix in ("NVFP4", "Dflash2")]


def parse(suite, answer):
    s = answer.strip()
    if suite in ("arc", "bbh"):
        # Accept a leading option. Ignore any explanation after the choice.
        m = re.match(r"^(?:\*\*)?(?:\(([A-E])\)|([A-E])\b)", s)
        return (m[1] or m[2]) if m else None
    if suite == "gsm8k":
        # No hunting through intermediate calculations for a matching number.
        final = s.splitlines()[-1].strip() if s else ""
        number = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
        m = re.fullmatch(r"####\s*(" + number + ")", final)
        if not m and "\n" not in s:
            m = re.fullmatch("(" + number + ")", s)
        return Decimal(m[1].replace(",", "")) if m else None
    if suite != "crux":
        raise ValueError(suite)
    # Only consume a bounded Python literal. Never run generated code.
    m = re.fullmatch(r"\x60{3}(?:python)?\s*\n(.*?)\n\x60{3}", s, re.DOTALL)
    if m:
        s = m[1].strip()
    if len(s) > 4096:
        return None
    try:
        value = ast.literal_eval(s)
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return None
    return type(value), value


def score(requests, keys, results):
    """A missing or malformed model answer is a miss. No dropped items."""
    if set(results) != {req["id"] for req in requests}:
        raise ValueError("Predictions and requests differ")
    graded = {}
    for req in requests:
        uid = req["id"]
        suite = uid.split(":")[0]
        actual = parse(suite, results[uid]["answer"])
        expected = parse(suite, keys[uid])
        if expected is None:
            raise ValueError(f"Malformed answer key for {uid}")
        graded[uid] = (actual == expected, actual is None)
    return graded


def summarize(requests, keys, runs):
    """For each candidate, compare each item with the first run before aggregating."""
    reference = next(iter(runs))
    graded = {label: score(requests, keys, results) for label, results in runs.items()}
    suite_ids = {}
    for req in requests:
        suite_ids.setdefault(req["id"].split(":")[0], []).append(req["id"])
    summary = {}
    for suite, ids in suite_ids.items():
        summary[suite] = {}
        for label, predictions in runs.items():
            rows = [predictions[uid] for uid in ids]
            correct = sum(graded[label][uid][0] for uid in ids)
            stats = dict(n=len(ids), correct=correct, accuracy=round(100 * correct / len(ids), 3),
                         unparsed=sum(graded[label][uid][1] for uid in ids),
                         reached_limit=sum(row["stop"] == "length" for row in rows),
                         generated_tokens=sum(row["generated"] for row in rows),
                         verification_blocks=sum(row["verifiedBlocks"] for row in rows),
                         token_sha256=sha(b"".join(bytes.fromhex(row["digest"]) for row in rows)))
            if label != reference:
                same_tokens = [uid for uid in ids if predictions[uid]["digest"] == runs[reference][uid]["digest"]]
                same_answers = [uid for uid in ids if predictions[uid]["answer"] == runs[reference][uid]["answer"]]
                losses = [uid for uid in ids if graded[reference][uid][0] and not graded[label][uid][0]]
                gains = [uid for uid in ids if not graded[reference][uid][0] and graded[label][uid][0]]
                stats.update(identical_tokens=len(same_tokens), identical_answers=len(same_answers),
                             regressions=losses, improvements=gains)
            summary[suite][label] = stats
            show(f"{suite:6} {label:20} {correct:4}/{len(ids)} ({stats['accuracy']:.2f}%)",
                 f"unparsed {stats['unparsed']}, capped {stats['reached_limit']}",
                 "" if label == reference else
                 f"| vs {reference}: {len(same_tokens)} identical token streams, -{len(losses)} +{len(gains)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revisions", nargs="+", default=["413a1d2", "7c7349e", "worktree"],
                        help="Trusted git revisions to build. First is the comparison baseline.")
    parser.add_argument("--model", type=Path, default=default_models()[0])
    parser.add_argument("--dflash-dir", type=Path, default=default_models()[1])
    parser.add_argument("--per-suite", type=int, help="Run only the first N cases of each suite for a smoke test")
    parser.add_argument("--reference", type=int, metavar="N", default=0,
                        help="Also compare the last revision against greedy decoding with the original "
                             "BF16 matrices and FP8 scales, without DFlash2, on the first N cases of each suite")
    parser.add_argument("--report", type=Path, default=CACHE / "summary.json")
    parser.add_argument("--fresh", action="store_true", help="Generate new predictions even if cached")
    parser.add_argument("--require-identical", action="store_true",
                        help="Fail after writing the report if any pair of token streams differs")
    args = parser.parse_args()
    if args.reference < 0 or (args.per_suite is not None and args.per_suite <= 0):
        parser.error("Select a positive number of cases")
    models = [args.model.resolve(), args.dflash_dir.resolve()]
    for model in models:
        if not (model / "config.json").is_file():
            parser.error(f"No model config at {model}")
    verify_data()
    cases = list(questions())
    keys = {req["id"]: key for req, key in cases}
    if len(keys) != 2322 or len(cases) != len(keys):
        raise ValueError("Expected 2,322 unique cases")
    requests = [req for req, _ in cases]

    def subset(n):
        counts = {}
        for req in requests:
            suite = req["id"].split(":")[0]
            counts[suite] = counts.get(suite, 0) + 1
            if counts[suite] <= n:
                yield req

    if args.per_suite:
        requests = list(subset(args.per_suite))
    runs = {}
    sources = {}
    for revision in args.revisions:
        engine = build(revision)
        label, signature, _, _ = engine
        if label in runs:
            parser.error(f"Duplicate build name: {label}")
        sources[label] = signature
        runs[label] = evaluate(engine, requests, models, fresh=args.fresh)
    report = dict(engine_sha256=sources, request_sha256=sha(json.dumps(requests, sort_keys=True).encode()),
                  dflash2=summarize(requests, keys, runs))
    if args.reference:
        selected = list(subset(args.reference))
        greedy = evaluate(engine, selected, models, speculative=False, full_weights=True, fresh=args.fresh)
        paired = {req["id"]: runs[label][req["id"]] for req in selected}
        report["reference"] = summarize(selected, keys, {"greedy-unpacked": greedy, label: paired})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    show("Wrote", args.report)
    if args.require_identical:
        for section in ("dflash2", "reference"):
            for suite, builds in report.get(section, {}).items():
                for label, stats in builds.items():
                    if stats.get("identical_tokens", stats["n"]) != stats["n"]:
                        raise SystemExit(f"Token mismatch for {section} / {suite} / {label}")


if __name__ == "__main__":
    main()
