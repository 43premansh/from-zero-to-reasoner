#!/usr/bin/env python3
"""
Check WiDS "From Zero to Reasoner" submissions at a tag.

For every fork it: finds the tag (case-insensitive), clones that snapshot,
checks the required files for that tag, and scans for leaked tokens and
model weights. Uses only the Python standard library and git.

Mentor, every fork in the registration sheet (CSV export of the form):
    python tools/check_submissions.py --tag week1 --registrations registrations.csv

Mentee, check your own fork before the deadline:
    python tools/check_submissions.py --tag week1 --fork https://github.com/<you>/from-zero-to-reasoner

Outputs go to submissions/<tag>/: one folder per fork (the snapshot that is
graded), report.csv and report.md. A missing tag falls back to the latest
main branch once per mentee; this is recorded in submissions/fallbacks.json.
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TAGS = ["week1", "week2", "midterm", "week4", "week5", "endterm"]
REPO_NAME = "from-zero-to-reasoner"
WEIGHT_EXT = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"}
MAX_FILE_MB = 50
TOKEN_PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "GitHub token": re.compile(r"\b(ghp|github_pat)_[A-Za-z0-9_]{30,}\b"),
    "W&B API key": re.compile(r"WANDB_API_KEY\s*[=:]\s*['\"]?[0-9a-f]{40}"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{32,}\b"),
}
TEXT_EXT = {".py", ".ipynb", ".md", ".txt", ".yaml", ".yml", ".json", ".cfg", ".toml", ".sh", ".env", ""}


# ---------------------------------------------------------------- helpers
def words(p: Path) -> int:
    try:
        return len(p.read_text(errors="ignore").split())
    except OSError:
        return 0


def exists(root, rel):
    return (root / rel).is_file()


def has_code(d: Path) -> bool:
    return d.is_dir() and any(f.suffix in (".py", ".ipynb") for f in d.rglob("*") if f.is_file())


def contains(root, rel, *needles):
    p = root / rel
    if not p.is_file():
        return False
    t = p.read_text(errors="ignore")
    return all(n in t for n in needles)


# ------------------------------------------------------- checks per tag
def checks_week1(r):
    return [
        ("week1/reinforce_cartpole.py with baseline finished",
         exists(r, "week1/reinforce_cartpole.py")
         and not contains(r, "week1/reinforce_cartpole.py", "Finish TODOs 1-3 to enable --baseline")),
        ("week1/baseline_vs_vanilla.png", exists(r, "week1/baseline_vs_vanilla.png")),
        ("week1/NOTE.md (at least 80 words)", words(r / "week1/NOTE.md") >= 80),
    ]


def checks_week2(r):
    return [
        ("week2/RESULTS.md (at least 50 words)", words(r / "week2/RESULTS.md") >= 50),
        ("notebook or script in week2/", has_code(r / "week2")),
    ]


def checks_midterm(r):
    return [
        ("GRPO code (.py/.ipynb) in week3/", has_code(r / "week3")),
        ("week3/reward_curve.png", exists(r, "week3/reward_curve.png")),
        ("week3/NOTES.md (at least 80 words)", words(r / "week3/NOTES.md") >= 80),
    ]


def checks_week4(r):
    return [
        ("final/task.py with generate() and reward()",
         contains(r, "final/task.py", "def generate", "def reward")),
        ("final/week4_reward_curve.png", exists(r, "final/week4_reward_curve.png")),
    ]


def checks_week5(r):
    cfg = r / "final/configs"
    return [
        ("final/task.py with generate() and reward()",
         contains(r, "final/task.py", "def generate", "def reward")),
        ("final/train.py", exists(r, "final/train.py")),
        ("final/configs/*.yaml",
         cfg.is_dir() and any(f.suffix in (".yaml", ".yml") for f in cfg.iterdir())),
        ("final/tests/test_reward.py", exists(r, "final/tests/test_reward.py")),
        ("final/grpo_scratch/ has code", has_code(r / "final/grpo_scratch")),
        ("final/ABLATIONS.md", words(r / "final/ABLATIONS.md") >= 30),
    ]


def checks_endterm(r):
    res = r / "final/results"
    return checks_week5(r) + [
        ("final/eval.py", exists(r, "final/eval.py")),
        ("final/results/ not empty", res.is_dir() and any(f.is_file() for f in res.rglob("*"))),
        ("final/README.md with Hugging Face model link",
         contains(r, "final/README.md", "huggingface.co/")),
        ("final/requirements.txt", exists(r, "final/requirements.txt")),
        ("final/report.pdf", exists(r, "final/report.pdf")),
    ]


CHECKS = {"week1": checks_week1, "week2": checks_week2, "midterm": checks_midterm,
          "week4": checks_week4, "week5": checks_week5, "endterm": checks_endterm}


def hygiene(root: Path):
    """Return a list of problems: weights, big files, leaked tokens."""
    problems = []
    for f in root.rglob("*"):
        if ".git" in f.parts or not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        size_mb = f.stat().st_size / 1e6
        if f.suffix.lower() in WEIGHT_EXT:
            problems.append(f"model weights committed: {rel}")
        elif size_mb > MAX_FILE_MB:
            problems.append(f"file over {MAX_FILE_MB} MB: {rel}")
        if f.suffix.lower() in TEXT_EXT and size_mb < 20:
            text = f.read_text(errors="ignore")
            for name, pat in TOKEN_PATTERNS.items():
                if pat.search(text):
                    problems.append(f"possible {name} in {rel}")
    return problems


# ------------------------------------------------------------- git work
def norm_fork(value: str) -> str:
    v = value.strip().rstrip("/")
    if not v:
        return ""
    if v.endswith(".git"):
        v = v[:-4]
    if re.fullmatch(r"[A-Za-z0-9-]+", v):          # only a username was given
        return f"https://github.com/{v}/{REPO_NAME}"
    if v.startswith("github.com/"):
        v = "https://" + v
    return v


def git(*args, timeout=300):
    return subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)


def find_tag(url: str, tag: str):
    """Return (actual tag name or None, error message or None)."""
    r = git("ls-remote", "--tags", url, timeout=60)
    if r.returncode != 0:
        return None, (r.stderr.strip().splitlines() or ["cannot reach fork"])[-1]
    for line in r.stdout.splitlines():
        name = line.split("refs/tags/")[-1].replace("^{}", "")
        if name.lower() == tag.lower():
            return name, None
    return None, None


def clone(url: str, ref, dest: Path):
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    args = ["clone", "-q", "--depth", "1"]
    if ref:
        args += ["--branch", ref]
    r = git(*args, url, str(dest))
    return r.returncode == 0, r.stderr.strip()


def commit_of(dest: Path) -> str:
    r = git("-C", str(dest), "log", "-1", "--format=%h %cs")
    return r.stdout.strip()


# ------------------------------------------------------------------ main
def read_registrations(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower(): c for c in reader.fieldnames or []}

        def col(*keys):
            for low, orig in cols.items():
                if all(k in low for k in keys):
                    return orig
            return None

        c_name, c_roll = col("name"), col("roll")
        c_fork = col("fork") or col("github", "link") or col("github")
        c_gh = col("github", "user") or col("github")
        if not c_fork:
            sys.exit("Could not find a fork-link or GitHub column in the CSV.")
        for row in reader:
            fork = norm_fork(row.get(c_fork, "") or row.get(c_gh, "") if c_gh else row.get(c_fork, ""))
            if not fork:
                continue
            rows.append({"name": (row.get(c_name) or "").strip() if c_name else "",
                         "roll": (row.get(c_roll) or "").strip() if c_roll else "",
                         "fork": fork})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, choices=TAGS)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--registrations", type=Path, help="CSV export of the registration form")
    src.add_argument("--fork", help="a single fork URL or GitHub username")
    ap.add_argument("--out", type=Path, default=Path("submissions"))
    ap.add_argument("--pytest", action="store_true",
                    help="also run pytest on final/tests (week5/endterm; needs the fork's requirements)")
    a = ap.parse_args()

    people = read_registrations(a.registrations) if a.registrations else \
        [{"name": "", "roll": "", "fork": norm_fork(a.fork)}]
    out = a.out / a.tag
    out.mkdir(parents=True, exist_ok=True)
    fb_path = a.out / "fallbacks.json"
    fallbacks = json.loads(fb_path.read_text()) if fb_path.exists() else {}

    results = []

    def say(rec):
        print(f"{rec['name'] or rec['fork']}: {rec['status']}"
              + (f" — {rec['passed']}/{rec['total']} checks" if rec["total"] else "")
              + (f" — PROBLEMS: {rec['problems']}" if rec["problems"] else ""))

    for p in people:
        url = p["fork"]
        slug = "__".join(url.rstrip("/").split("/")[-2:]) or "fork"
        rec = {"name": p["name"], "roll": p["roll"], "fork": url, "ref": "", "commit": "",
               "status": "", "passed": 0, "total": 0, "missing": "", "problems": ""}
        tag_name, err = find_tag(url, a.tag)
        ref = tag_name
        if err:
            rec["status"] = f"NOT REACHABLE: {err}"
            results.append(rec)
            say(rec)
            continue
        if tag_name is None:
            used = fallbacks.get(url)
            if used and used != a.tag:
                rec["status"] = f"NOT SUBMITTED (no tag; fallback already used for {used})"
                results.append(rec)
                say(rec)
                continue
            ref = None                              # default branch
            fallbacks[url] = a.tag
            rec["status"] = f"FALLBACK: no tag, took latest main (fallback used for {a.tag})"
        dest = out / slug
        ok, cerr = clone(url, ref, dest)
        if not ok:
            rec["status"] = f"CLONE FAILED: {cerr.splitlines()[-1] if cerr else ''}"
            results.append(rec)
            say(rec)
            continue
        rec["ref"] = tag_name or "main"
        rec["commit"] = commit_of(dest)
        checks = CHECKS[a.tag](dest)
        if a.pytest and a.tag in ("week5", "endterm") and (dest / "final/tests").is_dir():
            t = subprocess.run([sys.executable, "-m", "pytest", "-q", "final/tests"],
                               cwd=dest, capture_output=True, text=True, timeout=600)
            checks.append(("pytest final/tests passes", t.returncode == 0))
        rec["passed"] = sum(ok for _, ok in checks)
        rec["total"] = len(checks)
        rec["missing"] = "; ".join(d for d, ok in checks if not ok)
        rec["problems"] = "; ".join(hygiene(dest))
        if not rec["status"]:
            rec["status"] = "SUBMITTED"
        results.append(rec)
        say(rec)

    fb_path.write_text(json.dumps(fallbacks, indent=2))
    fields = list(results[0].keys()) if results else []
    with open(out / "report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    lines = [f"# Submissions for `{a.tag}`", "",
             "| Name | Roll | Status | Ref | Commit | Checks | Missing | Problems |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        lines.append(f"| {r['name']} | {r['roll']} | {r['status']} | {r['ref']} | {r['commit']} | "
                     f"{r['passed']}/{r['total']} | {r['missing'] or '—'} | {r['problems'] or '—'} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
