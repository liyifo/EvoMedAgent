#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


FORBIDDEN_NAMES = {
    ".env",
    "api_profiles.json",
    "memory.json",
    "bootstrap_memory.json",
    "online_tool_cache.sqlite",
}
FORBIDDEN_SUFFIXES = {".pkl", ".pickle", ".parquet", ".feather", ".sqlite", ".sqlite3"}
TEXT_SUFFIXES = {
    ".cff", ".csv", ".env", ".json", ".md", ".py", ".sh", ".toml", ".txt", ".yaml", ".yml"
}
_PRIVATE_PROFILE_NAMES = ("jjh" + "dgpt", "xiazhuan" + "zhan", "xi" + "gong", "autoplan" + "gpt")
PATTERNS = {
    "absolute home path": re.compile(r"/(?:home|Users)/[^/\s]+/"),
    "OpenAI-style secret": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "authorization secret": re.compile(r"(?i)authorization\s*[:=]\s*bearer\s+[A-Za-z0-9._-]{12,}"),
    "private API profile": re.compile(
        r"(?i)\b(?:" + "|".join(map(re.escape, _PRIVATE_PROFILE_NAMES)) + r")\b"
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reject common secrets and clinical artifacts.")
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in {".git", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        relative = path.relative_to(root)
        if path.name in FORBIDDEN_NAMES or path.suffix.casefold() in FORBIDDEN_SUFFIXES:
            findings.append(f"restricted artifact: {relative}")
            continue
        if path.suffix.casefold() not in TEXT_SUFFIXES and path.name not in {"LICENSE", ".gitignore"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(f"unexpected binary file: {relative}")
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append(f"{label}: {relative}")
    if findings:
        print("Privacy check failed:")
        for finding in findings:
            print(f"  - {finding}")
        return 1
    print(f"Privacy check passed: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
