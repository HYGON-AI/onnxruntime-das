# SPDX-License-Identifier: MIT
"""Summarize GoogleTest XML in the test job and the trusted PR reporter."""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def summarize(path):
    if not path.is_file():
        return "未生成 JUnit XML", False
    if path.stat().st_size > 64 * 1024 * 1024:
        return "JUnit XML 超过 64 MiB", False
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return "JUnit XML 不完整", False
    passed = failed = errors = skipped = 0
    for case in root.iter("testcase"):
        if case.find("failure") is not None:
            failed += 1
        elif case.find("error") is not None:
            errors += 1
        elif case.find("skipped") is not None or case.get("status") == "notrun":
            skipped += 1
        else:
            passed += 1
    summary = f"通过 {passed} · 失败 {failed} · 错误 {errors} · 跳过 {skipped}"
    if not passed + failed + errors:
        return f"{summary}（没有执行测试）", False
    return summary, bool(passed and not failed and not errors)


if __name__ == "__main__":
    message, ok = summarize(Path("junit.xml"))
    print(f"::notice::{message}")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        print(message, file=stream)
    if "--report" in sys.argv:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print(f"summary={message}", file=stream)
    elif not ok:
        sys.exit(1)
