#!/usr/bin/env python3
"""
record_run.py — 질문 코드를 실행하고 출력 전체를 파일로 남긴다
==============================================================
코드를 직접 돌리지 않아도 실행 흐름을 처음부터 끝까지 읽을 수 있게 하려는 도구입니다.
화면에 나오는 출력을 그대로 보여 주면서 같은 내용을 logs/runs/QNNNN.txt 에 저장합니다.

사용법
------
  python record_run.py Q0029                 # code/Q0029_*.py 를 실행하고 logs/runs/Q0029.txt 에 저장
  python record_run.py Q0029 --rebuild       # 번호 뒤의 인자는 코드에 그대로 넘긴다
  python record_run.py Q0029 --label rebuild --rebuild   # logs/runs/Q0029-rebuild.txt 로 따로 저장
  python record_run.py Q0031 --experiments   # code/experiments/Q0031_*.py 를 실행하고 logs/runs/Q0031-experiments.txt 에 저장

같은 이름의 기록이 있으면 덮어씁니다. 기록 맨 위에 실행 명령, 시각, 걸린 시간, 종료 코드를 적습니다.
"""

import datetime as dt
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(ROOT, "logs", "runs")
VENV_PYTHON = os.path.join(ROOT, ".venv", "bin", "python")

# 체인의 verbose 출력에 섞여 나오는 색 코드. 파일에는 빼고 적는다.
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def main():
    args = sys.argv[1:]
    if not args or not re.fullmatch(r"Q\d{4}", args[0]):
        sys.exit(__doc__)
    qid, passthrough = args[0], args[1:]

    label = None
    if "--label" in passthrough:
        i = passthrough.index("--label")
        label = passthrough[i + 1]
        del passthrough[i:i + 2]

    # --experiments: 책에 없는 확인과 실험을 모아 둔 code/experiments/ 쪽 파일을 실행한다
    folder = "code"
    if "--experiments" in passthrough:
        passthrough.remove("--experiments")
        folder = os.path.join("code", "experiments")
        label = label or "experiments"

    matches = glob.glob(os.path.join(ROOT, folder, f"{qid}_*.py"))
    if len(matches) != 1:
        sys.exit(f"{folder}/{qid}_*.py 를 찾지 못했습니다: {matches}")
    code_path = os.path.relpath(matches[0], ROOT)

    python = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
    # -u: 출력을 모아 두지 않고 바로 내보낸다. 표준 출력과 오류 출력의 순서가 섞이지 않게 하려는 것이다.
    command = [python, "-u", code_path, *passthrough]
    shown_command = " ".join([".venv/bin/python", code_path, *passthrough])

    os.makedirs(RUNS_DIR, exist_ok=True)
    log_path = os.path.join(RUNS_DIR, f"{qid}{'-' + label if label else ''}.txt")

    started = dt.datetime.now()
    clock = time.monotonic()
    lines = []
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(ANSI.sub("", line))
    code = process.wait()
    seconds = time.monotonic() - clock

    header = (
        f"# {qid} 실행 기록\n"
        f"# 명령     : {shown_command}\n"
        f"# 실행 시각 : {started:%Y-%m-%d %H:%M:%S}\n"
        f"# 걸린 시간 : {seconds:.1f}초\n"
        f"# 종료 코드 : {code} ({'정상' if code == 0 else '오류'})\n"
        f"# 아래는 화면에 나온 출력 전체입니다. 색 코드만 뺐습니다.\n"
        f"{'#' * 70}\n\n"
    )
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(header + "".join(lines))

    print(f"\n📝 실행 기록 저장: {os.path.relpath(log_path, ROOT)} ({len(lines)}줄, {seconds:.1f}초)")
    sys.exit(code)


if __name__ == "__main__":
    main()
