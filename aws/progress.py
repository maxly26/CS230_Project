import datetime
import glob
import os
import re
import sys

TOTAL_ITERATIONS = 200
HOLDEM_LINE = re.compile(r"it (\d+): traversal ([\d.]+)s .*adv train ([\d.]+)s")
LEDUC_LINE = re.compile(r"^iter\s+(\d+)\s+adv loss \S+\s+(\d+)s")


def read_run(path):
    holdem_times = []
    leduc_points = []
    finished = False
    failed = False
    with open(path, errors="replace") as f:
        for line in f:
            m = HOLDEM_LINE.search(line)
            if m:
                holdem_times.append((int(m.group(1)), float(m.group(2)) + float(m.group(3))))
            m = LEDUC_LINE.search(line)
            if m:
                leduc_points.append((int(m.group(1)), float(m.group(2))))
            if line.startswith("Saved"):
                finished = True
            if line.startswith("Traceback"):
                failed = True
    if holdem_times:
        done = holdem_times[-1][0]
        recent = holdem_times[-10:]
        speed = sum(seconds for _, seconds in recent) / len(recent)
    elif leduc_points:
        done = leduc_points[-1][0]
        speed = leduc_points[-1][1] / done
    else:
        done = 0
        speed = None
    return done, speed, finished, failed


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "logs/aws"
    for group in sorted(os.listdir(folder)):
        group_dir = os.path.join(folder, group)
        if not os.path.isdir(group_dir):
            continue
        logs = glob.glob(os.path.join(group_dir, "*.log"))
        runs = sorted(p for p in logs if os.path.basename(p) not in ("boot.log", "queue.log"))
        print()
        if os.path.exists(os.path.join(group_dir, "FAILED")):
            print(f"{group}: SETUP FAILED, look at {group_dir}/boot.log")
            continue
        if not runs:
            print(f"{group}: no run logs yet (the machine is probably still setting up)")
            continue
        as_of = datetime.datetime.fromtimestamp(max(os.path.getmtime(p) for p in logs))
        print(f"{group}: logs as of {as_of:%a %H:%M} (the machine uploads them every 5 minutes)")
        if os.path.exists(os.path.join(group_dir, "FINISHED")):
            print("  all runs on this machine are done and it has shut itself off")
        print(f"  {'run':32} {'iteration':>10} {'sec/iter':>9} {'time left':>10} {'est. finish':>12}  status")
        last_finish = None
        for path in runs:
            name = os.path.basename(path)[:-4]
            done, speed, finished, failed = read_run(path)
            speed_text = "?" if speed is None else f"{speed:.0f}"
            left_text = "-"
            finish_text = "-"
            if finished:
                status = "done"
            elif failed:
                status = "ERROR, see its log"
            elif speed is None:
                status = "starting"
            else:
                status = "running"
                left = (TOTAL_ITERATIONS - done) * speed
                finish = as_of + datetime.timedelta(seconds=left)
                left_text = f"{left / 3600:.1f} h"
                finish_text = f"{finish:%a %H:%M}"
                if last_finish is None or finish > last_finish:
                    last_finish = finish
            print(f"  {name:32} {done:>4}/{TOTAL_ITERATIONS:<5} {speed_text:>9} {left_text:>10} {finish_text:>12}  {status}")
        if last_finish is not None:
            print(f"  slowest run expected to finish around {last_finish:%a %H:%M} (plus a few minutes of final evaluation)")


main()
