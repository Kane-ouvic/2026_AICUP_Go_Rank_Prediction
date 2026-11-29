"""Bound only this child's stderr to1MiB; no data/model logic."""
import os
import signal
import subprocess
import sys


def main():
    child = subprocess.Popen(sys.argv[1:], stdin=sys.stdin.buffer, stdout=sys.stdout.buffer,
                             stderr=subprocess.PIPE, shell=False)
    def stop(*unused):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
    signal.signal(signal.SIGTERM, lambda *a: (stop(), sys.exit(143)))
    used = 0
    try:
        while True:
            b = child.stderr.read(4096)
            if not b:
                break
            if used + len(b) > 1 << 20:
                stop(); return 97
            sys.stderr.buffer.write(b); sys.stderr.buffer.flush(); used += len(b)
        return child.wait()
    finally:
        stop()


if __name__ == '__main__':
    raise SystemExit(main())
