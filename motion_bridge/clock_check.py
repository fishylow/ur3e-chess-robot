"""Pre-flight: CLOCK_REALTIME must not step while ros2_control runs.

ros2_control schedules its loop on system time; a backward step stalls joint
states and trajectories. Exit code 1 if any step above the threshold occurs.
"""
import argparse
import json
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--threshold', type=float, default=.005)
    args = parser.parse_args()
    start = time.monotonic()
    last = time.time()-time.monotonic()
    steps = []
    while time.monotonic()-start < args.seconds:
        offset = time.time()-time.monotonic()
        if abs(offset-last) > args.threshold:
            steps.append({'t_s': round(time.monotonic()-start, 2), 'step_s': round(offset-last, 3)})
        last = offset
        time.sleep(.01)
    print(json.dumps({'seconds': args.seconds, 'threshold_s': args.threshold, 'steps': steps, 'ok': not steps}))
    raise SystemExit(0 if not steps else 1)


if __name__ == '__main__':
    main()
