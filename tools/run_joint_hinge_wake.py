#!/usr/bin/env python3
"""Gate free-twist restart between genuine ball impacts after chain sleep."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from avbd_headless.check_chain import read_samples
from snippet_headless_process import headless_environment, run_headless_process


def twist_speed(previous, current, body):
    p = [previous[f'q{k}{body}'] for k in 'xyzw']
    q = [current[f'q{k}{body}'] for k in 'xyzw']
    # The x component of conjugate(previous) * current is the local hinge
    # rotation. This measures visible pose motion independently of API omega.
    x = p[3]*q[0] - p[0]*q[3] - p[1]*q[2] + p[2]*q[1]
    y = p[3]*q[1] - p[1]*q[3] - p[2]*q[0] + p[0]*q[2]
    z = p[3]*q[2] - p[2]*q[3] - p[0]*q[1] + p[1]*q[0]
    w = sum(a*b for a, b in zip(p, q))
    length = math.sqrt(x*x+y*y+z*z)
    return abs(x)*120*math.atan2(length, abs(w))/length if length else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--include-reference', action='store_true')
    args = parser.parse_args()
    runtime = args.bin_dir.resolve()
    exe = runtime / 'joint_impact_energy_test.exe'
    if not exe.exists():
        exe = exe.with_suffix('')
    files = [exe] + sorted(runtime.glob('*.dll'))
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output_root.mkdir(parents=True, exist_ok=True)
    lanes = [('avbd', 'parallel')]
    if args.include_reference:
        lanes.append(('tgs', 'parallel'))
    results = []
    for solver, execution in lanes:
        for gravity in (0, -9.81):
            for speed in (20, 200):
                label = f'{solver}-{execution}-{gravity}-{speed}'
                command = [str(exe), solver, 'revolute', str(speed), '3', '.25', '0',
                           str(gravity), '3600', '120', '1000', '100000', str(1/60), '3']
                env = headless_environment()
                run = run_headless_process(command, cwd=runtime, env=env, timeout_seconds=120)
                (args.output_root / f'{label}.csv').write_text(run.stdout, encoding='utf-8')
                (args.output_root / f'{label}.stderr').write_text(run.stderr, encoding='utf-8')
                errors, metrics = [], {}
                if run.returncode or run.timed_out or run.visible_window_titles or run.stderr.strip():
                    errors.append('process')
                try:
                    rows = read_samples(run.stdout, 3600)
                    launches, hits, quiet_poses = [], set(), []
                    peak_gain = 0.0
                    last_hit = 0
                    quiet_frames = 0
                    for i in range(1, len(rows)):
                        r, p = rows[i], rows[i-1]
                        if r['shots'] != p['shots']:
                            launches.append(int(r['frame']))
                            if r['shots'] > 1 and not all(p[f'sleep{b}'] for b in range(5)):
                                errors.append('launch_without_sleep')
                        if r['impacts']:
                            hits.add(int(r['shots']))
                        if r['contacts']:
                            last_hit = i
                        quiet_frames = quiet_frames + 1 if (r['chain_ke'] < 1e-4 and
                            not r['contacts'] and r['shots'] == p['shots']) else 0
                        # Immediate limit-position repair after a stop is a
                        # separate convergence metric. Here a "pause" means
                        # half a second without contact or appreciable KE.
                        if not r['contacts'] and r['shots'] == p['shots'] and r['shots'] and i > last_hit+30:
                            # Gravity may trade height for motion. Measure net
                            # mechanical gain instead of treating any fall as work.
                            gain = (r['chain_ke'] + r['chain_pe']) - (p['chain_ke'] + p['chain_pe'])
                            peak_gain = max(peak_gain, gain)
                            if quiet_frames > 30:
                                quiet_poses.extend(twist_speed(p,r,b) for b in range(5))
                    metrics = dict(launches=launches, hits=sorted(hits), post_contact_gain=peak_gain,
                                   quiet_pose_twist=max(quiet_poses, default=0), quiet_samples=len(quiet_poses))
                    if solver == 'avbd':
                        if len(launches) != 3 or hits != {1,2,3}:
                            errors.append('missing_wake_impact')
                        if peak_gain > 1e-5:
                            errors.append('post_contact_energy_gain')
                        if not quiet_poses or max(quiet_poses) > .05:
                            errors.append('quiet_pose_twist')
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    errors.append(f'samples:{exc}')
                results.append(dict(name=label, command=command, passed=not errors,
                                    errors=errors, metrics=metrics))
                print(f'[HINGE_WAKE] {label} {"FAIL" if errors else "PASS"} {errors} {metrics}', flush=True)
    unchanged = manifest == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    passed = unchanged and all(r['passed'] for r in results)
    (args.output_root / 'summary.json').write_text(json.dumps(dict(
        passed=passed, runtime_unchanged=unchanged, runtime_sha256=manifest, results=results),
        indent=2), encoding='utf-8')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
