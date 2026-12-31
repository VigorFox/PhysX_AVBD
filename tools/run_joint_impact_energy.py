#!/usr/bin/env python3
"""Gate SnippetJoint-style passive impact energy, with the actual space-key ball."""
import argparse
import hashlib
import json
from pathlib import Path

from avbd_headless.check_chain import read_samples
from snippet_headless_process import headless_environment, run_headless_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', type=Path, required=True,
                        help='Frozen runtime containing joint_impact_energy_test.exe and SDK DLLs.')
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
    results = []
    lanes = [('avbd', 'parallel')]
    if args.include_reference:
        lanes.append(('tgs', 'parallel'))
    for solver, execution in lanes:
        for joint in ('prismatic', 'revolute'):
            for speed in (20, 200):
                for gravity in (0, -9.81):
                    for name, offset, slope in [('center', 0, 0), ('offset', .25, 0), ('oblique', .25, .3)]:
                        label = f'{solver}-{execution}-{joint}-{speed}-{gravity}-{name}'
                        command = [str(exe), solver, joint, str(speed), '3', str(offset), str(slope), str(gravity), '1200']
                        env = headless_environment()
                        run = run_headless_process(command, cwd=runtime, env=env, timeout_seconds=120)
                        (args.output_root / f'{label}.csv').write_text(run.stdout, encoding='utf-8')
                        (args.output_root / f'{label}.stderr').write_text(run.stderr, encoding='utf-8')
                        errors = []
                        if run.returncode or run.timed_out or run.visible_window_titles or run.stderr.strip():
                            errors.append('process')
                        try:
                            rows = read_samples(run.stdout, 1200)
                            hits = [int(r['frame']) for r in rows if r['impacts']]
                            if not hits: errors.append('no_impact')
                            if max(r['anchor'] for r in rows) > 2 or max(r['limit'] for r in rows) > 2:
                                errors.append('joint_escape')
                            last_hit = max(hits, default=1200)
                            peak = max(r['chain_ke'] for r in rows)
                            # Include projectile energy during impact; chain energy alone
                            # legitimately increases as momentum is transferred to it.
                            total = [r['chain_ke'] + r['ball_ke'] + r['chain_pe'] + r['ball_pe'] for r in rows]
                            if rows[119]['shots'] != 0 or rows[120]['shots'] != 1 or not 0 < total[120]:
                                raise ValueError('invalid launch frame or energy')
                            # The projectile is added on frame 121. Apply the
                            # fracture suite's 1% budget even with gravity on.
                            peak_ratio = max(total[120:]) / total[120]
                            if solver == 'avbd' and peak_ratio > 1.01:
                                errors.append('mechanical_energy_creation')
                            max_total_gain = max(total[i] - total[i-1] for i in range(121, len(rows)))
                            post_gain = max((rows[i]['chain_ke']-rows[i-1]['chain_ke']
                                             for i in range(last_hit,len(rows))), default=0.)
                            post_peak = max((r['chain_ke'] for r in rows[last_hit:]), default=0.)
                            if solver == 'avbd' and gravity == 0:
                                blocked = name == 'center' or (joint == 'prismatic' and slope == 0)
                                if blocked and peak > 1e-4: errors.append('blocked_direction_energy')
                                if not blocked and peak < .01: errors.append('missing_allowed_response')
                                if max_total_gain > 1e-4 * max(total[120],1.): errors.append('total_energy_creation')
                                if post_gain > 1e-3 + 1e-5 * post_peak: errors.append('post_impact_energy_creation')
                            metrics = dict(peak_chain_energy=peak, last_hit=last_hit,
                                post_impact_peak=post_peak, post_impact_max_gain=post_gain,
                                peak_mechanical_ratio=peak_ratio, max_total_gain=max_total_gain,
                                final_chain_energy=rows[-1]['chain_ke'],
                                max_anchor_error=max(r['anchor'] for r in rows),
                                max_limit_error=max(r['limit'] for r in rows))
                        except (ValueError, KeyError, TypeError) as exc:
                            errors.append(f'samples:{exc}'); metrics = {}
                        results.append(dict(name=label, command=command, returncode=run.returncode,
                                            metrics=metrics, errors=errors, passed=not errors))
                        print(f"[JOINT_IMPACT] {label} {'FAIL' if errors else 'PASS'} "
                              f"peak={metrics.get('peak_chain_energy')} postGain={metrics.get('post_impact_max_gain')} "
                              f"errors={','.join(errors) or 'none'}", flush=True)
    unchanged = manifest == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    passed = unchanged and all(r['passed'] for r in results)
    (args.output_root / 'summary.json').write_text(json.dumps(dict(passed=passed,
        runtime=manifest, runtime_unchanged=unchanged, runs=results), indent=2), encoding='utf-8')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
