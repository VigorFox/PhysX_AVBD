#!/usr/bin/env python3
"""Compare SnippetJoint's fixed-chain fracture momentum with TGS, headlessly."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from avbd_headless.check_chain import read_samples
from snippet_headless_process import headless_environment, run_headless_process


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
    cases = [(f'{speed}-{gravity}-{name}', speed, gravity, offset, slope, 1000, 100000, 60)
             for speed in (20, 200) for gravity in (0, -9.81)
             for name, offset, slope in (('center', 0, 0), ('offset', .25, 0), ('oblique', .25, .3))]
    cases += [(f'unbreakable-{speed}', speed, 0, .25, 0, 1e12, 1e12, 60) for speed in (20, 200)]
    cases += [(f'frequency-{hz}', 20, 0, .25, 0, 1000, 100000, hz) for hz in (30, 120)]
    cases += [('torque-only', 20, 0, .25, 0, 1e12, 50, 60)]
    for solver, execution in lanes:
        for name, speed, gravity, offset, slope, force, torque, hz in cases:
            label = f'{solver}-{execution}-{name}'
            command = [str(exe), solver, 'fixed', str(speed), '3', str(offset), str(slope),
                       str(gravity), '600', '120', str(force), str(torque), str(1/hz)]
            env = headless_environment()
            run = run_headless_process(command, cwd=runtime, env=env, timeout_seconds=120)
            (args.output_root / f'{label}.csv').write_text(run.stdout, encoding='utf-8')
            (args.output_root / f'{label}.stderr').write_text(run.stderr, encoding='utf-8')
            errors, metrics = [], {}
            if run.returncode or run.timed_out or run.visible_window_titles or run.stderr.strip():
                errors.append('process')
            try:
                rows = read_samples(run.stdout, 600)
                hits = [i for i,r in enumerate(rows) if r['impacts']]
                breaks = [i for i,r in enumerate(rows) if r['broken']]
                if not hits: errors.append('no_impact')
                if any(bin(int(r['broken'])).count('1') != int(r['callbacks']) for r in rows):
                    errors.append('break_callback_identity')
                total = [r['chain_ke'] + r['ball_ke'] + r['chain_pe'] + r['ball_pe'] for r in rows]
                ratio = max(total[120:]) / total[120]
                metrics = dict(first_contact=hits[0]+1 if hits else None,
                               first_break=breaks[0]+1 if breaks else None,
                               final_broken_mask=int(rows[-1]['broken']),
                               peak_chain_energy=max(r['chain_ke'] for r in rows),
                               peak_mechanical_energy_ratio=ratio)
                if ratio > 1.01: errors.append('energy_creation')
                if name.startswith('unbreakable'):
                    if breaks: errors.append('unexpected_fracture')
                    if solver == 'avbd' and metrics['peak_chain_energy'] > 1e-4:
                        errors.append('anchored_chain_motion')
                else:
                    if not breaks: errors.append('no_fracture')
                    if breaks:
                        i = breaks[0]; r = rows[i]
                        metrics.update(fracture_energy=r['chain_ke'], fracture_max_speed=r['max_v'])
                        # A successful callback cannot hide velocity erasure on
                        # that very frame. Trajectories and break masks may differ.
                        if r['max_v'] < .1 * speed: errors.append('lost_fracture_momentum')
                        if i < hits[0]: errors.append('fracture_before_impact')
                        if gravity == 0 and int(r['broken']) == 31:
                            ball_mass = 10 * 4/3 * math.pi * 3**3
                            def momentum(row):
                                return [4*sum(row[f'v{axis}{b}'] for b in range(5)) +
                                        ball_mass*row[f'ball_v{axis}'] for axis in 'xyz']
                            before, after = momentum(rows[i-1]), momentum(r)
                            relative = math.sqrt(sum((a-b)**2 for a,b in zip(after,before))) / (ball_mass*speed)
                            metrics['fracture_momentum_relative_error'] = relative
                            if solver == 'avbd' and relative > 2e-4:
                                errors.append('fracture_linear_momentum')
            except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
                errors.append(f'samples:{exc}')
            results.append(dict(name=label, command=command, returncode=run.returncode,
                                metrics=metrics, errors=errors, passed=not errors))
            print(f"[JOINT_FRACTURE] {label} {'FAIL' if errors else 'PASS'} "
                  f"speed={metrics.get('fracture_max_speed')} errors={','.join(errors) or 'none'}", flush=True)
    unchanged = manifest == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    passed = unchanged and all(r['passed'] for r in results)
    (args.output_root/'summary.json').write_text(json.dumps(dict(passed=passed,
        runtime=manifest, runtime_unchanged=unchanged, runs=results), indent=2), encoding='utf-8')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
