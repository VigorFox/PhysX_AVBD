#!/usr/bin/env python3
"""Repeated space-key projectiles against SnippetJoint's complete five-chain scene."""
import argparse
import hashlib
import json
from pathlib import Path
from avbd_headless.check_chain import read_samples
from snippet_headless_process import headless_environment, run_headless_process


def energy_metrics(rows):
    """Measure the largest recovery of previously lost energy, including across launches."""
    minimum = peak_gain = peak_fraction = 0.0
    peak_frame = 0
    for r in rows:
        frame = int(r['frame'])
        if r['shots'] != min(frame // 120, 14) or r['supplied'] <= 0:
            raise ValueError(f"unexpected launch history at frame {frame}")
        net = r['kinetic'] + r['potential'] - r['supplied']
        minimum = min(minimum, net)
        gain = net - minimum
        peak_gain = max(peak_gain, gain)
        fraction = gain / r['supplied']
        if fraction > peak_fraction:
            peak_fraction, peak_frame = fraction, frame
    return dict(max_recovery_j=peak_gain, max_recovery_fraction=peak_fraction,
                peak_fraction_frame=peak_frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--include-reference', action='store_true')
    args = parser.parse_args()
    runtime = args.bin_dir.resolve()
    exe = runtime / 'joint_impact_stress_test.exe'
    if not exe.exists():
        exe = exe.with_suffix('')
    files = [exe] + sorted(runtime.glob('*.dll'))
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output_root.mkdir(parents=True, exist_ok=True)
    lanes = [('avbd', 'parallel')]
    if args.include_reference:
        lanes.append(('tgs', 'parallel'))
    results = []
    # 12 m deliberately includes crowded/overlapping launch locations;
    # 80 m approaches from outside the original chain cluster.
    cases = [(f'{distance}-{seed}', seed, 8000, -1, distance)
             for distance in (12, 80) for seed in range(8)]
    # Other chains can dissipate enough to hide an unstable swing limit.
    # Isolate the spherical chain up to, but excluding, the first launch.
    cases.append(('spherical-gravity', 0, 120, 0, 12))
    for solver, execution in lanes:
        for case, seed, frames, chain, distance in cases:
            name = f'{solver}-{execution}-{case}'
            command = [str(exe), solver, str(seed), str(frames), str(chain), str(distance)]
            env = headless_environment()
            run = run_headless_process(command, cwd=runtime, env=env, timeout_seconds=180)
            (args.output_root / f'{name}.csv').write_text(run.stdout, encoding='utf-8')
            (args.output_root / f'{name}.stderr').write_text(run.stderr, encoding='utf-8')
            errors = []
            if run.returncode or run.timed_out or run.visible_window_titles or run.stderr.strip():
                errors.append('process')
            try:
                rows = read_samples(run.stdout, frames, first=0)
                if any(r['errors'] for r in rows):
                    errors.append('sdk_error')
                metrics = {k: max(r[k] for r in rows) for k in ('max_v', 'max_w', 'kinetic')}
                metrics.update(energy_metrics(rows))
                # The single-shot and fracture suites use a 1% energy
                # budget. Here the input includes every launch so far.
                if solver == 'avbd' and metrics['max_recovery_fraction'] > .01:
                    errors.append('mechanical_energy_creation')
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(f'samples:{exc}')
                metrics = {}
            results.append(dict(name=name, command=command, passed=not errors,
                                errors=errors, returncode=run.returncode, metrics=metrics))
            print(f'[JOINT_STRESS] {name} {"FAIL" if errors else "PASS"} {errors}', flush=True)
    unchanged = manifest == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    passed = unchanged and all(r['passed'] for r in results)
    (args.output_root / 'summary.json').write_text(json.dumps(dict(
        passed=passed, runtime=manifest, runtime_unchanged=unchanged, runs=results), indent=2), encoding='utf-8')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
