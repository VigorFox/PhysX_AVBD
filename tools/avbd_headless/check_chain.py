"""Gravity and transverse impact checks for a world-anchored five-link chain."""
import argparse
import csv
import io
import math
import subprocess
import sys


def read_samples(text, frames, first=1):
    """Reject the first bad field, including MSVC's -nan(ind) spelling."""
    rows = []
    for frame, raw in enumerate(csv.DictReader(io.StringIO(text)), first):
        sample = {}
        for key, value in raw.items():
            if key is None or value is None:
                raise ValueError(f"incomplete sample at frame {frame}")
            if value.lower().lstrip("+-").startswith("nan("):
                raise ValueError(f"nonfinite {key}={value} at frame {frame}")
            sample[key] = float(value)
            if not math.isfinite(sample[key]):
                raise ValueError(f"nonfinite {key}={value} at frame {frame}")
        if sample["frame"] != frame:
            raise ValueError(f"missing frame {frame}")
        rows.append(sample)
    if len(rows) != frames:
        raise ValueError(f"expected {frames} samples, got {len(rows)}")
    return rows


def validate(text, frames=100, check_support=False):
    peak = 0.0
    for frame, r in enumerate(read_samples(text, frames), 1):
        if r["shots"] or r["impacts"] or r["broken"] or r["callbacks"] or r["contacts"]:
            raise ValueError(f"unexpected event or missing frame at {frame}")
        if check_support and frame == 1:
            # Each cut carries the weight of every descendant. Their common
            # center of mass is two meters per link beyond that cut.
            for i in range(5):
                weight = (5 - i) * 4 * 9.81
                moment = weight * 2 * (5 - i)
                if (not math.isclose(r[f"force{i}"], weight, rel_tol=1e-3) or
                        not math.isclose(r[f"torque{i}"], moment, rel_tol=1e-3)):
                    raise ValueError(f"incorrect static reaction at joint {i}")
        # A 10 cm gap is 2.5% of the link length. These joints lock bending.
        # The end cannot fall freely while the perpendicular gap stays small.
        peak = max(peak, r["anchor"])
        if r["anchor"] > 0.1 or r["limit"] > 0.1 or abs(r["y4"] - 20) > 3:
            raise ValueError(f"escaped chain at frame {frame}, gap={r['anchor']}")
    return peak


def run_probe(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode or result.stderr.strip():
        raise ValueError(f"exit={result.returncode} {result.stderr}")
    return result.stdout


def check_impact(cmd, flags):
    # A central transverse hit cannot move this chain along its free axis.
    # Check restitution and the net support impulse independently of frame ID.
    dt = 1 / 60
    mass = 4 * math.pi / 3 * 3**3 * 10
    rows = read_samples(run_probe(cmd + ["200", "3", "0", "0", "0", "160",
                                        "120", "1000", "100000", str(dt), "1"] + flags), 160)
    hit = next((i for i, r in enumerate(rows) if r["impacts"]), None)
    if not hit or rows[hit]["shots"] != 1:
        raise ValueError("no centered projectile impact")
    before, after = rows[hit-1], rows[hit]
    vin = [before["ball_v" + d] for d in "xyz"]
    vout = [after["ball_v" + d] for d in "xyz"]
    if abs(math.hypot(*vin) - 200) > 0.1 or math.dist(vout, [-0.6 * v for v in vin]) > 0.1:
        raise ValueError(f"incorrect projectile rebound at frame {hit+1}: {vin} -> {vout}")
    force = mass * math.dist(vout, vin) / dt
    if (not math.isclose(after["force0"], force, rel_tol=1e-3) or
            not math.isclose(after["torque0"], 10 * force, rel_tol=1e-3)):
        raise ValueError(f"incorrect root reaction at frame {hit+1}")
    if any(r["chain_ke"] > 1e-3 or r["anchor"] > 1e-3 or r["broken"] for r in rows):
        raise ValueError("centered impact moved the locked chain")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable")
    ap.add_argument("solver", choices=("avbd", "tgs"))
    ap.add_argument("joint", choices=("prismatic", "revolute"))
    args = ap.parse_args()
    cmd = [args.executable, args.solver, args.joint, "20", "3", ".25", "0",
           "-9.81", "100", "120", "1000", "100000", str(1/60), "1", "--suppress-contacts"]
    try:
        peak = 0.0
        for flags in ([], ["--rotated"]):
            peak = max(peak, validate(run_probe(cmd + flags), check_support=args.solver == "avbd"))
            if args.solver == "avbd":
                check_impact(cmd[:3], flags)
    except (ValueError, KeyError, csv.Error) as error:
        print(f"{args.solver} {args.joint} failed: {error}", file=sys.stderr)
        return 1
    print(f"{args.solver} {args.joint} orientations=2 staticFrames=100 maxGap={peak} "
          f"impactChecks={2 if args.solver == 'avbd' else 0}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
