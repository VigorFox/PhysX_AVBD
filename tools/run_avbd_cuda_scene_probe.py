"""Check the Checked CUDA SDK through simulate/fetchResults (Windows)."""
import argparse
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="Checked binary directory containing PhysX and PhysXGpu")
    parser.add_argument("--columns", type=int, default=512, help="independent two-sphere stacks (1 to 8192)")
    parser.add_argument("--workers", type=int, choices=(4, 8), default=4)
    parser.add_argument("--matrix", action="store_true", help="repeat both stack densities at 4 and 8 workers three times")
    parser.add_argument("--compare-sdk", type=Path, help="interleave the preceding Checked CUDA SDK with this build")
    parser.add_argument("--strip-length", type=int, default=160, help="long connected strip size (129 to 1024)")
    parser.add_argument("--edit-strip", action="store_true", help="split and rejoin the long strip during the rollout")
    parser.add_argument("--host-profile", action="store_true", help="sample geometric matching and time input assembly on stable CUDA contact frames")
    parser.add_argument("--reverse-sdk-order", action="store_true", help="reverse SDK order for a repeated paired matrix")
    parser.add_argument("--edit-pairs", type=int, default=32, help="loaded pairs for the topology edit and retry; large sets include multi-point boxes")
    parser.add_argument("--loaded-release", action="store_true", help="keep 512 additional contacts active during sleep, removal and rebound")
    parser.add_argument("--placement", action="store_true", help="record the default dispatcher's logical CPU at AVBD update entry and return during profiling")
    parser.add_argument("--ordered-edits", action="store_true", help="exercise SDK enhanced ordering in the topology edit scene")
    args = parser.parse_args()
    if args.placement and not args.host_profile:
        parser.error("--placement requires --host-profile")
    if not 32 <= args.edit_pairs <= 1024:
        parser.error("--edit-pairs must be in [32, 1024]")
    if not 129 <= args.strip_length <= 1024:
        parser.error("--strip-length must be in [129, 1024]")
    if not 1 <= args.columns <= 8192:
        parser.error("--columns must be in [1, 8192]")
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory(prefix="avbd_cuda_scene_") as directory:
        work = Path(directory)
        libraries = ["PhysXExtensions_static_64.lib", "PhysXPvdSDK_static_64.lib",
                     "PhysX_64.lib", "PhysXCommon_64.lib"]
        status = build_probe(work, sdk, ROOT / "tools/avbd_cuda_scene_probe.cpp", libraries=libraries)
        if status:
            return status
        cases = [(args.columns, args.workers)]
        if args.matrix:
            round_one = [(512, 4), (2048, 8), (2048, 4), (512, 8)]
            cases = round_one + round_one[::-1] + round_one[2:] + round_one[:2]
        for index, (columns, workers) in enumerate(cases, 1):
            sdks = [("candidate", sdk)]
            if args.compare_sdk:
                sdks.append(("baseline", args.compare_sdk.resolve()))
                if bool(index % 2) != args.reverse_sdk_order:
                    sdks.reverse()
            for name, binary_dir in sdks:
                print(f"run={index} sdk={name} columns={columns} workers={workers}", flush=True)
                env = dict(os.environ, PATH=str(binary_dir) + os.pathsep + os.environ["PATH"], PHYSX_AVBD_CUDA_STATS="1")
                if args.ordered_edits:
                    env["PHYSX_AVBD_PROBE_ORDERED_EDITS"] = "1"
                if args.placement:
                    env["PHYSX_AVBD_PROBE_PLACEMENT"] = "1"
                if args.host_profile:
                    env["PHYSX_AVBD_CUDA_HOST_PROFILE"] = "1"
                status = run_case(work / "probe.exe", columns, workers, env, name == "candidate", args.strip_length, args.edit_strip, args.edit_pairs, args.loaded_release)
                if status:
                    return status
        return 0


def report_frame_phases(output, candidate, columns):
    # Both timestamps come from the same Foundation clock. Restrict the
    # additive breakdown to the same slow frames as the measured workload.
    backend = {}
    scenes = {}
    parts = ("pre", "bodiesUs", "captureUs", "rowBatchWallUs", "topologyAndSetupUs",
             "uploadPrepUs", "enqueueUs", "readbackWaitUs", "scatterUs", "publishUs", "post")
    for line in output.splitlines():
        if line.startswith("[AVBD_CUDA_HOST_PROFILE]") and "start=" in line:
            values = dict(re.findall(r"(\w+)=(\S+)", line))
            backend[int(values["start"])] = values
        if not line.startswith("[AVBD_FRAME]"):
            continue
        frame = dict(re.findall(r"(\w+)=(\S+)", line))
        name = frame["case"]
        if int(frame["frame"]) < (10 if name == "stack" else 5):
            continue
        start, end = int(frame["start"]), int(frame["end"])
        matched = next((key for key in reversed(backend) if start <= key <= end), None)
        if matched is None:
            continue
        step = backend.pop(matched)
        tick = float(frame["tickUs"])
        if int(step["end"]) > end:
            raise ValueError("Backend timestamps exceed the fetch interval")
        step.update(pre=(matched-start)*tick, post=(end-int(step["end"]))*tick, total=(end-start)*tick)
        scenes.setdefault(name, []).append(step)
    for name, frames in scenes.items():
        expected = 80 if name == "stack" else 35
        if len(frames) != expected:
            raise ValueError(f"Missing backend timestamps for {name}: {len(frames)} of {expected}")
        if name == "stack" and candidate and 2*columns >= 512:
            for frame in frames:
                if (int(frame["gatheredPoints"]) != 2*columns or int(frame["gatheredManagers"]) != 2*columns or
                        int(frame["gatherRanges"]) < 2 or int(frame["islandRanges"]) != int(frame["gatherRanges"]) or
                        float(frame["gatherUs"]) <= 0):
                    raise ValueError("Stable stack failed to capture all managers and witnesses in host batches")
        slow = sorted(frames, key=lambda f: f["total"], reverse=True)[:(len(frames)+9)//10]
        values = " ".join(f"{k}={mean(float(f[k]) for f in slow):.3f}" for k in (*parts, "total"))
        if any(int(f.get("gatherRanges", 0)) for f in slow):
            keys = ("gatherUs", "gatherBodyWorkUs", "gatherNpWorkUs", "longestGatherUs", "gatherJoinUs")
            if "nodeWorkUs" in slow[0]:
                keys += ("nodeWorkUs", "edgeWorkUs")
            times = " ".join(f"{k}={mean(float(f[k]) for f in slow):.3f}" for k in keys)
            print(f"[AVBD_HOST_GATHER_SLOW_US] case={name} {times}")
        print(f"[AVBD_SLOW_FRAMES_US] case={name} measured={len(frames)} slow={len(slow)} {values}")


def run_case(executable, columns, workers, env, candidate, strip_length, edit_strip, edit_pairs, loaded_release):
    result = subprocess.run([executable, str(columns), str(workers), str(strip_length), str(int(edit_strip)), str(edit_pairs), str(int(loaded_release))], cwd=executable.parent, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace", timeout=180)
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    if env.get("PHYSX_AVBD_CUDA_HOST_PROFILE"):
        report_frame_phases(result.stdout, candidate, columns)
    stats = [dict((key, int(value)) for key, value in re.findall(r"(\w+)=(\d+)", line))
             for line in result.stdout.splitlines() if line.startswith("[AVBD_CUDA_PREDICTION]")]
    if (len(stats) != 5 or stats[0]["launches"] != 122 or stats[0]["bodies"] != 2 * 16 + 131 * 106 or
            stats[1]["launches"] != 90 or stats[1]["bodies"] != 90 * 2 * columns):
        print("Unexpected CUDA submission counts", stats)
        return 1
    for entry in stats:
        if (entry["contactSteps"] == 0 or entry["sweeps"] != 4 * entry["contactSteps"] or
                entry["velocitySteps"] != entry["contactSteps"] or entry["historyReads"] == 0):
            print("Four-sweep multi-color contact program did not execute", entry)
            return 1
    if stats[2]["tileComponents"] == 0 or (strip_length > 512 and not edit_strip and stats[2]["multiBlockRows"] == 0):
        print("Missing connected velocity dispatch", stats[2])
        return 1
    if any(entry["maxColors"] < 2 or entry["primalBatches"] <= entry["sweeps"] for entry in stats[:2]):
        print("Missing cross-color transmission", stats)
        return 1
    if stats[1]["historyReads"] < (89 * 2 * columns) or stats[1]["velocityIslands"] != 90 * columns:
        print("Dense rows lost resident history or independent island scheduling", stats[1])
        return 1
    if stats[1]["contactSteps"] != 90 or stats[1]["contactRows"] < 90 * 2 * columns:
        print("Dense workload lost supporting contacts", stats[1])
        return 1
    if candidate:
        if stats[1]["directBodyUploads"] != stats[1]["contactSteps"]-1:
            print("Stable stack bodies missed the pinned input prefix", stats[1])
            return 1
        if (stats[1]["topologyReuses"] != 89 or stats[1]["repairedComponents"] != columns or
                (not edit_strip and (stats[2]["topologyReuses"] != 39 or stats[2]["repairedComponents"] != 2))):
            print("Stable contact topology was rebuilt", stats[1:3])
            return 1
        if edit_strip and not (0 < stats[2]["topologyReuses"] < 39 and stats[2]["repairedComponents"] > 2):
            print("Connected split and merge did not execute", stats[2])
            return 1
        if not edit_strip and strip_length <= 512 and (stats[2]["tileComponents"] != 80 or stats[2]["multiBlockRows"]):
            print("The two bounded connected components did not complete in separate CTA tiles", stats[2])
            return 1
        if loaded_release and stats[3]["hostPackSteps"] < 530:
            print("Sleep and support removal did not run during batched host assembly", stats[3])
            return 1
        edited = stats[4]
        if 2*columns >= 512 and not (stats[1]["hostPackSteps"] == 89 and stats[1]["hostPackRanges"] >= 89):
            print("Dense stable steps did not execute bounded host assembly", stats[1])
            return 1
        if edit_pairs >= 256 and not edited["grownBodyPrefixes"]:
            print("Expanded contact edit did not grow a populated pinned body prefix", edited)
            return 1
        if edit_pairs >= 256 and not (edited["hostPackSteps"] > 30 and edited["hostPackRanges"] > edited["hostPackSteps"]):
            print("Multi-point topology edits did not execute bounded host assembly", edited)
            return 1
        if edit_pairs == 32 and not (0 < edited["topologyReuses"] < 47 and 32 < edited["repairedComponents"] < 96):
            print("Local contact edits did not reuse unaffected components", edited)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
