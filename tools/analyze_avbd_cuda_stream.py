"""Split the AVBD readback window of a Checked headless Nsight Systems CUDA trace (SQLite export)."""
import argparse
import csv
from pathlib import Path
import re
import sqlite3


def frames(trace):
    log = trace.with_name(trace.stem + "-frames.log").read_bytes()
    log = log.decode("utf-16" if log.startswith(b"\xff\xfe") else "utf-8", errors="replace")
    clocks = {}
    for name, frame, start, end, tick in re.findall(
            r"\[AVBD_FRAME\] case=(\w+) frame=(\d+) start=(\d+) end=(\d+) tickUs=([\d.e+-]+)", log):
        clocks[name, int(frame)] = (int(end) - int(start)) * float(tick)
    with sqlite3.connect(trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        streams = db.execute("""SELECT streamId, count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName WHERE s.value='avbdContactPredict' GROUP BY streamId""").fetchall()
        for stream, count in streams:
            if count not in (40, 90):
                continue
            scene, warmup = ("strip", 5) if count == 40 else ("stack", 10)
            copies = list(db.execute("""SELECT m.start,m.end,r.start FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId) WHERE m.streamId=? AND m.copyKind=2
                ORDER BY m.start""", (stream,)))
            syncs = list(db.execute("""SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION t
                JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId) JOIN StringIds s ON s.id=r.nameId
                WHERE t.streamId=? AND s.value='cuStreamSynchronize' ORDER BY r.start""", (stream,)))
            kernels = list(db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.shortName WHERE k.streamId=? ORDER BY k.start""", (stream,)))
            uploads = list(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE streamId=? AND copyKind=1 ORDER BY start""", (stream,)))
            if len(copies) != count or len(uploads) != count:
                raise ValueError(f"{trace}: incomplete transfer timeline for {scene}")
            for i in range(warmup, count):
                dma_start, dma_end, start = copies[i]
                next_submit = copies[i+1][2] if i+1<count else float("inf")
                sync = next((end for begin,end in syncs if start <= begin < next_submit), None)
                if sync is None or sync <= start:
                    raise ValueError(f"{trace}: missing completion for frame {i}")
                def overlap(a, b):
                    return max(0, min(sync,b) - max(start,a)) * .001
                active = [(overlap(a,b),name) for a,b,name in kernels if a<sync and b>start]
                kernel = sum(t for t,_ in active)
                tile = sum(t for t,name in active if name=="avbdVelocityTiles")
                h2d, d2h = overlap(*uploads[i]), overlap(dma_start,dma_end)
                tail = overlap(dma_end,sync)
                total = (sync-start)*.001
                gap = total - kernel - h2d - d2h - tail
                if gap < -.01:
                    raise ValueError(f"{trace}: overlapping activities on a serial stream")
                yield dict(trace=trace.name,scene=scene,frame=i,stepUs=clocks[scene,i],waitUs=total,
                           kernelUs=kernel,tileUs=tile,h2dUs=h2d,d2hUs=d2h,
                           submitAndDeviceGapsUs=max(0,gap),completionTailUs=tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="Nsight SQLite exports with adjacent probe -frames.log files")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = [r for trace in args.traces for r in frames(trace)]
    if not data:
        parser.error("No matching measured scenes")
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
