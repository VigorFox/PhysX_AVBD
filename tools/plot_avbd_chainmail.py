"""Plot published Chainmail positions from one successful CPU impact run."""
import argparse
import math
import os
from pathlib import Path
import subprocess

import avbd_benchmark_host as host
import avbd_gate


def sample(text):
    valid, record = avbd_gate.evaluate_gate_text(text, dict(
        snippet="SnippetChainmail", case="impact", solver="avbd",
        frames=600, completedFrames=600, capability="SUPPORTED",
        required_fields=["reboundRise", "firstContactFrame", "gridBodies", "jointCount"],
        numeric_fields=["reboundRise", "firstContactFrame", "gridBodies", "jointCount"]))
    if not valid:
        raise ValueError(record["errors"])
    gate = record["fields"]
    rows, grids = [], []
    for line in text.splitlines():
        if line.startswith("[CHAINMAIL_PROGRESS] "):
            values = dict(item.split("=", 1) for item in line.split()[1:])
            xyz = tuple(float(values["ball" + a]) for a in "XYZ")
            center = float(values["centerY"])
            if int(values["frame"]) != len(rows) + 1 or not all(map(math.isfinite, (*xyz, center))):
                raise ValueError("missing or invalid motion sample")
            rows.append((xyz, center, int(values["contacts"])))
        elif line.startswith("[CHAINMAIL_GRID] "):
            _, frame, w, h, coords = line.split(maxsplit=4)
            points = list(map(float, coords.split()))
            if (int(frame) != len(grids)+1 or (w, h) != ("30", "30") or
                    len(points) != 2700 or not all(map(math.isfinite, points))):
                raise ValueError("missing or invalid grid sample")
            grids.append(list(zip(*[iter(points)]*3)))
    if len(rows) != 600 or len(grids) != 600 or gate["gridBodies"] != "900" or gate["jointCount"] != "1740":
        raise ValueError("expected 600 samples of the 30 by 30 impact case")
    if any(abs(grid[465][1] - row[1]) > 1e-4 for grid, row in zip(grids, rows)):
        raise ValueError("center sample and node positions disagree")
    # The callback counts already completed steps. The progress record counts the current step too.
    hit = next((i for i, row in enumerate(rows) if row[2]), None)
    if hit is None or hit != int(gate["firstContactFrame"]):
        raise ValueError("first contact disagrees with the scene")
    def height(i):
        return rows[i][0][1]
    low = min(range(hit, len(rows)), key=height)
    high = max(range(low, len(rows)), key=height)
    if not hit < low < high or abs(height(high) - height(low) - float(gate["reboundRise"])) > 1e-4:
        raise ValueError("cannot identify the recorded rebound")
    return rows, grids, (hit, low, high)


def plot(rows, grids, events):
    mint, orange, ink, pale = "#50dcc7", "#ffac61", "#10202d", "#aabfce"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 532" width="1080" height="532">',
           '<title>Chainmail impact in CPU AVBD</title>',
           '<desc>Three projected snapshots of measured node positions and a plot of ball and net heights.</desc>',
           '<defs><radialGradient id="ball" cx=".32" cy=".22" r=".8"><stop stop-color="#ffe4ad"/>'
           '<stop offset=".55" stop-color="#ffa44c"/><stop offset="1" stop-color="#c25723"/></radialGradient></defs>',
           f'<rect width="1080" height="532" rx="16" fill="{ink}"/>',
           '<g font-family="Segoe UI, DejaVu Sans, sans-serif" fill="#f1f8fc">']
    def label(x, y, value, size=16, color=pale, anchor="start", bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{bold}">{value}</text>')
    def line(points, stroke, width=1, opacity=1):
        data = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        svg.append(f'<polyline points="{data}" stroke="{stroke}" fill="none" '
                   f'stroke-width="{width}" opacity="{opacity}" stroke-linejoin="round"/>')
    label(36, 44, "Chainmail  /  Impact", 27, "#ffffff", bold=600)
    label(1044, 43, "CPU AVBD     •     900 net bodies     •     1,740 joints", 17, pale, "end")
    for mid, frame, name in zip((190, 540, 890), events, ("First contact", "Lowest ball position", "Rebound peak")):
        def project(p):
            x, y, z = p
            # Fixed orthographic camera, same world scale in all three panels.
            u, depth = (12*x + 5*z)/13, (-5*x + 12*z)/13
            return mid + 11.3*u, 161 - 11.3*(.96*(y-35) - .28*depth)
        net = list(map(project, grids[frame]))
        for i in range(30):
            line(net[i*30:i*30+30], mint, 1.1, .72)
            line(net[i::30], mint, 1, .5)
        for i in (0, 29, 870, 899):
            x, y = net[i]
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#fff"/>')
        x, y = project(rows[frame][0])
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22.6" fill="url(#ball)"/>')
        label(mid, 310, name, 19, "#fff", "middle", 600)
        label(mid, 334, f"Frame {frame+1}   /   {(frame+1)/60:.2f} s", 15, pale, "middle")
    line([(36, 354), (1044, 354)], "#385061")
    label(36, 382, "Height (m)", 16)
    label(1044, 382, f"Ball rise   +{rows[events[2]][0][1]-rows[events[1]][0][1]:.2f} m",
          18, orange, "end", 600)
    label(381, 382, "●  Ball center", 16, orange)
    label(545, 382, "●  Net center node", 16, mint)
    def chart(i, y):
        return 68 + 950*(i+1)/600, 492 - (y-20)*1.88
    for height in (20, 45, 70):
        y = chart(0, height)[1]
        label(53, y+5, height, 14, pale, "end")
        line([(68, y), (1018, y)], "#2d4656")
    for sec in range(0, 11, 2):
        label(68+95*sec, 518, f"{sec} s", 14, pale, "middle")
    for frame in events:
        x, y = chart(frame, rows[frame][0][1])
        line([(x, 398), (x, 492)], "#688494", 1, .7)
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{orange}"/>')
    line([chart(i, row[0][1]) for i, row in enumerate(rows)], orange, 2.6)
    line([chart(i, row[1]) for i, row in enumerate(rows)], mint, 2.1)
    return "\n".join(svg + ["</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.bin_dir.resolve()
    exe = host.find_snippet(directory, "SnippetChainmail")
    if not exe:
        parser.error(f"missing SnippetChainmail in {directory}")
    env = dict(os.environ, PHYSX_AVBD_HEADLESS_PROGRESS="1", PHYSX_AVBD_CHAINMAIL_GRID="1")
    result = subprocess.run([exe, "--headless", "--solver=avbd", "--case=impact",
                             "--frames=600", "--dispatcher-threads=2"], cwd=directory,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, text=True, timeout=300)
    print("\n".join(avbd_gate.gate_lines(result.stdout)))
    result.check_returncode()
    figure = plot(*sample(result.stdout))
    args.output.write_bytes(figure.encode("utf-8"))


if __name__ == "__main__":
    main()
