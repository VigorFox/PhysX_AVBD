"""Build, verify, and package serverless WebGPU versions of official PhysX GPU snippets.

Works directly via local double-click (file://) and any static CDN / static host
(GitHub Pages, Cloudflare Pages, OSS/S3, jsDelivr, Nginx) with zero backend server
and zero COOP/COEP header requirements.

Usage:
    python tools/build_webgpu_snippets.py --verify
    python tools/build_webgpu_snippets.py --no-build --verify
    python tools/build_webgpu_snippets.py --no-build --pack-dist dist/physx-webgpu-demo
    python tools/build_webgpu_snippets.py --no-build --serve --port 8090
    python tools/build_webgpu_snippets.py --snippets hellogrb,pbf --serve
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import functools
import gzip
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PHYSX_ROOT = ROOT / "physx"
SNIPPETS_ROOT = PHYSX_ROOT / "snippets"
DEFAULT_EMSDK = PHYSX_ROOT / "buildtools" / "emsdk"
DEFAULT_WGSL_DIR = (
    PHYSX_ROOT / "compiler" / "vc17win64-slang-gpu" / "out" / "bin"
    / "win.x86_64.vc143.md" / "checked" / "pxg_wgsl"
)
DEFAULT_OUT_DIR = PHYSX_ROOT / "compiler" / "emscripten-wasm64" / "webgpu_snippets"
DEFAULT_CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SNIPPETS: list[dict] = [
    {
        "id": "articulation_coupling",
        "title": "ArticulationCoupling · 6-Bay Multi-Solver Coupling Arena",
        "title_zh": "ArticulationCoupling · 6 仓多求解器耦合竞技场",
        "subtitle": "RC + MC + Rigid + Cloth · Live GPU/CPU AVBD / TGS / PGS Switch",
        "subtitle_zh": "RC + MC + Rigid + Cloth · GPU/CPU AVBD / TGS / PGS 热切换",
        "desc": "6 synchronized coupling bays: RC fighter arm vs rigid tower & MC chain curtain, RC arm wielding 5-link MC flail, 40kg load & floating RC rig on MC spring bridge, closed-loop MC scissor lift carrying RC bot, saturated wall ram, and RC sphere arm with GPU cloth. Press 1-6 to hot-switch 6 backends and F to toggle eFORCE_AVBD_SOLVER.",
        "desc_zh": "6 个同步耦合试验仓：RC 机械臂撞塔与 MC 链帘、RC+5 节 MC 链锤、40kg 重载与 RC 在 MC 弹簧桥上、MC 闭环剪刀升降台托浮 RC 机器人、饱和推墙、RC 球臂与 GPU 布料耦合；支持 1-6 热切 6 种后端与 F 键切换 eFORCE_AVBD_SOLVER。",
        "tags": ["GPU AVBD", "RC + MC Coupling", "6-Bay Arena", "Hot-Switch"],
        "sources": [
            "snippetarticulationcoupling/SnippetArticulationCoupling.cpp",
            "snippetarticulationcoupling/SnippetArticulationCouplingRender.cpp",
        ],
        "actions": [
            {"key": "1", "label": "1·GPU AVBD", "label_zh": "1·GPU AVBD"},
            {"key": "2", "label": "2·CPU AVBD", "label_zh": "2·CPU AVBD"},
            {"key": "3", "label": "3·GPU TGS", "label_zh": "3·GPU TGS"},
            {"key": "4", "label": "4·CPU TGS", "label_zh": "4·CPU TGS"},
            {"key": "5", "label": "5·GPU PGS", "label_zh": "5·GPU PGS"},
            {"key": "6", "label": "6·CPU PGS", "label_zh": "6·CPU PGS"},
            {"key": "F", "label": "F·ForceAVBD: ON", "label_zh": "F·ForceAVBD: ON"},
            {"key": "R", "label": "R·Reset", "label_zh": "R·重置"},
            {"key": "0", "label": "0·Overview", "label_zh": "0·全览"},
            {"key": "U", "label": "U·Bay1 Arm/Curtain", "label_zh": "U·Bay1 臂/帘"},
            {"key": "I", "label": "I·Bay2 Flail", "label_zh": "I·Bay2 链锤"},
            {"key": "O", "label": "O·Bay3 40kg Bridge", "label_zh": "O·Bay3 40kg桥"},
            {"key": "J", "label": "J·Bay4 Scissor", "label_zh": "J·Bay4 剪刀台"},
            {"key": "K", "label": "K·Bay5 Wall Ram", "label_zh": "K·Bay5 推墙"},
            {"key": "L", "label": "L·Bay6 Cloth", "label_zh": "L·Bay6 布料"},
        ],
    },
    {
        "id": "chainmail",
        "title": "Chainmail · High-Mass-Ratio Catch Net (AVBD)",
        "title_zh": "Chainmail · 大质量比锁子甲接球网 (AVBD)",
        "subtitle": "900 Rigid Links + 1,740 Spherical Joints · GPU / CPU AVBD Live Switch",
        "subtitle_zh": "900 刚体节点 + 1,740 球铰链 · GPU / CPU AVBD 实时热切换",
        "desc": "A 30×30 rigid-link chainmail net (900 bodies, 1,740 spherical joints, ~0.06 kg per node) catching a 10-ton wrecking ball (~167,000:1 mass ratio) without tearing or tunneling. Switch live between GPU AVBD (1) and CPU AVBD (2), shoot projectiles (Space), or drop extra heavy balls (B).",
        "desc_zh": "30×30 刚体锁子甲网格（900 个刚体节点、1,740 个球铰链，单节点约 0.06 kg）在约 167,000:1 极端质量比下稳稳接住 10 吨重球。支持按 1 / 2 实时热切换 GPU AVBD 与 CPU AVBD，按 Space 发射炮弹或按 B 追加投掷重球。",
        "tags": ["GPU / CPU AVBD", "1,740 Spherical Joints", "167,000:1 Mass Ratio"],
        "sources": [
            "snippetchainmail/SnippetChainmail.cpp",
            "snippetchainmail/SnippetChainmailRender.cpp",
        ],
        "actions": [
            {"key": "1", "label": "1·GPU AVBD", "label_zh": "1·GPU AVBD"},
            {"key": "2", "label": "2·CPU AVBD", "label_zh": "2·CPU AVBD"},
            {"key": "R", "label": "R·Reset", "label_zh": "R·重置"},
            {"key": " ", "label": "Space·Shoot Ball", "label_zh": "Space·发射炮弹"},
            {"key": "B", "label": "B·Drop Heavy Ball", "label_zh": "B·再投重球"},
        ],
    },
    {
        "id": "hellogrb",
        "title": "HelloGRB · GPU Rigid Body Stacks",
        "title_zh": "HelloGRB · GPU 刚体堆栈",
        "subtitle": "PxRigidDynamic + GPU Broadphase / Narrowphase / TGS",
        "subtitle_zh": "PxRigidDynamic + GPU 宽相/窄相/TGS 求解器",
        "desc": "40 20-layer rigid box pyramids with a heavy impact sphere (8,401 dynamic rigid bodies, full official CUDA scale). Shoot spheres from the camera or spawn new stacks.",
        "desc_zh": "40 座 20 层金字塔刚体方块堆与大质量撞击球（8,401 个动态刚体，完整官方 CUDA 规模），支持相机视角发射球体与动态新增方块堆。",
        "tags": ["GPU Broadphase", "GPU PGS/TGS", "Rigid Bodies"],
        "sources": [
            "snippethellogrb/SnippetHelloGRB.cpp",
            "snippethellogrb/SnippetHelloGRBRender.cpp",
        ],
        "actions": [
            {"key": " ", "label": "Space · Shoot Sphere", "label_zh": "Space · 发射撞击球"},
            {"key": "B", "label": "B · Add Stack", "label_zh": "B · 新增方块堆"},
        ],
    },
    {
        "id": "rb_direct_gpu",
        "title": "RBDirectGPUAPI · Direct GPU Rigid Body API",
        "title_zh": "RBDirectGPUAPI · GPU 直接刚体接口",
        "subtitle": "getRigidDynamicData / setRigidDynamicData",
        "subtitle_zh": "getRigidDynamicData / setRigidDynamicData",
        "desc": "Enables eENABLE_DIRECT_GPU_API to read 8,401 rigid body poses directly from GPU memory for rendering. Press R to reset all poses and velocities in place via the GPU API.",
        "desc_zh": "开启 eENABLE_DIRECT_GPU_API 直接从 GPU 读取 8,401 个刚体位姿渲染，按 R 通过 GPU 接口原地重置所有方块位置与速度。",
        "tags": ["Direct GPU API", "Zero-Actor Readback"],
        "sources": [
            "snippetrbdirectgpuapi/SnippetRBDirectGPUAPI.cpp",
            "snippetrbdirectgpuapi/SnippetRBDirectGPUAPIRender.cpp",
        ],
        "actions": [
            {"key": "R", "label": "R · GPU Direct Reset", "label_zh": "R · GPU 直接重置"},
        ],
    },
    {
        "id": "articulation_direct_gpu",
        "title": "Articulation · All-Joints Gallery (RC & MC)",
        "title_zh": "Articulation · 全关节展台 (RC & MC)",
        "subtitle": "RC + MC All Joint Types · Live MC AVBD / TGS / PGS Switching",
        "subtitle_zh": "RC + MC 全类型关节 · MC 支持 AVBD / TGS / PGS 实现切换",
        "desc": "6 side-by-side stations covering Fix, Revolute, Multi-Turn Unwrapped, 2-Axis Prismatic, 3-Link Spherical, Native 6-DOF D6, Closed-Loop Scissor Lift & 4-Bar Linkage, plus RC Mimic & Tendon. Switch between RC+MC / RC / MC views and hot-switch MC across GPU AVBD, GPU TGS (Native / Embedded AVBD), and GPU PGS (Native / Embedded AVBD).",
        "desc_zh": "6 组同步对比展台完整覆盖 Fix、Revolute、多圈 Unwrapped、2 轴 Prismatic、3 节 Spherical、原生 6-DOF D6、闭环剪刀升降台与四连杆、RC Mimic/Tendon；支持 RC+MC 同屏对比或单显，以及 MC 在 GPU AVBD、GPU TGS（原生/嵌入 AVBD）与 GPU PGS（原生/嵌入 AVBD）间一键热切换。",
        "tags": ["RC + MC", "All Joint Types", "AVBD / TGS / PGS", "Closed Loop"],
        "sources": [
            "snippetdirectgpuapiarticulation/SnippetDirectGPUAPIArticulation.cpp",
            "snippetdirectgpuapiarticulation/SnippetDirectGPUAPIArticulationRender.cpp",
        ],
        "actions": [
            {"key": "1", "label": "1·GPU AVBD (MC=AVBD)", "label_zh": "1·GPU AVBD (MC=AVBD)"},
            {"key": "2", "label": "2·GPU TGS (MC=TGS)", "label_zh": "2·GPU TGS (MC=TGS)"},
            {"key": "3", "label": "3·GPU TGS (MC=AVBD)", "label_zh": "3·GPU TGS (MC=AVBD)"},
            {"key": "4", "label": "4·GPU PGS (MC=PGS)", "label_zh": "4·GPU PGS (MC=PGS)"},
            {"key": "5", "label": "5·GPU PGS (MC=AVBD)", "label_zh": "5·GPU PGS (MC=AVBD)"},
            {"key": "7", "label": "7·RC+MC Compare", "label_zh": "7·RC+MC 对比"},
            {"key": "8", "label": "8·RC Only", "label_zh": "8·仅 RC"},
            {"key": "9", "label": "9·MC Only", "label_zh": "9·仅 MC"},
            {"key": "R", "label": "R·Reset", "label_zh": "R·重置"},
            {"key": "0", "label": "0·Overview", "label_zh": "0·全览"},
            {"key": "U", "label": "U·S1 Scissor", "label_zh": "U·S1 剪刀台"},
            {"key": "I", "label": "I·S2 Rev/MultiTurn", "label_zh": "I·S2 旋转/多圈"},
            {"key": "O", "label": "O·S3 Prismatic XY", "label_zh": "O·S3 平移天车"},
            {"key": "J", "label": "J·S4 Spherical", "label_zh": "J·S4 球铰链"},
            {"key": "K", "label": "K·S5 Fix Beam", "label_zh": "K·S5 固定悬臂"},
            {"key": "L", "label": "L·S6 4-Bar/D6", "label_zh": "L·S6 四连杆/D6"},
        ],
    },
    {
        "id": "deformable_volume",
        "title": "DeformableVolume · Tetrahedral FEM Soft Bodies",
        "title_zh": "DeformableVolume · 有限元四面体软体",
        "subtitle": "PxDeformableVolume + Tetrahedral FEM",
        "subtitle_zh": "PxDeformableVolume + Tetrahedral FEM",
        "desc": "Tetrahedral FEM cube, sphere, and cone soft bodies colliding, deforming, and rebounding elastically under gravity on GPU.",
        "desc_zh": "四面体网格构成的立方体、球体与圆锥体软体在重力下相互碰撞、大变形与弹性回弹。",
        "tags": ["FEM Soft Body", "Tetrahedral Mesh", "GPU Solver"],
        "sources": [
            "snippetdeformablevolume/SnippetDeformableVolume.cpp",
            "snippetdeformablevolume/SnippetDeformableVolumeRender.cpp",
        ],
        "actions": [],
    },
    {
        "id": "deformable_surface",
        "title": "DeformableSurface · XPBD FEM Cloth (OGC Anti-Penetration)",
        "title_zh": "DeformableSurface · XPBD 有限元布料 (OGC 防穿透)",
        "subtitle": "PxSolverType::eTGS FEMCloth XPBD + GPU OGC Self-Collision (200×200)",
        "subtitle_zh": "PxSolverType::eTGS FEMCloth XPBD + GPU OGC 自碰撞（200×200）",
        "desc": "200×200 FEM cloth (40,000 vertices) solved with native GPU XPBD (TGS) membrane/bending and rigid friction. Press O to toggle between OGC and native XPBD self-collision, or R to reset.",
        "desc_zh": "200×200 有限元布料（40,000 顶点）采用原生 GPU FEMCloth XPBD（TGS）膜与弯曲求解及刚体摩擦，支持按 O 键实时切换 OGC 与原生 XPBD 自碰撞，按 R 键重置布料。",
        "tags": ["FEM Cloth", "XPBD TGS", "OGC / Native Toggle"],
        "sources": [
            "snippetdeformablesurface/SnippetDeformablesurface.cpp",
            "snippetdeformablesurface/SnippetDeformableSurfaceRender.cpp",
            "snippetdeformablesurface/SnippetDeformableSurfaceHeadless.cpp",
        ],
        "actions": [
            {"key": "O", "label": "O · Self-Collision: OGC", "label_zh": "O · 自碰撞: OGC"},
            {"key": "R", "label": "R · Reset Cloth", "label_zh": "R · 重置布料"},
        ],
    },
    {
        "id": "deformable_surface_skinning",
        "title": "DeformableSurfaceSkinning · GPU AVBD + OGC Skinned Cloth",
        "title_zh": "DeformableSurfaceSkinning · GPU AVBD + OGC 蒙皮防穿透",
        "subtitle": "PxSolverType::eAVBD + Conservative OGC Anti-Penetration + High-Res Skinning",
        "subtitle_zh": "PxSolverType::eAVBD + OGC 保守防穿透 + 高清蒙皮曲面",
        "desc": "Dual stacked cloth layers solved by GPU AVBD + OGC draping over a rotating sphere and driving high-resolution skinned meshes without penetration.",
        "desc_zh": "双层叠放布料通过 GPU AVBD + OGC 求解器垂落在旋转球体上，驱动高细分蒙皮网格无穿透自然垂坠与搓动。",
        "tags": ["AVBD OGC", "Anti-Penetration", "Deformable Skinning"],
        "sources": [
            "snippetdeformablesurfaceskinning/SnippetDeformableSurfaceSkinning.cpp",
            "snippetdeformablesurfaceskinning/SnippetDeformableSurfaceSkinningRender.cpp",
            "snippetdeformablesurfaceskinning/SnippetDeformableSurfaceSkinningHeadless.cpp",
        ],
        "actions": [],
    },
    {
        "id": "pbf",
        "title": "PBF · GPU Particle Fluid & Foam",
        "title_zh": "PBF · GPU 粒子流体与泡沫",
        "subtitle": "PxPBDParticleSystem + Diffuse Foam + Wave Maker",
        "subtitle_zh": "PxPBDParticleSystem + Diffuse Foam + 造波挡板",
        "desc": "Position-Based Fluid simulation (450k fluid + 500k diffuse foam = 950k particles) with surface tension, viscosity, moving wave-maker wall, buoyant crates, and live TGS / AVBD solver switch.",
        "desc_zh": "位置动力学流体粒子（45 万流体粒子 + 50 万泡沫白水粒子，总计 95 万粒子）与表面张力/粘性模拟，搭配运动造波墙、悬浮刚体木箱，并支持 TGS / AVBD 求解器一键切换。",
        "tags": ["PBD Fluid", "AVBD", "Diffuse Particles", "Fluid-Rigid Coupling"],
        "sources": [
            "snippetpbf/SnippetPBF.cpp",
            "snippetpbf/SnippetPBFRender.cpp",
        ],
        "actions": [
            {"key": "P", "label": "P · Toggle Fluid", "label_zh": "P · 切换流体运行"},
            {"key": "O", "label": "O · Step Fluid", "label_zh": "O · 流体单步"},
        ],
    },
    {
        "id": "sdf",
        "title": "SDF · GPU Signed Distance Field Concave Bowls",
        "title_zh": "SDF · GPU 有向距离场凹面碗堆叠",
        "subtitle": "PxTriangleMesh SDF + eENABLE_GYROSCOPIC_FORCES",
        "subtitle_zh": "PxTriangleMesh SDF + eENABLE_GYROSCOPIC_FORCES",
        "desc": "24 detailed concave triangle-mesh bowls nesting and stacking accurately using baked GPU SDF collision.",
        "desc_zh": "24 个精细凹面三角网格碗通过烘焙后的 GPU SDF 精确嵌套与碰撞堆叠。",
        "tags": ["GPU SDF", "Triangle Mesh", "Concave Dynamic"],
        "sources": [
            "snippetsdf/SnippetSDF.cpp",
            "snippetsdf/SnippetSDFRender.cpp",
        ],
        "actions": [],
    },
]

COMMON_SOURCES = [
    "snippetcommon/ClassicMain.cpp",
    "snippetutils/SnippetUtils.cpp",
    "snippetrender/SnippetCamera.cpp",
    "snippetrender/SnippetRenderWeb.cpp",
]


def em_env(empp: Path) -> dict[str, str]:
    env = os.environ.copy()
    for bad in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "INCLUDE", "LIB"):
        env.pop(bad, None)
    emsdk_root = empp.parents[2]
    env["EMSDK"] = str(emsdk_root)
    node_dirs = list((emsdk_root / "node").glob("*/bin")) or list((emsdk_root / "node").glob("*"))
    if node_dirs:
        nexe = node_dirs[0] / ("node.exe" if os.name == "nt" else "node")
        if nexe.exists():
            env["EMSDK_NODE"] = str(nexe)
    py_dirs = list((emsdk_root / "python").glob("*"))
    if py_dirs:
        pexe = py_dirs[0] / ("python.exe" if os.name == "nt" else "python")
        if pexe.exists():
            env["EMSDK_PYTHON"] = str(pexe)
    env["PATH"] = str(empp.parent) + os.pathsep + env.get("PATH", "")
    return env


def common_cxx_flags() -> list[str]:
    return [
        "-O3",
        "-std=c++17",
        "-fno-rtti",
        "-sMEMORY64=1",
        "-msimd128",
        "-msse2",
        "-DRENDER_SNIPPET=1",
        "-DPX_PHYSX_STATIC_LIB",
        "-DPX_PHYSX_GPU_STATIC",
        "-DPX_PHYSX_GPU_SLANG=1",
        "-DNDEBUG",
        "-DPX_CHECKED=1",
        "-Wno-error",
        "-Wno-unused-command-line-argument",
        f"-I{PHYSX_ROOT / 'include'}",
        f"-I{PHYSX_ROOT / 'include' / 'cudamanager'}",
        f"-I{PHYSX_ROOT / 'source' / 'foundation' / 'include'}",
    ]


def find_static_libs(build_dir: Path) -> list[Path]:
    lib_dir = PHYSX_ROOT / "lib" / "bin" / "emscripten.wasm64" / "checked"
    if not lib_dir.exists():
        raise FileNotFoundError(f"Missing emscripten static lib dir: {lib_dir}")
    libs = sorted(lib_dir.glob("*.a"))
    if not libs:
        raise FileNotFoundError(f"No static .a libs found under {lib_dir}")
    return libs


def run_cmd(cmd: list[str], env: dict[str, str], label: str) -> None:
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode != 0:
        print(f"[SNIPPETS_ERR] {label} failed (exit {r.returncode}):\n{r.stdout}", flush=True)
        raise RuntimeError(f"{label} failed")


def find_binaryen_lowering_wasm_opt(emsdk_root: Path) -> Path:
    exe = "wasm-opt.exe" if os.name == "nt" else "wasm-opt"
    cand = emsdk_root / "binaryen-lowering" / "bin" / exe
    if cand.exists():
        return cand
    raise FileNotFoundError(
        f"Missing Binaryen >= 134 wasm-opt at {cand} (needed for SIMD --memory64-lowering). "
        "Run: python tools/fetch_emsdk.py"
    )


def lower_wasm_to_wasm32(wasm_opt: Path, wasm_path: Path, js_path: Path, sid: str) -> None:
    """Lower MEMORY64=1+ASYNCIFY=1 output to standard WASM32 (zero Memory64, zero JSPI)."""
    lower_cmd = [
        str(wasm_opt),
        "--memory64-lowering",
        "--table64-lowering",
        "--strip-target-features",
        "--mvp-features",
        "--enable-bulk-memory",
        "--enable-bulk-memory-opt",
        "--enable-call-indirect-overlong",
        "--enable-memory64",
        "--enable-multivalue",
        "--enable-mutable-globals",
        "--enable-nontrapping-float-to-int",
        "--enable-reference-types",
        "--enable-sign-ext",
        "--enable-simd",
        str(wasm_path),
        "-o", str(wasm_path),
    ]
    print(f"[LOWER] {sid} -> standard WASM32 (--memory64-lowering)", flush=True)
    run_cmd(lower_cmd, os.environ.copy(), f"lower {sid}")

    # Strictly validate that zero Memory64 instructions/metadata remain.
    val_cmd = [
        str(wasm_opt),
        "--mvp-features",
        "--enable-bulk-memory",
        "--enable-bulk-memory-opt",
        "--enable-multivalue",
        "--enable-mutable-globals",
        "--enable-nontrapping-float-to-int",
        "--enable-reference-types",
        "--enable-sign-ext",
        "--enable-simd",
        "--disable-memory64",
        "--print-features",
        str(wasm_path),
    ]
    run_cmd(val_cmd, os.environ.copy(), f"validate-no-mem64 {sid}")

    js_txt = js_path.read_text(encoding="utf-8")
    old_grow = "wasmMemory.grow(BigInt(pages))"
    new_grow = "wasmMemory.grow(pages)"
    if old_grow in js_txt:
        js_txt = js_txt.replace(old_grow, new_grow)
        js_path.write_text(js_txt, encoding="utf-8")
    elif new_grow not in js_txt:
        raise RuntimeError(f"Expected wasmMemory.grow in {js_path.name} for WASM32 lowering patch")


def build_all(empp: Path, out_dir: Path, wgsl_dir: Path, target_ids: set[str] | None) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    env = em_env(empp)
    flags = common_cxx_flags()
    libs = find_static_libs(PHYSX_ROOT / "compiler" / "emscripten-wasm64")
    wasm_opt = find_binaryen_lowering_wasm_opt(empp.parents[2])

    selected = [s for s in SNIPPETS if target_ids is None or s["id"] in target_ids]
    if not selected:
        raise ValueError("No matching snippets selected")

    # Gather unique .cpp files to compile
    all_cpps: dict[str, Path] = {}
    for rel in COMMON_SOURCES:
        all_cpps[rel] = obj_dir / (rel.replace("/", "_").replace(".cpp", ".o"))
    for s in selected:
        for rel in s["sources"]:
            all_cpps[rel] = obj_dir / (rel.replace("/", "_").replace(".cpp", ".o"))

    def compile_one(item: tuple[str, Path]) -> None:
        rel, obj = item
        src = SNIPPETS_ROOT / rel
        deps = [src, *src.parent.glob("*.h"), *(SNIPPETS_ROOT / "snippetcommon").glob("*.h")]
        latest_mtime = max(p.stat().st_mtime for p in deps)
        if obj.exists() and obj.stat().st_mtime >= latest_mtime:
            return
        print(f"[CC] {rel}", flush=True)
        run_cmd([str(empp), "-c", str(src), "-o", str(obj), *flags], env, f"compile {rel}")

    with ThreadPoolExecutor(max_workers=min(8, len(all_cpps))) as ex:
        list(ex.map(compile_one, all_cpps.items()))

    common_objs = [str(all_cpps[rel]) for rel in COMMON_SOURCES]

    def link_one(s: dict) -> None:
        sid = s["id"]
        out_js = out_dir / f"{sid}.js"
        out_wasm = out_dir / f"{sid}.wasm"
        objs = [*common_objs, *[str(all_cpps[rel]) for rel in s["sources"]]]
        cmd = [
            str(empp),
            *objs,
            "-o", str(out_js),
            "-O3",
            "-std=c++17",
            "-sMEMORY64=1",
            "-msimd128",
            "-msse2",
            "-sASYNCIFY=1",
            "-sASYNCIFY_STACK_SIZE=131072",
            "-sALLOW_MEMORY_GROWTH=1",
            "-sINITIAL_MEMORY=134217728",
            "-sMAXIMUM_MEMORY=2147483648",
            "-sSTACK_SIZE=4194304",
            "-sEXIT_RUNTIME=1",
            "-sEXPORTED_RUNTIME_METHODS=['ENV']",
            "-Wl,--start-group",
            *[str(p) for p in libs],
            "-Wl,--end-group",
            "--preload-file", f"{wgsl_dir}@/pxg_wgsl",
        ]
        print(f"[LINK] {sid} -> {out_js.name}", flush=True)
        run_cmd(cmd, env, f"link {sid}")
        lower_wasm_to_wasm32(wasm_opt, out_wasm, out_js, sid)

    with ThreadPoolExecutor(max_workers=min(3, len(selected))) as ex:
        list(ex.map(link_one, selected))

    return selected


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PhysX 5.9 WebGPU GPU Snippets Gallery</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0f17;
    --panel: #121826;
    --card: #182032;
    --card-active: #1f2b44;
    --border: #26314a;
    --accent: #4cc2ff;
    --accent2: #76e4a8;
    --text: #e6ecf5;
    --muted: #93a1ba;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    overflow: hidden;
  }
  .layout {
    display: flex; width: 100%; height: 100vh; height: 100dvh; position: relative;
  }
  .sidebar {
    width: 330px; min-width: 330px; flex-shrink: 0;
    background: var(--panel); border-right: 1px solid var(--border);
    overflow: hidden;
    transition: width 0.2s ease, min-width 0.2s ease, transform 0.2s ease, opacity 0.18s ease, border-color 0.2s ease;
  }
  .sidebar-inner {
    width: 330px; height: 100%;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .layout.sidebar-collapsed .sidebar {
    width: 0; min-width: 0; border-right-width: 0; border-right-color: transparent;
    opacity: 0; pointer-events: none;
  }
  .header {
    padding: 14px 14px 12px 16px; border-bottom: 1px solid var(--border);
  }
  .header-top {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px;
  }
  .header h1 {
    margin: 0; font-size: 15px; font-weight: 700; letter-spacing: 0.2px;
    display: flex; align-items: center; gap: 6px; white-space: nowrap; min-width: 0;
  }
  .badge {
    font-size: 10.5px; padding: 2px 6px; border-radius: 999px;
    background: rgba(76, 194, 255, 0.16); color: var(--accent); font-weight: 600;
  }
  .sidebar-collapse-btn {
    flex-shrink: 0; display: inline-flex; align-items: center; gap: 4px;
    background: rgba(29, 41, 64, 0.92); color: #d8e5fb;
    border: 1px solid rgba(120, 160, 225, 0.35); border-radius: 7px;
    padding: 4px 8px; font-size: 11.5px; font-weight: 600; line-height: 1.2;
    cursor: pointer; white-space: nowrap;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
  }
  .sidebar-collapse-btn:hover {
    background: rgba(45, 65, 102, 0.96); border-color: var(--accent); color: #ffffff;
  }
  .sidebar-collapse-btn svg { width: 13px; height: 13px; flex-shrink: 0; }
  .sidebar-reopen-btn {
    position: fixed; left: 0; top: 50%; transform: translate(-100%, -50%);
    z-index: 35; display: inline-flex; flex-direction: column; align-items: center; justify-content: center; gap: 5px;
    min-width: 30px; min-height: 64px; padding: 10px 6px;
    background: rgba(18, 24, 38, 0.88); backdrop-filter: blur(8px);
    color: #e6ecf5; border: 1px solid rgba(110, 145, 205, 0.42); border-left: 0;
    border-radius: 0 10px 10px 0; cursor: pointer;
    box-shadow: 4px 0 18px rgba(0, 0, 0, 0.45);
    opacity: 0; pointer-events: none;
    transition: transform 0.2s ease, opacity 0.18s ease, background 0.12s, border-color 0.12s;
  }
  .layout.sidebar-collapsed .sidebar-reopen-btn {
    transform: translate(0, -50%); opacity: 1; pointer-events: auto;
  }
  .sidebar-reopen-btn:hover {
    background: rgba(31, 43, 68, 0.96); border-color: var(--accent); color: #ffffff;
  }
  .sidebar-reopen-btn svg { width: 14px; height: 14px; flex-shrink: 0; color: var(--accent); }
  .sidebar-reopen-label {
    font-size: 11px; font-weight: 650; letter-spacing: 0.6px;
    writing-mode: vertical-rl; text-orientation: mixed; line-height: 1;
  }
  html[lang^="zh"] .sidebar-reopen-label {
    text-orientation: upright; letter-spacing: 2px;
  }
  .sidebar-backdrop {
    display: none; position: fixed; inset: 0; z-index: 38;
    background: rgba(4, 7, 13, 0.56); backdrop-filter: blur(2px);
    opacity: 0; pointer-events: none; transition: opacity 0.2s ease;
  }
  .header p { margin: 0; font-size: 11.5px; color: var(--muted); line-height: 1.45; }
  .list { flex: 1; overflow-y: auto; padding: 10px 12px 16px; display: flex; flex-direction: column; gap: 8px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 12px; cursor: pointer; text-align: left; color: inherit;
    transition: border-color 0.15s, background 0.15s, transform 0.1s;
  }
  .card:hover { border-color: #3d527d; background: #1c263b; }
  .card.active { border-color: var(--accent); background: var(--card-active); box-shadow: 0 0 0 1px rgba(76, 194, 255, 0.25); }
  .card-title { font-size: 13.5px; font-weight: 650; margin-bottom: 3px; color: #f4f7fc; }
  .card-sub { font-size: 11px; color: var(--accent); margin-bottom: 6px; font-family: ui-monospace, Consolas, monospace; }
  .card-desc { font-size: 11.5px; color: var(--muted); line-height: 1.45; margin-bottom: 7px; }
  .tags { display: flex; flex-wrap: wrap; gap: 4px; }
  .tag {
    font-size: 10px; padding: 2px 6px; border-radius: 4px;
    background: rgba(255,255,255,0.06); color: #b7c4da;
  }
  .footer {
    padding: 10px 14px; border-top: 1px solid var(--border);
    font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .footer a { color: var(--accent); text-decoration: none; }
  .footer a:hover { text-decoration: underline; }
  .main { flex: 1; min-width: 0; position: relative; background: #090d14; }
  iframe { width: 100%; height: 100%; border: 0; display: block; }
  @media (max-width: 768px) {
    .sidebar {
      position: fixed; top: 0; left: 0; bottom: 0; z-index: 40;
      width: min(330px, 86vw); min-width: 0; max-width: 86vw;
      box-shadow: 12px 0 32px rgba(0, 0, 0, 0.58);
      transform: translateX(0); opacity: 1;
    }
    .sidebar-inner { width: 100%; }
    .layout.sidebar-collapsed .sidebar {
      width: min(330px, 86vw); min-width: 0;
      transform: translateX(-105%); opacity: 0; pointer-events: none;
    }
    .sidebar-backdrop { display: block; }
    .layout:not(.sidebar-collapsed) .sidebar-backdrop {
      opacity: 1; pointer-events: auto;
    }
    .sidebar-reopen-btn { min-width: 34px; min-height: 72px; padding: 11px 7px; }
  }
</style>
</head>
<body>
<div class="layout" id="layout">
  <aside class="sidebar" id="sidebar">
    <div class="sidebar-inner">
      <div class="header">
        <div class="header-top">
          <h1>PhysX 5.9 WebGPU <span class="badge">WASM</span></h1>
          <button class="sidebar-collapse-btn" id="btnCollapseSidebar" type="button" aria-controls="sidebar" aria-expanded="true">
            <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.5 3.5L6 8l4.5 4.5"/><path d="M5.5 3.5L1 8l4.5 4.5" opacity="0.55"/></svg>
            <span id="collapseLabel">Hide</span>
          </button>
        </div>
        <p id="headerDesc"></p>
      </div>
      <div class="list" id="snippetList"></div>
      <div class="footer">
        <span id="gpuSupportText"></span>
        <a id="standaloneLink" href="#" target="_blank" rel="noopener"></a>
      </div>
    </div>
  </aside>
  <div class="sidebar-backdrop" id="sidebarBackdrop" aria-hidden="true"></div>
  <button class="sidebar-reopen-btn" id="btnExpandSidebar" type="button" aria-controls="sidebar" aria-expanded="false">
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5.5 3.5L10 8l-4.5 4.5"/><path d="M10.5 3.5L15 8l-4.5 4.5" opacity="0.55"/></svg>
    <span class="sidebar-reopen-label" id="expandLabel">Demos</span>
  </button>
  <main class="main">
    <iframe id="viewerFrame" title="PhysX WebGPU Snippet Viewer" allow="clipboard-write"></iframe>
  </main>
</div>
<script>
const SNIPPETS = __SNIPPETS_JSON__;
const layoutEl = document.getElementById('layout');
const listEl = document.getElementById('snippetList');
const frameEl = document.getElementById('viewerFrame');
const standaloneEl = document.getElementById('standaloneLink');
const supportEl = document.getElementById('gpuSupportText');
const headerDescEl = document.getElementById('headerDesc');
const btnCollapseSidebar = document.getElementById('btnCollapseSidebar');
const btnExpandSidebar = document.getElementById('btnExpandSidebar');
const collapseLabelEl = document.getElementById('collapseLabel');
const expandLabelEl = document.getElementById('expandLabel');
const sidebarBackdropEl = document.getElementById('sidebarBackdrop');
const isFileProto = location.protocol === 'file:';
const params = new URLSearchParams(location.search);
const hasCdn = !!(params.get('cdn') || params.get('assetBase') || globalThis.__PX_ASSET_BASE__);
const mobileMq = window.matchMedia ? window.matchMedia('(max-width: 768px)') : { matches: false };

const I18N_INDEX = {
  en: {
    htmlLang: 'en',
    pageTitle: 'PhysX 5.9 WebGPU GPU Snippets Gallery',
    headerDesc: 'Official GPU Snippets running via Slang -> WGSL + WebGPU, supporting direct local double-click (file://) and static CDN hosting.',
    modeFileCdn: 'Local + CDN',
    modeFileLocal: 'Local Offline',
    modeHttpCdn: 'CDN Hosted',
    modeHttpStatic: 'Static Web',
    gpuReady: 'WebGPU Ready · ',
    gpuMissing: 'WebGPU (navigator.gpu) unavailable',
    openTab: 'Open in New Tab ↗',
    collapseBtn: 'Hide',
    collapseTitle: 'Collapse sidebar',
    expandBtn: 'Demos',
    expandTitle: 'Show demo list sidebar',
  },
  zh: {
    htmlLang: 'zh-CN',
    pageTitle: 'PhysX 5.9 WebGPU GPU 示例画廊',
    headerDesc: '官方 GPU Snippets 直接通过 Slang → WGSL + WebGPU 运行，支持本地双击（file://）与静态 CDN 托管。',
    modeFileCdn: '本地+CDN',
    modeFileLocal: '本地离线',
    modeHttpCdn: 'CDN 托管',
    modeHttpStatic: '静态网页',
    gpuReady: 'WebGPU 就绪 · ',
    gpuMissing: '当前浏览器未开启 navigator.gpu',
    openTab: '新标签页打开 ↗',
    collapseBtn: '收起',
    collapseTitle: '收起侧边栏',
    expandBtn: '示例',
    expandTitle: '展开示例侧边栏',
  },
};

function normalizeLang(v) {
  if (!v) return null;
  const s = String(v).trim().toLowerCase();
  if (s.startsWith('zh')) return 'zh';
  if (s.startsWith('en')) return 'en';
  return null;
}

function detectInitialLang() {
  const fromQuery = normalizeLang(params.get('lang'));
  if (fromQuery) return fromQuery;
  try {
    const saved = normalizeLang(localStorage.getItem('pxWebGpuLang'));
    if (saved) return saved;
  } catch (_e) {}
  const navLang = (Array.isArray(navigator.languages) && navigator.languages.length > 0)
    ? navigator.languages[0]
    : (navigator.language || '');
  return normalizeLang(navLang) === 'zh' ? 'zh' : 'en';
}

let currentLang = detectInitialLang();
let activeSnippetId = null;

function pickText(obj, field) {
  return (currentLang === 'zh' && obj[field + '_zh']) ? obj[field + '_zh'] : obj[field];
}

function renderIndexLanguage() {
  const t = I18N_INDEX[currentLang] || I18N_INDEX.en;
  document.documentElement.lang = t.htmlLang;
  document.title = t.pageTitle;
  headerDescEl.textContent = t.headerDesc;
  standaloneEl.textContent = t.openTab;
  collapseLabelEl.textContent = t.collapseBtn;
  btnCollapseSidebar.title = t.collapseTitle;
  btnCollapseSidebar.setAttribute('aria-label', t.collapseTitle);
  expandLabelEl.textContent = t.expandBtn;
  btnExpandSidebar.title = t.expandTitle;
  btnExpandSidebar.setAttribute('aria-label', t.expandTitle);

  const modeLabel = isFileProto
    ? (hasCdn ? t.modeFileCdn : t.modeFileLocal)
    : (hasCdn ? t.modeHttpCdn : t.modeHttpStatic);
  if (navigator.gpu) {
    supportEl.textContent = t.gpuReady + modeLabel;
    supportEl.style.color = '#76e4a8';
  } else {
    supportEl.textContent = t.gpuMissing;
    supportEl.style.color = '#ff7b7b';
  }

  for (const el of document.querySelectorAll('.card')) {
    const s = SNIPPETS.find((x) => x.id === el.dataset.id);
    if (!s) continue;
    el.querySelector('.card-title').textContent = pickText(s, 'title');
    el.querySelector('.card-sub').textContent = pickText(s, 'subtitle');
    el.querySelector('.card-desc').textContent = pickText(s, 'desc');
  }
  if (activeSnippetId) {
    standaloneEl.href = buildViewerUrl(activeSnippetId, false);
  }
}

function setLanguage(lang, notifyChild = true) {
  const norm = normalizeLang(lang) || 'en';
  currentLang = norm;
  try { localStorage.setItem('pxWebGpuLang', currentLang); } catch (_e) {}
  try {
    if (!isFileProto && history.replaceState) {
      const nextUrl = new URL(location.href);
      nextUrl.searchParams.set('lang', currentLang);
      history.replaceState(null, '', nextUrl.pathname + nextUrl.search);
    }
  } catch (_e) {}
  renderIndexLanguage();
  if (notifyChild && frameEl && frameEl.contentWindow) {
    try { frameEl.contentWindow.postMessage({ type: 'pxSetLang', lang: currentLang }, '*'); } catch (_e) {}
  }
}

window.addEventListener('message', (ev) => {
  if (ev && ev.data && ev.data.type === 'pxSetLang') {
    const norm = normalizeLang(ev.data.lang);
    if (norm && norm !== currentLang) setLanguage(norm, false);
  }
});

let isFirstSelect = true;
function buildViewerUrl(id, includeFirstOnly = true) {
  const vq = new URLSearchParams();
  vq.set('snippet', id);
  vq.set('lang', currentLang);
  for (const key of ['cdn', 'assetBase', 'mode', 'noprewarm', 'splitPass', 'noDemote', 'simIos', 'diag']) {
    const val = params.get(key);
    if (val) vq.set(key, val);
  }
  if (!vq.get('cdn') && !vq.get('assetBase') && globalThis.__PX_ASSET_BASE__) {
    vq.set('cdn', String(globalThis.__PX_ASSET_BASE__));
  }
  if (includeFirstOnly && isFirstSelect) {
    for (const key of ['solver', 'forceAvbd', 'coord', 'selfCollision', 'autorun']) {
      const val = params.get(key);
      if (val) vq.set(key, val);
    }
  }
  if (!isFileProto) vq.set('v', '__BUILD_STAMP__');
  return 'viewer.html?' + vq.toString();
}

function selectSnippet(id) {
  activeSnippetId = id;
  const url = buildViewerUrl(id, true);
  isFirstSelect = false;
  // Force full reload of iframe so WASM64 module tears down cleanly between demos
  frameEl.src = 'about:blank';
  setTimeout(() => { frameEl.src = url; }, 30);
  standaloneEl.href = buildViewerUrl(id, false);
  try {
    if (!isFileProto && history.replaceState) {
      const nextUrl = new URL(location.href);
      nextUrl.searchParams.set('snippet', id);
      history.replaceState(null, '', nextUrl.pathname + nextUrl.search);
    }
  } catch (_e) {}
  document.querySelectorAll('.card').forEach((el) => {
    el.classList.toggle('active', el.dataset.id === id);
  });
}

let sidebarCollapsed = false;
function applySidebarState(collapsed, persistDesktop = false) {
  sidebarCollapsed = !!collapsed;
  layoutEl.classList.toggle('sidebar-collapsed', sidebarCollapsed);
  btnCollapseSidebar.setAttribute('aria-expanded', String(!sidebarCollapsed));
  btnExpandSidebar.setAttribute('aria-expanded', String(!sidebarCollapsed));
  if (persistDesktop && !mobileMq.matches) {
    try { localStorage.setItem('pxWebGpuSidebarCollapsed', sidebarCollapsed ? '1' : '0'); } catch (_e) {}
  }
}

function detectInitialSidebarCollapsed() {
  const qSidebar = params.get('sidebar');
  if (qSidebar === '0' || qSidebar === 'collapsed' || qSidebar === 'hidden') return true;
  if (qSidebar === '1' || qSidebar === 'open' || qSidebar === 'expanded') return false;
  if (mobileMq.matches) return true;
  try {
    return localStorage.getItem('pxWebGpuSidebarCollapsed') === '1';
  } catch (_e) {
    return false;
  }
}

btnCollapseSidebar.addEventListener('click', () => applySidebarState(true, true));
btnExpandSidebar.addEventListener('click', () => applySidebarState(false, true));
sidebarBackdropEl.addEventListener('click', () => applySidebarState(true, false));
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && mobileMq.matches && !sidebarCollapsed) {
    applySidebarState(true, false);
  }
});
if (mobileMq.addEventListener) {
  mobileMq.addEventListener('change', (ev) => {
    if (ev.matches) applySidebarState(true, false);
  });
}

for (const s of SNIPPETS) {
  const btn = document.createElement('button');
  btn.className = 'card';
  btn.dataset.id = s.id;
  btn.innerHTML =
    '<div class="card-title"></div>' +
    '<div class="card-sub"></div>' +
    '<div class="card-desc"></div>' +
    '<div class="tags">' + s.tags.map((t) => '<span class="tag">' + t + '</span>').join('') + '</div>';
  btn.addEventListener('click', () => {
    selectSnippet(s.id);
    if (mobileMq.matches) applySidebarState(true, false);
  });
  listEl.appendChild(btn);
}

applySidebarState(detectInitialSidebarCollapsed(), false);
renderIndexLanguage();
const initId = params.get('snippet') || (SNIPPETS[0] && SNIPPETS[0].id) || 'hellogrb';
selectSnippet(SNIPPETS.some((s) => s.id === initId) ? initId : SNIPPETS[0].id);
</script>
</body>
</html>
"""

VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PhysX WebGPU Snippet Viewer</title>
<style>
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #0c111b; color: #e8eef8;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  .hud-top {
    position: fixed; top: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: flex-start;
    pointer-events: none; gap: 12px; z-index: 10;
  }
  .hud-left { display: flex; flex-direction: column; gap: 8px; max-width: 56%; pointer-events: none; }
  .hud-extra {
    margin: 0; white-space: pre-wrap; font-family: ui-monospace, Consolas, monospace;
    font-size: 10.5px; line-height: 1.42; color: #d6e4fb; padding: 8px 11px;
  }
  .hud-extra.hidden { display: none; }
  .pill {
    pointer-events: auto;
    background: rgba(14, 20, 32, 0.82); backdrop-filter: blur(8px);
    border: 1px solid rgba(110, 145, 205, 0.28); border-radius: 10px;
    padding: 9px 13px; font-size: 12px; line-height: 1.5;
    box-shadow: 0 8px 24px rgba(0,0,0,0.35);
  }
  .title-main { font-size: 14px; font-weight: 700; color: #ffffff; margin-bottom: 2px; }
  .stats-grid {
    display: grid; grid-template-columns: repeat(4, auto); gap: 4px 14px;
    font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; color: #b9c7df;
  }
  .val { color: #7ae5b0; font-weight: 600; }
  .val.warn { color: #ffd166; }
  .val.err { color: #ff6b6b; }
  .controls { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; max-width: 43%; justify-content: flex-end; }
  button.ctrl {
    pointer-events: auto; cursor: pointer;
    background: rgba(29, 41, 64, 0.92); color: #e8eef8;
    border: 1px solid rgba(120, 160, 225, 0.35); border-radius: 7px;
    padding: 5px 9px; font-size: 11.5px; font-weight: 600;
    transition: background 0.12s, border-color 0.12s;
  }
  button.ctrl:hover { background: rgba(45, 65, 102, 0.96); border-color: #4cc2ff; }
  button.ctrl.active { background: #1e4b6e; border-color: #4cc2ff; color: #ffffff; }
  .lang-switch {
    pointer-events: auto; display: inline-flex; border: 1px solid rgba(120, 160, 225, 0.35);
    border-radius: 7px; overflow: hidden; background: rgba(20, 29, 46, 0.92);
  }
  .lang-btn {
    border: 0; background: transparent; color: #9db0ce; cursor: pointer;
    font-size: 11px; font-weight: 650; padding: 5px 8px; line-height: 1.1;
    transition: background 0.12s, color 0.12s;
  }
  .lang-btn:hover { color: #ffffff; }
  .lang-btn.active { background: #1e4b6e; color: #ffffff; }
  .hud-bottom {
    position: fixed; bottom: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none; z-index: 10;
  }
  .err-toggle { cursor: pointer; text-decoration: underline dotted rgba(185,199,223,0.45); }
  .diag-panel {
    position: fixed; left: 12px; right: 12px; bottom: 52px; max-width: 760px; max-height: 54vh;
    z-index: 34; display: flex; flex-direction: column; gap: 6px;
    background: rgba(11, 16, 28, 0.95); backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 107, 107, 0.55); border-radius: 10px;
    padding: 10px 12px; color: #e8eef8; box-shadow: 0 12px 32px rgba(0,0,0,0.55);
  }
  .diag-panel.hidden { display: none; }
  .diag-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 12px; font-weight: 700; color: #ffd166;
  }
  .diag-actions { display: flex; gap: 6px; }
  .diag-body {
    margin: 0; width: 100%; min-height: 150px; max-height: 40vh; box-sizing: border-box;
    resize: none; border: 1px solid rgba(110, 145, 205, 0.22); border-radius: 6px;
    background: rgba(6, 10, 18, 0.72); padding: 7px 8px;
    overflow: auto; -webkit-overflow-scrolling: touch; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, Consolas, monospace; font-size: 10.5px; line-height: 1.4;
    color: #d6e4fb; user-select: text; -webkit-user-select: text;
  }
  .overlay {
    position: fixed; inset: 0; background: rgba(9, 13, 21, 0.90);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    z-index: 30; text-align: center; padding: 24px;
  }
  .overlay.hidden { display: none; }
  .spinner {
    width: 36px; height: 36px; border: 3px solid rgba(76, 194, 255, 0.25);
    border-top-color: #4cc2ff; border-radius: 50%; animation: spin 0.9s linear infinite;
    margin-bottom: 14px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (max-width: 768px) {
    .hud-top {
      top: 8px; left: 8px; right: 8px;
      flex-direction: column; align-items: stretch; gap: 6px;
    }
    .hud-left, .controls { max-width: 100%; }
    .controls { justify-content: flex-start; gap: 4px; }
    .pill { padding: 6px 9px; font-size: 11px; }
    .title-main { font-size: 12.5px; }
    .stats-grid { grid-template-columns: repeat(2, auto); gap: 2px 12px; font-size: 10.5px; }
    .hud-extra { font-size: 9.5px; padding: 6px 8px; }
    button.ctrl { padding: 4px 7px; font-size: 10.5px; }
    .lang-btn { padding: 4px 7px; font-size: 10.5px; }
    .hud-bottom { bottom: 8px; left: 8px; right: 8px; }
    #helpText { font-size: 10.5px !important; }
  }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div class="hud-top">
  <div class="hud-left">
    <div class="pill">
      <div class="title-main" id="snippetTitle">Loading…</div>
      <div class="stats-grid">
        <span>FPS: <b class="val" id="sFps">--</b></span>
        <span>Step: <b class="val" id="sStepMs">--</b></span>
        <span>Pipelines: <b class="val" id="sPipes">--</b></span>
        <span>Dispatches: <b class="val" id="sDisp">--</b></span>
        <span>Subgroups: <b class="val" id="sSg">--</b></span>
        <span>Submits/f: <b class="val" id="sSub">--</b></span>
        <span>Objs/Pts: <b class="val" id="sGeo">--</b></span>
        <span class="err-toggle" id="errStatToggle" title="Toggle WebGPU diagnostics">Errors: <b class="val" id="sErr">0</b></span>
      </div>
    </div>
    <pre class="pill hud-extra hidden" id="hudExtra"></pre>
  </div>
  <div class="pill controls" id="ctrlBar">
    <div class="lang-switch" role="group" aria-label="Language">
      <button class="lang-btn" id="btnLangEn" type="button">EN</button>
      <button class="lang-btn" id="btnLangZh" type="button">中文</button>
    </div>
    <button class="ctrl" id="btnPause">Pause</button>
    <button class="ctrl" id="btnStep">Step</button>
    <button class="ctrl" id="btnWire">Wireframe</button>
    <button class="ctrl" id="btnResetCam">Reset Cam</button>
    <button class="ctrl" id="btnReload">Reload</button>
  </div>
</div>

<div class="hud-bottom">
  <div class="pill" style="font-size:11.5px; color:#9db0ce;" id="helpText">
    <span id="helpLead">Controls: LMB drag rotate · RMB/MMB pan · Wheel zoom · WASD/QE fly · Adapter: </span><b id="sAdapter" style="color:#4cc2ff">-</b><span id="helpModeSep"> · Mode: </span><b id="sMode" style="color:#7ae5b0">-</b>
  </div>
</div>

<div class="diag-panel hidden" id="diagPanel">
  <div class="diag-head">
    <span>WebGPU Diagnostics</span>
    <div class="diag-actions">
      <button class="ctrl" id="btnCopyDiag" type="button">Copy</button>
      <button class="ctrl" id="btnCloseDiag" type="button">Close</button>
    </div>
  </div>
  <textarea class="diag-body" id="diagBody" readonly spellcheck="false" rows="10"></textarea>
</div>

<div class="overlay" id="overlay">
  <div class="spinner" id="spinner"></div>
  <div style="font-size:15px; font-weight:650; margin-bottom:6px;" id="ovTitle">Initializing WebGPU &amp; WebAssembly…</div>
  <div style="font-size:12.5px; color:#95a6c4; max-width:520px;" id="ovSub">Prewarming WGSL compute pipelines and loading physics scene…</div>
</div>

<script>
const SNIPPETS = __SNIPPETS_JSON__;
const qs = new URLSearchParams(location.search);
const snippetId = qs.get('snippet') || 'hellogrb';
const isFileProto = location.protocol === 'file:';
const rawAssetBase = (qs.get('cdn') || qs.get('assetBase') || globalThis.__PX_ASSET_BASE__ || '').trim();
const assetBase = rawAssetBase ? (rawAssetBase.endsWith('/') ? rawAssetBase : rawAssetBase + '/') : '';
const forceRawAssets = qs.get('mode') === 'raw' && !isFileProto;
const bustUrl = (url) => isFileProto ? url : (url + (url.includes('?') ? '&' : '?') + 'v=__BUILD_STAMP__');
const autorunFrames = parseInt(qs.get('autorun') || '0', 10) || 0;
const canPostTelemetry = autorunFrames > 0 && !isFileProto;
const diagPanelEl = document.getElementById('diagPanel');
const diagBodyEl = document.getElementById('diagBody');
const errStatToggleEl = document.getElementById('errStatToggle');
const btnCopyDiagEl = document.getElementById('btnCopyDiag');
const btnCloseDiagEl = document.getElementById('btnCloseDiag');
const diagState = { header: '', lines: [], seen: new Set(), userClosed: false };
function formatDiagLine(raw) {
  let s = String(raw || '').trim();
  if (!s) return '';
  if (s.startsWith('[PX_ERR] [PXG_WEBGPU]')) s = s.slice(9);
  const gmIdx = s.indexOf('generated metal:');
  if (gmIdx >= 0) {
    globalThis.__pxLastRawGpuError = s;
    const head = s.slice(0, gmIdx).trim();
    let rest = s.slice(gmIdx + 'generated metal:'.length).replace(/^\\r?\\n/, '');
    let wgslPart = '';
    const wgslIdx = rest.indexOf(' | WGSL:');
    if (wgslIdx >= 0) {
      wgslPart = rest.slice(wgslIdx + 3).trim();
      rest = rest.slice(0, wgslIdx);
    }
    const lines = rest.split(/\\r?\\n/);
    const hardErrRe = /:\\d+:\\d+:\\s*(?:fatal\\s+)?error:|\\bfatal error:|\\bMTLCompiler|\\bCompiler encountered/i;
    const noteRe = /:\\d+:\\d+:\\s*note:/i;
    const warnRe = /:\\d+:\\d+:\\s*warning:/i;
    const hardLines = [];
    const warnLines = [];
    const ctxNums = [];
    const recordLineNo = (ln) => {
      const lm = ln.match(/(?:program_source)?:(\\d+):\\d+:/);
      if (lm) {
        const n = parseInt(lm[1], 10);
        if (n > 0 && n <= lines.length && ctxNums.indexOf(n) < 0 && ctxNums.length < 3) ctxNums.push(n);
      }
    };
    let inHardNote = false;
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (hardErrRe.test(ln)) {
        hardLines.push(ln.trim());
        recordLineNo(ln);
        inHardNote = true;
      } else if (inHardNote && noteRe.test(ln)) {
        hardLines.push(ln.trim());
        recordLineNo(ln);
      } else {
        inHardNote = false;
        if (warnRe.test(ln) && warnLines.length < 6) warnLines.push(ln.trim());
      }
    }
    const errLines = hardLines.length > 0 ? hardLines : warnLines;
    const out = [head + ' [mslLines=' + lines.length + ', chars=' + rest.length + ']'];
    if (errLines.length > 0) {
      for (const el of errLines.slice(0, 14)) out.push('  ' + el);
      for (const lnNo of ctxNums) {
        out.push('  --- MSL around line ' + lnNo + ' ---');
        const lo = Math.max(1, lnNo - 2), hi = Math.min(lines.length, lnNo + 2);
        for (let k = lo; k <= hi; k++) out.push('  ' + k + ': ' + lines[k - 1]);
      }
    } else {
      const ctxRe = /atomic_compare_exchange|atomic_exchange|const\\s+device|device\\s+const|atan2/i;
      const singleRe = /threadgroup_barrier|workgroupUniformLoad|atomic_uint|atomic</i;
      const picked = new Set();
      for (let i = 0; i < lines.length && picked.size < 18; i++) {
        if (ctxRe.test(lines[i])) {
          for (let k = Math.max(0, i - 2); k <= Math.min(lines.length - 1, i + 1) && picked.size < 18; k++) {
            picked.add(k);
          }
        } else if (singleRe.test(lines[i]) && picked.size < 14) {
          picked.add(i);
        }
      }
      if (picked.size > 0) {
        out.push('  --- Key MSL lines ---');
        const sorted = Array.from(picked).sort((a, b) => a - b);
        for (const idx of sorted) out.push('  L' + (idx + 1) + ': ' + lines[idx].trim().slice(0, 140));
      }
      const tail = lines.filter((x) => x.trim().length > 0).slice(-8);
      if (tail.length > 0) {
        out.push('  --- MSL tail ---');
        for (const tl of tail) out.push('  ' + tl.trim().slice(0, 140));
      }
    }
    if (wgslPart) out.push('  ' + wgslPart.slice(0, 300));
    return out.join('\\n');
  }
  if (s.length > 600) return s.slice(0, 300) + ' ... ' + s.slice(-260);
  return s;
}
function renderDiag() {
  if (!diagBodyEl) return;
  diagBodyEl.value = (diagState.header ? diagState.header + '\\n' : '') + diagState.lines.join('\\n');
}
function pushDiag(line, autoOpen = false) {
  const s = formatDiagLine(line);
  if (!s) return;
  if (!diagState.seen.has(s)) {
    diagState.seen.add(s);
    diagState.lines.push(s);
    if (diagState.lines.length > 30) diagState.lines.shift();
  }
  renderDiag();
  if (autoOpen && !diagState.userClosed && diagPanelEl && autorunFrames === 0) {
    diagPanelEl.classList.remove('hidden');
  }
}
if (errStatToggleEl && diagPanelEl) {
  errStatToggleEl.addEventListener('click', () => {
    diagState.userClosed = !diagPanelEl.classList.contains('hidden');
    diagPanelEl.classList.toggle('hidden');
    renderDiag();
  });
}
if (btnCloseDiagEl && diagPanelEl) {
  btnCloseDiagEl.addEventListener('click', () => {
    diagState.userClosed = true;
    diagPanelEl.classList.add('hidden');
  });
}
if (btnCopyDiagEl) {
  let copyTimer = 0;
  const flashCopyLabel = (label) => {
    btnCopyDiagEl.textContent = label;
    if (copyTimer) clearTimeout(copyTimer);
    copyTimer = setTimeout(() => { btnCopyDiagEl.textContent = 'Copy'; }, 1800);
  };
  btnCopyDiagEl.addEventListener('click', () => {
    const txt = diagBodyEl ? diagBodyEl.value : '';
    let copied = false;
    try {
      if (diagBodyEl) {
        diagBodyEl.focus();
        diagBodyEl.select();
        diagBodyEl.setSelectionRange(0, txt.length);
        copied = !!(document.execCommand && document.execCommand('copy'));
      }
    } catch (_e) { copied = false; }
    if (copied) {
      flashCopyLabel('Copied ✓');
      return;
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(
        () => flashCopyLabel('Copied ✓'),
        () => flashCopyLabel('Selected')
      );
    } else {
      flashCopyLabel('Selected');
    }
  });
}
if (qs.get('diag') === '1' && diagPanelEl) diagPanelEl.classList.remove('hidden');
{
  const _origErr = console.error.bind(console);
  console.error = (...args) => {
    _origErr(...args);
    const joined = args.map(String).join(' ');
    const isGpuErr = joined.includes('[AVBD_WEBGPU_ERROR]') || joined.includes('[PXG_WEBGPU_INIT_FAIL]') || joined.includes('[AVBD_WEBGPU_DEVICE_LOST]');
    if (isGpuErr || joined.includes('[PX_ERR]')) {
      pushDiag(joined, isGpuErr);
    }
    if (canPostTelemetry) {
      fetch('/log', { method: 'POST', body: '[CONSOLE_ERR] ' + joined }).catch(() => {});
    }
  };
}
const wantScreenshot = qs.get('screenshot') === '1';
const snippetCfg = SNIPPETS.find((s) => s.id === snippetId) || SNIPPETS[0];

const I18N = {
  en: {
    htmlLang: 'en',
    pause: 'Pause',
    resume: 'Resume',
    step: 'Step',
    wire: 'Wireframe',
    resetCam: 'Reset Cam',
    reload: 'Reload',
    helpLead: 'Controls: LMB drag rotate · RMB/MMB pan · Wheel zoom · WASD/QE fly · Adapter: ',
    helpModeSep: ' · Mode: ',
    avbdSheetTitle: 'DeformableSurface · AVBD + OGC (Experimental)',
    avbdSheetBtn: 'AVBD (Exp.)',
    xpbdSheetBtn: 'XPBD / TGS',
    avbdPbfTitle: 'PBF · GPU Particle Fluid & Foam (AVBD)',
    avbdPbfBtn: 'AVBD Fluid',
    tgsPbfBtn: 'PBD / TGS Fluid',
    clothOgc: 'O · Self-Collision: OGC',
    clothNative: 'O · Self-Collision: Native XPBD',
    modeCdnRaw: 'CDN (raw)',
    modeStaticRaw: 'Static (raw)',
    modeFileCdn: 'Local + CDN (file://)',
    modeFileLocal: 'Local Offline (file://)',
    modeCdnGz: 'CDN (gzip-js)',
    modeStaticGz: 'Static (gzip-js)',
    ovInitTitle: 'Initializing WebGPU & WebAssembly…',
    ovInitSub: 'Prewarming WGSL compute pipelines and loading physics scene…',
    ovNoGpuTitle: 'WebGPU Not Enabled',
    ovNoGpuSub: 'Please open this page in Chrome / Edge 113+, Safari 26+ (iOS/macOS), or Firefox with WebGPU enabled.',
    ovLoadBundles: (w, d) => 'Loading compressed asset bundles (' + w + '.js + ' + d + '.js)…',
    ovDecompress: 'Decompressing WebAssembly and WGSL shader bundles in browser…',
    ovPrewarm: (n, id) => 'Parallel-prewarming ' + n + ' WGSL pipelines and initializing ' + id + '…',
    ovNoPrewarm: (id) => 'Initializing ' + id + ' (unprewarmed shaders will compile on first use)…',
    ovAbortTitle: 'WASM Runtime Aborted',
    ovLoadErrTitle: 'Load Failed',
    ovLoadErrSub: (src) => 'Could not find ' + src + '. Please verify static asset paths.',
    ovInitErrTitle: 'Initialization Error',
    errNoAdapter: 'Failed to acquire WebGPU GPUAdapter',
    errNoDecomp: 'Browser lacks DecompressionStream(gzip); please use Chrome / Edge 113+',
    errBundleMissing: 'Compressed asset bundle content missing',
    errFileBundle: (w, d, msg) => 'Local file:// mode requires ' + w + '.js and ' + d + '.js: ' + msg,
    errScriptLoad: (u) => 'Failed to load script: ' + u,
  },
  zh: {
    htmlLang: 'zh-CN',
    pause: '暂停',
    resume: '继续',
    step: '单步',
    wire: '线框',
    resetCam: '重置视角',
    reload: '重载场景',
    helpLead: '操作：左键拖拽旋转视角 · 右键/中键拖拽平移 · 滚轮缩放 · WASD/QE 飞行 · 适配器：',
    helpModeSep: ' · 模式：',
    avbdSheetTitle: 'DeformableSurface · AVBD + OGC（实验）',
    avbdSheetBtn: 'AVBD（实验）',
    xpbdSheetBtn: 'XPBD / TGS',
    avbdPbfTitle: 'PBF · GPU 粒子流体与泡沫（AVBD）',
    avbdPbfBtn: '切换 AVBD 流体',
    tgsPbfBtn: '切换 TGS 流体',
    clothOgc: 'O · 自碰撞: OGC',
    clothNative: 'O · 自碰撞: 原生 XPBD',
    modeCdnRaw: 'CDN (raw)',
    modeStaticRaw: '静态托管 (raw)',
    modeFileCdn: '本地+CDN (file://)',
    modeFileLocal: '本地离线 (file://)',
    modeCdnGz: 'CDN (gzip-js)',
    modeStaticGz: '静态网页 (gzip-js)',
    ovInitTitle: '正在初始化 WebGPU & WebAssembly…',
    ovInitSub: '正在预热 WGSL Compute 管线并加载物理场景，请稍候',
    ovNoGpuTitle: '浏览器未启用 WebGPU',
    ovNoGpuSub: '请使用支持 WebGPU 的 Chrome / Edge 113+、Safari 26+（iOS / macOS）或 Firefox 打开本页面。',
    ovLoadBundles: (w, d) => '正在加载压缩资源包（' + w + '.js + ' + d + '.js）…',
    ovDecompress: '正在浏览器端解压 WebAssembly 与 WGSL 着色器包…',
    ovPrewarm: (n, id) => '正在并行预热 ' + n + ' 条 WGSL 管线并初始化 ' + id + '…',
    ovNoPrewarm: (id) => '正在初始化 ' + id + '（首次未预热着色器会在运行初期延迟编译）…',
    ovAbortTitle: 'WASM 运行中止',
    ovLoadErrTitle: '加载失败',
    ovLoadErrSub: (src) => '找不到 ' + src + '，请确认静态资源路径是否完整。',
    ovInitErrTitle: '初始化错误',
    errNoAdapter: '未能获取 WebGPU GPUAdapter',
    errNoDecomp: '当前浏览器不支持 DecompressionStream(gzip)，请使用 Chrome / Edge 113+',
    errBundleMissing: '压缩资源包内容缺失',
    errFileBundle: (w, d, msg) => '本地 file:// 双击模式需要 ' + w + '.js 与 ' + d + '.js：' + msg,
    errScriptLoad: (u) => '无法加载脚本: ' + u,
  },
};

function normalizeLang(v) {
  if (!v) return null;
  const s = String(v).trim().toLowerCase();
  if (s.startsWith('zh')) return 'zh';
  if (s.startsWith('en')) return 'en';
  return null;
}

function detectInitialLang() {
  const fromQuery = normalizeLang(qs.get('lang'));
  if (fromQuery) return fromQuery;
  try {
    const saved = normalizeLang(localStorage.getItem('pxWebGpuLang'));
    if (saved) return saved;
  } catch (_e) {}
  const navLang = (Array.isArray(navigator.languages) && navigator.languages.length > 0)
    ? navigator.languages[0]
    : (navigator.language || '');
  return normalizeLang(navLang) === 'zh' ? 'zh' : 'en';
}

let currentLang = detectInitialLang();
const tr = () => I18N[currentLang] || I18N.en;
function pickText(obj, field) {
  return (currentLang === 'zh' && obj[field + '_zh']) ? obj[field + '_zh'] : obj[field];
}

const ov = document.getElementById('overlay');
const ovTitle = document.getElementById('ovTitle');
const ovSub = document.getElementById('ovSub');
const spinnerEl = document.getElementById('spinner');
const btnLangEn = document.getElementById('btnLangEn');
const btnLangZh = document.getElementById('btnLangZh');
const helpLeadEl = document.getElementById('helpLead');
const helpModeSepEl = document.getElementById('helpModeSep');
const sheetDemo = snippetId === 'deformable_surface';
const avbdSheet = sheetDemo && qs.get('solver') === 'avbd';
const pbfDemo = snippetId === 'pbf';
const avbdPbf = pbfDemo && qs.get('solver') === 'avbd';

const ctrlBar = document.getElementById('ctrlBar');
const pendingKeys = [];
const actionButtons = {};
const actionMeta = {};
let sheetToggleBtn = null;
let pbfToggleBtn = null;
let clothSelfCollisionMode = 'OGC';
let loadModeKey = null;
let overlayState = { kind: 'init' };

if (sheetDemo) {
  sheetToggleBtn = document.createElement('button');
  sheetToggleBtn.className = 'ctrl';
  sheetToggleBtn.addEventListener('click', () => {
    const target = new URL(location.href);
    target.searchParams.set('lang', currentLang);
    if (avbdSheet) target.searchParams.delete('solver');
    else target.searchParams.set('solver', 'avbd');
    target.searchParams.delete('selfCollision');
    location.assign(target.href);
  });
  ctrlBar.appendChild(sheetToggleBtn);
}
if (pbfDemo) {
  pbfToggleBtn = document.createElement('button');
  pbfToggleBtn.className = 'ctrl';
  if (avbdPbf) pbfToggleBtn.classList.add('active');
  pbfToggleBtn.addEventListener('click', () => {
    const target = new URL(location.href);
    target.searchParams.set('lang', currentLang);
    if (avbdPbf) target.searchParams.delete('solver');
    else target.searchParams.set('solver', 'avbd');
    location.assign(target.href);
  });
  ctrlBar.appendChild(pbfToggleBtn);
}
for (const act of (snippetCfg.actions || [])) {
  if (avbdSheet && act.key === 'O') continue;
  const b = document.createElement('button');
  b.className = 'ctrl';
  if (snippetId === 'deformable_surface' && act.key === 'O') {
    b.classList.add('active');
  }
  b.addEventListener('click', () => {
    pendingKeys.push(act.key.charCodeAt(0));
  });
  actionButtons[act.key] = b;
  actionMeta[act.key] = act;
  ctrlBar.appendChild(b);
}
if (sheetDemo && !avbdSheet && qs.get('selfCollision') === 'native') {
  pendingKeys.push('O'.charCodeAt(0));
}

let paused = false;
let stepOnce = false;
let showWire = false;
let wantQuit = false;

const btnPause = document.getElementById('btnPause');
const btnStep = document.getElementById('btnStep');
const btnWire = document.getElementById('btnWire');
const btnResetCam = document.getElementById('btnResetCam');
const btnReload = document.getElementById('btnReload');

function updateOverlayText() {
  const t = tr();
  const st = overlayState;
  if (st.kind === 'init') {
    ovTitle.textContent = t.ovInitTitle;
    ovSub.textContent = t.ovInitSub;
  } else if (st.kind === 'loadBundles') {
    ovTitle.textContent = t.ovInitTitle;
    ovSub.textContent = t.ovLoadBundles(st.w, st.d);
  } else if (st.kind === 'decompress') {
    ovTitle.textContent = t.ovInitTitle;
    ovSub.textContent = t.ovDecompress;
  } else if (st.kind === 'prewarm') {
    ovTitle.textContent = t.ovInitTitle;
    ovSub.textContent = st.n > 0 ? t.ovPrewarm(st.n, st.id) : t.ovNoPrewarm(st.id);
  } else if (st.kind === 'noGpu') {
    ovTitle.textContent = t.ovNoGpuTitle;
    ovSub.textContent = t.ovNoGpuSub;
  } else if (st.kind === 'abort') {
    ovTitle.textContent = t.ovAbortTitle;
    ovSub.textContent = st.msg;
  } else if (st.kind === 'loadErr') {
    ovTitle.textContent = t.ovLoadErrTitle;
    ovSub.textContent = t.ovLoadErrSub(st.src);
  } else if (st.kind === 'initErr') {
    ovTitle.textContent = t.ovInitErrTitle;
    ovSub.textContent = st.msg;
  }
}

function renderViewerLanguage() {
  const t = tr();
  document.documentElement.lang = t.htmlLang;
  const titleText = avbdSheet ? t.avbdSheetTitle : (avbdPbf ? t.avbdPbfTitle : pickText(snippetCfg, 'title'));
  document.getElementById('snippetTitle').textContent = titleText;
  document.title = titleText;
  btnLangEn.classList.toggle('active', currentLang === 'en');
  btnLangZh.classList.toggle('active', currentLang === 'zh');
  btnPause.textContent = paused ? t.resume : t.pause;
  btnStep.textContent = t.step;
  btnWire.textContent = t.wire;
  btnResetCam.textContent = t.resetCam;
  btnReload.textContent = t.reload;
  if (helpLeadEl) helpLeadEl.textContent = t.helpLead;
  if (helpModeSepEl) helpModeSepEl.textContent = t.helpModeSep;
  if (sheetToggleBtn) sheetToggleBtn.textContent = avbdSheet ? t.xpbdSheetBtn : t.avbdSheetBtn;
  if (pbfToggleBtn) pbfToggleBtn.textContent = avbdPbf ? t.tgsPbfBtn : t.avbdPbfBtn;
  for (const [k, b] of Object.entries(actionButtons)) {
    if (snippetId === 'deformable_surface' && k === 'O') {
      b.textContent = clothSelfCollisionMode === 'NATIVE' ? t.clothNative : t.clothOgc;
    } else if (snippetId === 'articulation_coupling' && k === 'F') {
      b.textContent = b.classList.contains('active') ? 'F·ForceAVBD: ON' : 'F·ForceAVBD: OFF';
    } else if (actionMeta[k]) {
      b.textContent = pickText(actionMeta[k], 'label');
    }
  }
  const modeEl = document.getElementById('sMode');
  if (modeEl && loadModeKey && t[loadModeKey]) {
    modeEl.textContent = t[loadModeKey];
  }
  updateOverlayText();
}

function setViewerLanguage(lang, notifyParent = true) {
  const norm = normalizeLang(lang) || 'en';
  currentLang = norm;
  try { localStorage.setItem('pxWebGpuLang', currentLang); } catch (_e) {}
  try {
    if (!isFileProto && history.replaceState) {
      const nextUrl = new URL(location.href);
      nextUrl.searchParams.set('lang', currentLang);
      history.replaceState(null, '', nextUrl.pathname + nextUrl.search);
    }
  } catch (_e) {}
  renderViewerLanguage();
  if (notifyParent && window.parent && window.parent !== window) {
    try { window.parent.postMessage({ type: 'pxSetLang', lang: currentLang }, '*'); } catch (_e) {}
  }
}

btnLangEn.addEventListener('click', () => setViewerLanguage('en', true));
btnLangZh.addEventListener('click', () => setViewerLanguage('zh', true));
window.addEventListener('message', (ev) => {
  if (ev && ev.data && ev.data.type === 'pxSetLang') {
    const norm = normalizeLang(ev.data.lang);
    if (norm && norm !== currentLang) setViewerLanguage(norm, false);
  }
});

renderViewerLanguage();

btnPause.addEventListener('click', () => {
  paused = !paused;
  btnPause.textContent = paused ? tr().resume : tr().pause;
  btnPause.classList.toggle('active', paused);
});
btnStep.addEventListener('click', () => {
  paused = true;
  btnPause.textContent = tr().resume;
  btnPause.classList.add('active');
  stepOnce = true;
});
btnWire.addEventListener('click', () => {
  showWire = !showWire;
  btnWire.classList.toggle('active', showWire);
});
btnReload.addEventListener('click', () => location.reload());

// ---- Math Helpers (column-major 4x4) ----
function normalize3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}
function cross3(a, b) {
  return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
}
function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = (2 * far * near) * nf;
  return out;
}
function mat4LookAt(eye, center, up) {
  const z = normalize3([eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]]);
  let x = cross3(up, z);
  if (Math.hypot(x[0], x[1], x[2]) < 1e-5) x = [1, 0, 0];
  x = normalize3(x);
  const y = cross3(z, x);
  const out = new Float32Array(16);
  out[0] = x[0]; out[4] = x[1]; out[8]  = x[2]; out[12] = -dot3(x, eye);
  out[1] = y[0]; out[5] = y[1]; out[9]  = y[2]; out[13] = -dot3(y, eye);
  out[2] = z[0]; out[6] = z[1]; out[10] = z[2]; out[14] = -dot3(z, eye);
  out[15] = 1;
  return out;
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; ++c) {
    const b0 = b[c*4+0], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
    o[c*4+0] = a[0]*b0 + a[4]*b1 + a[8]*b2 + a[12]*b3;
    o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2 + a[13]*b3;
    o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
    o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
  }
  return o;
}

// ---- Geometry Builders ----
function createBoxMesh() {
  const faces = [
    [[ 1,0,0], [ 1,-1,-1],[ 1, 1,-1],[ 1, 1, 1],[ 1,-1, 1]],
    [[-1,0,0], [-1,-1, 1],[-1, 1, 1],[-1, 1,-1],[-1,-1,-1]],
    [[0, 1,0], [-1, 1,-1],[-1, 1, 1],[ 1, 1, 1],[ 1, 1,-1]],
    [[0,-1,0], [-1,-1, 1],[-1,-1,-1],[ 1,-1,-1],[ 1,-1, 1]],
    [[0,0, 1], [-1,-1, 1],[ 1,-1, 1],[ 1, 1, 1],[-1, 1, 1]],
    [[0,0,-1], [ 1,-1,-1],[-1,-1,-1],[-1, 1,-1],[ 1, 1,-1]],
  ];
  const v = [];
  for (const [n, a, b, c, d] of faces) {
    for (const p of [a, b, c, a, c, d]) v.push(p[0], p[1], p[2], n[0], n[1], n[2]);
  }
  return new Float32Array(v);
}

function createSphereMesh(segU = 18, segV = 12) {
  const v = [];
  const pt = (u, w) => {
    const phi = u * Math.PI * 2;
    const th = w * Math.PI;
    const x = Math.sin(th) * Math.cos(phi);
    const y = Math.cos(th);
    const z = Math.sin(th) * Math.sin(phi);
    return [x, y, z, x, y, z];
  };
  for (let j = 0; j < segV; ++j) {
    const v0 = j / segV, v1 = (j + 1) / segV;
    for (let i = 0; i < segU; ++i) {
      const u0 = i / segU, u1 = (i + 1) / segU;
      const p00 = pt(u0, v0), p10 = pt(u1, v0), p11 = pt(u1, v1), p01 = pt(u0, v1);
      v.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
    }
  }
  return new Float32Array(v);
}

function createCylinderXMesh(seg = 20) {
  const v = [];
  for (let i = 0; i < seg; ++i) {
    const a0 = (i / seg) * Math.PI * 2;
    const a1 = ((i + 1) / seg) * Math.PI * 2;
    const c0 = Math.cos(a0), s0 = Math.sin(a0);
    const c1 = Math.cos(a1), s1 = Math.sin(a1);
    const p00 = [-1, c0, s0, 0, c0, s0];
    const p10 = [ 1, c0, s0, 0, c0, s0];
    const p11 = [ 1, c1, s1, 0, c1, s1];
    const p01 = [-1, c1, s1, 0, c1, s1];
    v.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
  }
  return new Float32Array(v);
}

// ---- WebGL2 Renderer ----
const canvas = document.getElementById('glCanvas');
const gl = canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' });

function compileProg(vsSrc, fsSrc) {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(vs, vsSrc); gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(vs));
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(fs));
  const p = gl.createProgram();
  gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

const instProg = compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec4 iCol0;
layout(location=3) in vec4 iCol1;
layout(location=4) in vec4 iCol2;
layout(location=5) in vec4 iCol3;
layout(location=6) in vec3 iScale;
layout(location=7) in vec3 iColor;
uniform mat4 uVP;
uniform mat4 uShadowMat;
uniform float uShadowPass;
out vec3 vNorm;
out vec3 vColor;
out vec3 vWorldPos;
void main() {
  mat4 M = mat4(iCol0, iCol1, iCol2, iCol3);
  vec4 wp = M * vec4(aPos * iScale, 1.0);
  if (uShadowPass > 0.5) {
    wp = uShadowMat * wp;
    wp.y = 0.004;
    gl_Position = uVP * wp;
    vNorm = vec3(0.0, 1.0, 0.0);
    vColor = vec3(0.05, 0.07, 0.10);
    vWorldPos = wp.xyz;
    return;
  }
  vec3 scaledN = aNorm / max(iScale, vec3(1e-5));
  vNorm = normalize(mat3(M) * scaledN);
  vColor = iColor;
  vWorldPos = wp.xyz;
  gl_Position = uVP * wp;
}`, `#version 300 es
precision highp float;
in vec3 vNorm;
in vec3 vColor;
in vec3 vWorldPos;
uniform vec3 uEye;
uniform float uShadowPass;
uniform float uWirePass;
out vec4 oColor;
void main() {
  if (uWirePass > 0.5) { oColor = vec4(0.03, 0.04, 0.06, 0.75); return; }
  if (uShadowPass > 0.5) { oColor = vec4(0.03, 0.05, 0.08, 0.30); return; }
  vec3 N = normalize(vNorm);
  if (!gl_FrontFacing) N = -N;
  vec3 L1 = normalize(vec3(0.55, 0.85, 0.42));
  vec3 L2 = normalize(vec3(-0.45, 0.35, -0.60));
  vec3 V = normalize(uEye - vWorldPos);
  vec3 H = normalize(L1 + V);
  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0) * 0.25;
  float hemi = 0.32 + 0.16 * N.y;
  float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.20;
  vec3 col = vColor * (hemi + 0.72 * diff1 + diff2) + vec3(spec);
  float dist = length(vWorldPos - uEye);
  float fog = clamp(1.0 - exp(-dist * 0.0022), 0.0, 0.75);
  vec3 sky = vec3(0.07, 0.10, 0.16);
  oColor = vec4(mix(col, sky, fog), 1.0);
}`);

const groundProg = compileProg(`#version 300 es
layout(location=0) in vec2 aXZ;
uniform mat4 uVP;
out vec3 vWorldPos;
void main() {
  vec4 wp = vec4(aXZ.x * 600.0, 0.0, aXZ.y * 600.0, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = uVP * wp;
}`, `#version 300 es
precision highp float;
in vec3 vWorldPos;
uniform vec3 uEye;
out vec4 oColor;
void main() {
  vec2 p = vWorldPos.xz;
  vec2 cell = floor(p * 0.5);
  float chk = mod(cell.x + cell.y, 2.0);
  vec2 g = abs(fract(p - 0.5) - 0.5) / fwidth(p);
  float line = 1.0 - min(min(g.x, g.y), 1.0);
  vec3 base = mix(vec3(0.14, 0.17, 0.23), vec3(0.18, 0.22, 0.29), chk);
  vec3 col = mix(base, vec3(0.28, 0.35, 0.46), line * 0.45);
  float dist = length(vWorldPos - uEye);
  float fog = clamp(1.0 - exp(-dist * 0.0045), 0.0, 1.0);
  vec3 sky = vec3(0.07, 0.10, 0.16);
  oColor = vec4(mix(col, sky, fog), 1.0);
}`);

const dynProg = compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec3 aColor;
uniform mat4 uVP;
out vec3 vNorm;
out vec3 vColor;
out vec3 vWorldPos;
void main() {
  vNorm = aNorm;
  vColor = aColor;
  vWorldPos = aPos;
  gl_Position = uVP * vec4(aPos, 1.0);
}`, `#version 300 es
precision highp float;
in vec3 vNorm;
in vec3 vColor;
in vec3 vWorldPos;
uniform vec3 uEye;
out vec4 oColor;
void main() {
  vec3 N = normalize(vNorm);
  if (!gl_FrontFacing) N = -N;
  vec3 L1 = normalize(vec3(0.55, 0.85, 0.42));
  vec3 V = normalize(uEye - vWorldPos);
  vec3 H = normalize(L1 + V);
  float diff = max(dot(N, L1), 0.0);
  float hemi = 0.34 + 0.15 * N.y;
  float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.22;
  vec3 col = vColor * (hemi + 0.72 * diff) + vec3(spec);
  oColor = vec4(col, 1.0);
}`);

const ptProg = compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in float aRadius;
layout(location=2) in vec3 aColor;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointScale;
out vec3 vColor;
void main() {
  gl_Position = uProj * (uView * vec4(aPos, 1.0));
  gl_PointSize = max(1.5, aRadius * 40.0 * uPointScale);
  vColor = aColor;
}`, `#version 300 es
precision highp float;
in vec3 vColor;
out vec4 oColor;
void main() { oColor = vec4(vColor, 1.0); }`);

const ptBatchProg = compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uVP;
uniform float uPointSize;
void main() {
  gl_Position = uVP * vec4(aPos, 1.0);
  gl_PointSize = uPointSize;
}`, `#version 300 es
precision highp float;
uniform vec3 uColor;
out vec4 oColor;
void main() { oColor = vec4(uColor, 1.0); }`);

const lineProg = compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uVP;
out vec3 vColor;
void main() { vColor = aColor; gl_Position = uVP * vec4(aPos, 1.0); }`,
`#version 300 es
precision highp float;
in vec3 vColor;
out vec4 oColor;
void main() { oColor = vec4(vColor, 1.0); }`);

const shadowMat = new Float32Array([
  1,0,0,0,  -0.55/0.85,0,-0.42/0.85,0,  0,0,1,0,  0,0,0,1
]);

function makeInstancedVao(vertsF32) {
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ivbo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, vertsF32, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

  gl.bindBuffer(gl.ARRAY_BUFFER, ivbo);
  gl.bufferData(gl.ARRAY_BUFFER, 4096, gl.DYNAMIC_DRAW);
  const stride = 24 * 4;
  for (let k = 0; k < 4; ++k) {
    gl.enableVertexAttribArray(2 + k);
    gl.vertexAttribPointer(2 + k, 4, gl.FLOAT, false, stride, k * 16);
    gl.vertexAttribDivisor(2 + k, 1);
  }
  gl.enableVertexAttribArray(6);
  gl.vertexAttribPointer(6, 3, gl.FLOAT, false, stride, 64);
  gl.vertexAttribDivisor(6, 1);
  gl.enableVertexAttribArray(7);
  gl.vertexAttribPointer(7, 3, gl.FLOAT, false, stride, 76);
  gl.vertexAttribDivisor(7, 1);
  gl.bindVertexArray(null);
  return { vao, vbo, ivbo, vertCount: vertsF32.length / 6 };
}

const primMeshes = [
  makeInstancedVao(createBoxMesh()),
  makeInstancedVao(createSphereMesh()),
  makeInstancedVao(createCylinderXMesh()),
];
const staticMeshes = new Map();

const groundVao = gl.createVertexArray();
{
  const gb = gl.createBuffer();
  gl.bindVertexArray(groundVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
}

const dynVao = gl.createVertexArray();
const dynVbo = gl.createBuffer();
{
  gl.bindVertexArray(dynVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, dynVbo);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
  gl.bindVertexArray(null);
}

const dynIdxVao = gl.createVertexArray();
const dynIdxVbo = gl.createBuffer();
const dynIdxEbo = gl.createBuffer();
{
  gl.bindVertexArray(dynIdxVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, dynIdxVbo);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, dynIdxEbo);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
  gl.bindVertexArray(null);
}

const ptBatchGpu = [];
function getPtBatchGpu(idx, strideFloats) {
  let g = ptBatchGpu[idx];
  if (!g) {
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, strideFloats * 4, 0);
    gl.bindVertexArray(null);
    g = { vao, vbo, capBytes: 0, strideFloats };
    ptBatchGpu[idx] = g;
  } else if (g.strideFloats !== strideFloats) {
    gl.bindVertexArray(g.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, g.vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, strideFloats * 4, 0);
    gl.bindVertexArray(null);
    g.strideFloats = strideFloats;
  }
  return g;
}

const ptVao = gl.createVertexArray();
const ptVbo = gl.createBuffer();
{
  gl.bindVertexArray(ptVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, ptVbo);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 28, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 28, 16);
  gl.bindVertexArray(null);
}

const lineVao = gl.createVertexArray();
const lineVbo = gl.createBuffer();
{
  gl.bindVertexArray(lineVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, lineVbo);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  gl.bindVertexArray(null);
}

// ---- Camera & Input State ----
let initEye = [15, 12, 15], initDir = [-0.6, -0.3, -0.7];
const cam = {
  eye: [15, 12, 15],
  dir: normalize3([-0.6, -0.3, -0.7]),
  yaw: 0, pitch: 0,
  fov: 60, near: 1.0, far: 10000.0,
  changed: false,
};
const heldKeys = new Set();

function syncAnglesFromDir(d) {
  const dn = normalize3(d);
  cam.dir = dn;
  cam.pitch = Math.asin(Math.max(-0.99, Math.min(0.99, dn[1])));
  cam.yaw = Math.atan2(dn[0], dn[2]);
}
function updateDirFromAngles() {
  const cp = Math.cos(cam.pitch);
  cam.dir = normalize3([cp * Math.sin(cam.yaw), Math.sin(cam.pitch), cp * Math.cos(cam.yaw)]);
}

btnResetCam.addEventListener('click', () => {
  cam.eye = initEye.slice();
  syncAnglesFromDir(initDir);
  cam.changed = true;
});

let dragMode = 0; // 1 = rotate, 2 = pan
let lastMx = 0, lastMy = 0;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('mousedown', (e) => {
  dragMode = (e.button === 0 && !e.shiftKey) ? 1 : 2;
  lastMx = e.clientX; lastMy = e.clientY;
});
window.addEventListener('mouseup', () => { dragMode = 0; });
window.addEventListener('mousemove', (e) => {
  if (!dragMode) return;
  const dx = e.clientX - lastMx, dy = e.clientY - lastMy;
  lastMx = e.clientX; lastMy = e.clientY;
  if (dragMode === 1) {
    cam.yaw -= dx * 0.0055;
    cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch - dy * 0.0055));
    updateDirFromAngles();
  } else {
    const right = normalize3(cross3(cam.dir, [0, 1, 0]));
    const up = cross3(right, cam.dir);
    const panScale = 0.045;
    cam.eye[0] -= (right[0] * dx - up[0] * dy) * panScale;
    cam.eye[1] -= (right[1] * dx - up[1] * dy) * panScale;
    cam.eye[2] -= (right[2] * dx - up[2] * dy) * panScale;
  }
  cam.changed = true;
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const s = -Math.sign(e.deltaY) * Math.max(0.8, Math.hypot(...cam.eye) * 0.06);
  cam.eye[0] += cam.dir[0] * s;
  cam.eye[1] += cam.dir[1] * s;
  cam.eye[2] += cam.dir[2] * s;
  cam.changed = true;
}, { passive: false });

let touchMode = 0; // 1 = rotate, 2 = pinch/pan
let lastTx = 0, lastTy = 0, lastPinchDist = 0;
canvas.addEventListener('touchstart', (e) => {
  if (e.touches.length === 1) {
    touchMode = 1;
    lastTx = e.touches[0].clientX;
    lastTy = e.touches[0].clientY;
  } else if (e.touches.length >= 2) {
    touchMode = 2;
    const t0 = e.touches[0], t1 = e.touches[1];
    lastTx = 0.5 * (t0.clientX + t1.clientX);
    lastTy = 0.5 * (t0.clientY + t1.clientY);
    lastPinchDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
  }
}, { passive: false });
canvas.addEventListener('touchmove', (e) => {
  if (!touchMode) return;
  e.preventDefault();
  if (touchMode === 1 && e.touches.length === 1) {
    const dx = e.touches[0].clientX - lastTx;
    const dy = e.touches[0].clientY - lastTy;
    lastTx = e.touches[0].clientX;
    lastTy = e.touches[0].clientY;
    cam.yaw -= dx * 0.0065;
    cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch - dy * 0.0065));
    updateDirFromAngles();
    cam.changed = true;
  } else if (e.touches.length >= 2) {
    const t0 = e.touches[0], t1 = e.touches[1];
    const mx = 0.5 * (t0.clientX + t1.clientX);
    const my = 0.5 * (t0.clientY + t1.clientY);
    const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    if (touchMode === 2) {
      const dx = mx - lastTx, dy = my - lastTy;
      const right = normalize3(cross3(cam.dir, [0, 1, 0]));
      const up = cross3(right, cam.dir);
      const panScale = 0.045;
      cam.eye[0] -= (right[0] * dx - up[0] * dy) * panScale;
      cam.eye[1] -= (right[1] * dx - up[1] * dy) * panScale;
      cam.eye[2] -= (right[2] * dx - up[2] * dy) * panScale;
      const dd = dist - lastPinchDist;
      const zoomScale = Math.max(0.03, Math.hypot(...cam.eye) * 0.003);
      cam.eye[0] += cam.dir[0] * dd * zoomScale;
      cam.eye[1] += cam.dir[1] * dd * zoomScale;
      cam.eye[2] += cam.dir[2] * dd * zoomScale;
      cam.changed = true;
    }
    touchMode = 2;
    lastTx = mx; lastTy = my; lastPinchDist = dist;
  }
}, { passive: false });
canvas.addEventListener('touchend', (e) => {
  if (e.touches.length === 0) touchMode = 0;
  else if (e.touches.length === 1) {
    touchMode = 1;
    lastTx = e.touches[0].clientX;
    lastTy = e.touches[0].clientY;
  }
});
canvas.addEventListener('touchcancel', () => { touchMode = 0; });

window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
  const ch = e.key.toUpperCase();
  if (avbdSheet && ch === 'O') return;
  if (['W','A','S','D','Q','E'].includes(ch)) { heldKeys.add(ch); return; }
  if (e.key === ' ') { e.preventDefault(); pendingKeys.push(32); return; }
  if (e.key.length === 1) pendingKeys.push(e.key.charCodeAt(0));
});
window.addEventListener('keyup', (e) => heldKeys.delete(e.key.toUpperCase()));

function applyFlyCamera(dtSec) {
  if (heldKeys.size === 0) return;
  const spd = 22.0 * dtSec;
  const fwd = cam.dir;
  const right = normalize3(cross3(fwd, [0, 1, 0]));
  if (heldKeys.has('W')) { cam.eye[0]+=fwd[0]*spd; cam.eye[1]+=fwd[1]*spd; cam.eye[2]+=fwd[2]*spd; cam.changed = true; }
  if (heldKeys.has('S')) { cam.eye[0]-=fwd[0]*spd; cam.eye[1]-=fwd[1]*spd; cam.eye[2]-=fwd[2]*spd; cam.changed = true; }
  if (heldKeys.has('D')) { cam.eye[0]+=right[0]*spd; cam.eye[1]+=right[1]*spd; cam.eye[2]+=right[2]*spd; cam.changed = true; }
  if (heldKeys.has('A')) { cam.eye[0]-=right[0]*spd; cam.eye[1]-=right[1]*spd; cam.eye[2]-=right[2]*spd; cam.changed = true; }
  if (heldKeys.has('E')) { cam.eye[1]+=spd; cam.changed = true; }
  if (heldKeys.has('Q')) { cam.eye[1]-=spd; cam.changed = true; }
}

// ---- Frame Data Store ----
const frameData = {
  primBuckets: [[], [], []],
  meshBuckets: new Map(),
  dynVerts: null, dynVertCount: 0, dynScratch: null,
  dynIdxVerts: null, dynIdxVertCount: 0, dynIdxVertScratch: null,
  dynTriIndices: null, dynTriIdxCount: 0, dynTriIdxScratch: null,
  ptVerts: null, ptCount: 0, ptScratch: null,
  ptBatches: [], ptBatchCount: 0,
  lineVerts: null, lineVertCount: 0, lineScratch: null,
  lastPrimCount: 0, lastMeshCount: 0,
};

let prevDispatches = 0, prevSubmissions = 0;
let fpsFrames = 0, fpsLastTime = performance.now(), curFps = 0;
let lastFrameTime = performance.now();
const stepTimes = [];
let autorunDone = false;

const hudExtraEl = document.getElementById('hudExtra');
const solverKeyMap = {
  GPU_AVBD: '1', CPU_AVBD: '2', GPU_TGS: '3', CPU_TGS: '4', GPU_PGS: '5', CPU_PGS: '6'
};
const camKeyMap = {
  'Overview (All 6 Bays)': '0',
  'Bay 1: RC Arm vs Tower + MC Curtain': 'U',
  'Bay 2: RC Arm + 5-Link MC Flail': 'I',
  'Bay 3: 40kg Load + RC Rig on MC Bridge': 'O',
  'Bay 4: MC Scissor Lift + Floating RC Bot': 'J',
  'Bay 5: Saturated RC Ram vs Wall + Block': 'K',
  'Bay 6: RC Sphere Arm + Deformable Cloth': 'L',
};
const articPresetKeyMap = {
  GPU_AVBD: '1',
  GPU_TGS_MC_TGS: '2',
  GPU_TGS_MC_AVBD: '3',
  GPU_PGS_MC_PGS: '4',
  GPU_PGS_MC_AVBD: '5',
};
const articCoordKeyMap = {
  'RC+MC': '7',
  'RC': '8',
  'MC': '9',
};
const articCamKeyMap = {
  'Overview (All 6 Joint Stations)': '0',
  'S1: Scissor Lift + Cargo (RC vs MC)': 'U',
  'S2: Revolute + Unwrapped Multi-Turn': 'I',
  'S3: Prismatic 2-Axis XY Gantry + 12kg': 'O',
  'S4: Spherical 3-Link Gimbal Chain': 'J',
  'S5: Fix Cantilever + 15kg Anvil': 'K',
  'S6: 4-Bar Loop + MC D6 + RC Mimic': 'L',
};

globalThis.__pxSnippetViewer = {
  configure: (title, eye, dir, nearClip, farClip, fov) => {
    initEye = eye.slice(); initDir = dir.slice();
    cam.eye = eye.slice();
    syncAnglesFromDir(dir);
    cam.near = nearClip; cam.far = farClip; cam.fov = fov;
    cam.changed = true;
  },
  setCameraPose: (eye, dir) => {
    cam.eye = eye.slice();
    syncAnglesFromDir(dir);
    cam.changed = false;
  },
  setHudText: (txt) => {
    if (!hudExtraEl) return;
    if (txt && txt.length > 0) {
      hudExtraEl.textContent = txt;
      hudExtraEl.classList.remove('hidden');
      if (snippetId === 'articulation_coupling') {
        const mSolver = txt.match(/SOLVER:\s*([A-Z0-9_]+)/);
        if (mSolver) {
          const activeKey = solverKeyMap[mSolver[1]];
          for (const k of ['1', '2', '3', '4', '5', '6']) {
            if (actionButtons[k]) actionButtons[k].classList.toggle('active', k === activeKey);
          }
        }
        const mForce = txt.match(/eFORCE_AVBD_SOLVER:\s*(ON|OFF)/);
        if (mForce && actionButtons['F']) {
          const isOn = mForce[1] === 'ON';
          actionButtons['F'].textContent = isOn ? 'F·ForceAVBD: ON' : 'F·ForceAVBD: OFF';
          actionButtons['F'].classList.toggle('active', isOn);
        }
        const mCam = txt.match(/Cam:\[[^\]]+\]\s*\(([^)]+)\)/);
        if (mCam) {
          const activeCam = camKeyMap[mCam[1]];
          for (const k of ['0', 'U', 'I', 'O', 'J', 'K', 'L']) {
            if (actionButtons[k]) actionButtons[k].classList.toggle('active', k === activeCam);
          }
        }
      } else if (snippetId === 'chainmail') {
        const mSolver = txt.match(/SOLVER:\s*(GPU_AVBD|CPU_AVBD)/);
        if (mSolver) {
          const activeKey = mSolver[1] === 'CPU_AVBD' ? '2' : '1';
          for (const k of ['1', '2']) {
            if (actionButtons[k]) actionButtons[k].classList.toggle('active', k === activeKey);
          }
        }
      } else if (snippetId === 'articulation_direct_gpu') {
        const mPreset = txt.match(/PRESET:\s*([A-Z0-9_]+)/);
        if (mPreset) {
          const activeKey = articPresetKeyMap[mPreset[1]];
          for (const k of ['1', '2', '3', '4', '5']) {
            if (actionButtons[k]) actionButtons[k].classList.toggle('active', k === activeKey);
          }
        }
        const mCoord = txt.match(/COORD:\s*(RC\+MC|RC|MC)/);
        if (mCoord) {
          const activeCoord = articCoordKeyMap[mCoord[1]];
          for (const k of ['7', '8', '9']) {
            if (actionButtons[k]) actionButtons[k].classList.toggle('active', k === activeCoord);
          }
        }
        const mCam = txt.match(/Cam:\[[^\]]+\]\s*\(([^)]+)\)/);
        if (mCam) {
          const activeCam = articCamKeyMap[mCam[1]];
          for (const k of ['0', 'U', 'I', 'O', 'J', 'K', 'L']) {
            if (actionButtons[k]) actionButtons[k].classList.toggle('active', k === activeCam);
          }
        }
      }
    } else {
      hudExtraEl.classList.add('hidden');
    }
  },
  registerStaticMesh: (meshId, vertsCopy, vertCount) => {
    staticMeshes.set(meshId, makeInstancedVao(vertsCopy));
  },
  resetPointBatches: () => {
    frameData.ptBatchCount = 0;
  },
  pushPointBatch: (subArr, count, strideFloats, r, g, b, scale) => {
    const idx = frameData.ptBatchCount++;
    const gpu = getPtBatchGpu(idx, strideFloats);
    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.vbo);
    const needBytes = subArr.byteLength;
    if (needBytes > gpu.capBytes) {
      gpu.capBytes = Math.max(needBytes, gpu.capBytes * 2);
      gl.bufferData(gl.ARRAY_BUFFER, gpu.capBytes, gl.DYNAMIC_DRAW);
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, subArr);
    let slot = frameData.ptBatches[idx];
    if (!slot) {
      slot = { idx: idx, count: 0, strideFloats: 4, r: 1, g: 1, b: 1, scale: 2, subArr: null };
      frameData.ptBatches[idx] = slot;
    }
    slot.count = count;
    slot.strideFloats = strideFloats;
    slot.r = r; slot.g = g; slot.b = b; slot.scale = scale;
    slot.subArr = subArr;
  },
  submitFrame: (primArr, primCount, meshArr, meshCount, dynArr, dynVertCount, dynIdxVertArr, dynIdxVertCount, dynTriIdxArr, dynTriIdxCount, ptArr, ptCount, lineArr, lineVertCount) => {
    frameData.lastPrimCount = primCount;
    frameData.lastMeshCount = meshCount;
    for (const b of frameData.primBuckets) b.length = 0;
    if (primArr && primCount > 0) {
      for (let i = 0; i < primCount; ++i) {
        const off = i * 24;
        const kind = primArr[off + 22] | 0;
        if (kind >= 0 && kind < 3) {
          const b = frameData.primBuckets[kind];
          for (let k = 0; k < 24; ++k) b.push(primArr[off + k]);
        }
      }
    }
    frameData.meshBuckets.clear();
    if (meshArr && meshCount > 0) {
      for (let i = 0; i < meshCount; ++i) {
        const off = i * 24;
        const mid = meshArr[off + 22] | 0;
        let b = frameData.meshBuckets.get(mid);
        if (!b) { b = []; frameData.meshBuckets.set(mid, b); }
        for (let k = 0; k < 24; ++k) b.push(meshArr[off + k]);
      }
    }
    const copyScratch = (arr, needCount, key) => {
      if (!arr || !needCount) return null;
      let buf = frameData[key];
      if (!buf || buf.length < arr.length) {
        buf = new Float32Array(arr.length);
        frameData[key] = buf;
      }
      buf.set(arr);
      return buf.subarray(0, arr.length);
    };
    const copyScratchU32 = (arr, needCount, key) => {
      if (!arr || !needCount) return null;
      let buf = frameData[key];
      if (!buf || buf.length < arr.length) {
        buf = new Uint32Array(arr.length);
        frameData[key] = buf;
      }
      buf.set(arr);
      return buf.subarray(0, arr.length);
    };
    frameData.dynVertCount = dynVertCount;
    frameData.dynVerts = copyScratch(dynArr, dynVertCount, 'dynScratch');
    frameData.dynIdxVertCount = dynIdxVertCount;
    frameData.dynIdxVerts = copyScratch(dynIdxVertArr, dynIdxVertCount, 'dynIdxVertScratch');
    frameData.dynTriIdxCount = dynTriIdxCount;
    frameData.dynTriIndices = copyScratchU32(dynTriIdxArr, dynTriIdxCount, 'dynTriIdxScratch');
    frameData.ptCount = ptCount;
    frameData.ptVerts = copyScratch(ptArr, ptCount, 'ptScratch');
    frameData.lineVertCount = lineVertCount;
    frameData.lineVerts = copyScratch(lineArr, lineVertCount, 'lineScratch');
  },
  pollInput: (maxKeys) => {
    const now = performance.now();
    const dtSec = Math.min(0.1, (now - lastFrameTime) * 0.001);
    lastFrameTime = now;
    applyFlyCamera(dtSec);
    const outKeys = pendingKeys.splice(0, maxKeys);
    const doStep = !paused || stepOnce;
    stepOnce = false;
    const w = canvas.clientWidth || 1280;
    const h = canvas.clientHeight || 720;
    return {
      eye: cam.eye, dir: cam.dir, camChanged: cam.changed,
      doStep, keys: outKeys, quit: wantQuit, width: w, height: h,
    };
  },
  drawFrame: (stepMs, frameIdx, stepped) => {
    cam.changed = false;
    if (ov && !ov.classList.contains('hidden')) ov.classList.add('hidden');
    if (stepped) {
      stepTimes.push(stepMs);
      fpsFrames++;
    }
    const now = performance.now();
    if (now - fpsLastTime >= 400) {
      curFps = Math.round((fpsFrames * 1000) / (now - fpsLastTime));
      fpsFrames = 0;
      fpsLastTime = now;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

    gl.viewport(0, 0, w, h);
    gl.clearColor(0.07, 0.10, 0.16, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const view = mat4LookAt(cam.eye, [cam.eye[0]+cam.dir[0], cam.eye[1]+cam.dir[1], cam.eye[2]+cam.dir[2]], [0, 1, 0]);
    const proj = mat4Perspective(cam.fov * Math.PI / 180, w / h, cam.near, cam.far);
    const vp = mat4Mul(proj, view);

    // 1. Ground checkerboard
    gl.useProgram(groundProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(groundProg, 'uVP'), false, vp);
    gl.uniform3fv(gl.getUniformLocation(groundProg, 'uEye'), cam.eye);
    gl.bindVertexArray(groundVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // 2. Instanced primitives & static meshes + planar shadow pass
    const drawBuckets = (shadowPass, wirePass) => {
      gl.useProgram(instProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(instProg, 'uVP'), false, vp);
      gl.uniformMatrix4fv(gl.getUniformLocation(instProg, 'uShadowMat'), false, shadowMat);
      gl.uniform3fv(gl.getUniformLocation(instProg, 'uEye'), cam.eye);
      gl.uniform1f(gl.getUniformLocation(instProg, 'uShadowPass'), shadowPass ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(instProg, 'uWirePass'), wirePass ? 1.0 : 0.0);
      for (let k = 0; k < 3; ++k) {
        const b = frameData.primBuckets[k];
        if (!b.length) continue;
        const m = primMeshes[k];
        gl.bindVertexArray(m.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, m.ivbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(b), gl.DYNAMIC_DRAW);
        gl.drawArraysInstanced(wirePass ? gl.LINE_STRIP : gl.TRIANGLES, 0, m.vertCount, b.length / 24);
      }
      for (const [mid, b] of frameData.meshBuckets.entries()) {
        if (!b.length) continue;
        const m = staticMeshes.get(mid);
        if (!m) continue;
        gl.bindVertexArray(m.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, m.ivbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(b), gl.DYNAMIC_DRAW);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, m.vertCount, b.length / 24);
      }
    };

    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    gl.depthMask(false);
    drawBuckets(true, false);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    drawBuckets(false, false);
    if (showWire) {
      gl.enable(gl.POLYGON_OFFSET_LINE || 0x2A02);
      drawBuckets(false, true);
    }

    // 3. Dynamic deformable meshes
    if (frameData.dynVerts && frameData.dynVertCount > 0) {
      gl.useProgram(dynProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(dynProg, 'uVP'), false, vp);
      gl.uniform3fv(gl.getUniformLocation(dynProg, 'uEye'), cam.eye);
      gl.bindVertexArray(dynVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, dynVbo);
      gl.bufferData(gl.ARRAY_BUFFER, frameData.dynVerts, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.TRIANGLES, 0, frameData.dynVertCount);
    }
    if (frameData.dynIdxVerts && frameData.dynIdxVertCount > 0 && frameData.dynTriIndices && frameData.dynTriIdxCount > 0) {
      gl.useProgram(dynProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(dynProg, 'uVP'), false, vp);
      gl.uniform3fv(gl.getUniformLocation(dynProg, 'uEye'), cam.eye);
      gl.bindVertexArray(dynIdxVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, dynIdxVbo);
      gl.bufferData(gl.ARRAY_BUFFER, frameData.dynIdxVerts, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, dynIdxEbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, frameData.dynTriIndices, gl.DYNAMIC_DRAW);
      gl.drawElements(showWire ? gl.LINES : gl.TRIANGLES, frameData.dynTriIdxCount, gl.UNSIGNED_INT, 0);
    }

    // 4. Particles (official flat unlit GL_POINTS)
    if (frameData.ptBatchCount > 0) {
      gl.useProgram(ptBatchProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(ptBatchProg, 'uVP'), false, vp);
      for (let bi = 0; bi < frameData.ptBatchCount; ++bi) {
        const b = frameData.ptBatches[bi];
        if (!b || b.count <= 0) continue;
        const gpu = ptBatchGpu[b.idx];
        if (!gpu) continue;
        gl.uniform1f(gl.getUniformLocation(ptBatchProg, 'uPointSize'), Math.max(1.0, b.scale * dpr));
        gl.uniform3f(gl.getUniformLocation(ptBatchProg, 'uColor'), b.r, b.g, b.b);
        gl.bindVertexArray(gpu.vao);
        gl.drawArrays(gl.POINTS, 0, b.count);
      }
    }
    if (frameData.ptVerts && frameData.ptCount > 0) {
      gl.useProgram(ptProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, 'uView'), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, 'uProj'), false, proj);
      gl.uniform1f(gl.getUniformLocation(ptProg, 'uPointScale'), dpr);
      gl.bindVertexArray(ptVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, ptVbo);
      gl.bufferData(gl.ARRAY_BUFFER, frameData.ptVerts, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.POINTS, 0, frameData.ptCount);
    }

    // 5. Debug lines
    if (frameData.lineVerts && frameData.lineVertCount > 0) {
      gl.useProgram(lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uVP'), false, vp);
      gl.bindVertexArray(lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineVbo);
      gl.bufferData(gl.ARRAY_BUFFER, frameData.lineVerts, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, frameData.lineVertCount);
    }
    gl.bindVertexArray(null);

    // HUD Update
    const gpuStats = globalThis.__pxWebGpu ? globalThis.__pxWebGpu.getStats() : null;
    document.getElementById('sFps').textContent = curFps ? String(curFps) : '--';
    if (stepped) {
      document.getElementById('sStepMs').textContent = stepMs.toFixed(1) + 'ms';
      if (gpuStats) {
        const dd = gpuStats.dispatches - prevDispatches;
        const ds = gpuStats.submissions - prevSubmissions;
        prevDispatches = gpuStats.dispatches;
        prevSubmissions = gpuStats.submissions;
        document.getElementById('sDisp').textContent = String(dd);
        document.getElementById('sSub').textContent = String(ds);
      }
    }
    if (gpuStats) {
      document.getElementById('sPipes').textContent = String(gpuStats.pipelinesCompiled);
      document.getElementById('sSg').textContent = gpuStats.subgroups ? '32-wide' : 'shared';
      const errEl = document.getElementById('sErr');
      errEl.textContent = String(gpuStats.uncapturedErrors);
      if (gpuStats.uncapturedErrors > 0) {
        errEl.className = 'val err';
        if (Array.isArray(gpuStats.lastErrors)) {
          for (const em of gpuStats.lastErrors) pushDiag(em, true);
        }
      }
      document.getElementById('sAdapter').textContent = gpuStats.adapter || 'WebGPU';
    }
    const geoParts = [];
    const totalInst = frameData.lastPrimCount + frameData.lastMeshCount;
    if (totalInst > 0) geoParts.push(totalInst + ' inst');
    const totalDynTris = Math.floor(frameData.dynVertCount / 3) + Math.floor(frameData.dynTriIdxCount / 3);
    if (totalDynTris > 0) geoParts.push(totalDynTris + ' tri');
    let batchPts = 0;
    for (let bi = 0; bi < frameData.ptBatchCount; ++bi) batchPts += frameData.ptBatches[bi].count;
    const totalPts = frameData.ptCount + batchPts;
    if (totalPts > 0) geoParts.push(totalPts + ' pt');
    document.getElementById('sGeo').textContent = geoParts.join(' ') || '0';

    if (autorunFrames > 0 && !autorunDone && frameIdx >= autorunFrames) {
      autorunDone = true;
      wantQuit = true;
      const steady = stepTimes.slice(1);
      const avgMs = steady.length ? steady.reduce((a,b) => a+b, 0) / steady.length : (stepTimes[0] || 0);
      const steadyTail = stepTimes.length > 20 ? stepTimes.slice(-Math.min(60, stepTimes.length - 10)) : steady;
      const tailAvgMs = steadyTail.length ? steadyTail.reduce((a,b) => a+b, 0) / steadyTail.length : avgMs;
      const makeBox = () => ({ minX: 1e30, minY: 1e30, minZ: 1e30, maxX: -1e30, maxY: -1e30, maxZ: -1e30, nans: 0, count: 0 });
      const pushPt = (b, x, y, z) => {
        b.count++;
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) { b.nans++; return; }
        if (x < b.minX) b.minX = x; if (y < b.minY) b.minY = y; if (z < b.minZ) b.minZ = z;
        if (x > b.maxX) b.maxX = x; if (y > b.maxY) b.maxY = y; if (z > b.maxZ) b.maxZ = z;
      };
      const finBox = (b, extra) => {
        if (b.count === 0 || b.minX > b.maxX) return { count: b.count, nans: b.nans, ...(extra || {}) };
        return {
          count: b.count, nans: b.nans,
          minX: +b.minX.toFixed(3), minY: +b.minY.toFixed(3), minZ: +b.minZ.toFixed(3),
          maxX: +b.maxX.toFixed(3), maxY: +b.maxY.toFixed(3), maxZ: +b.maxZ.toFixed(3),
          ...(extra || {}),
        };
      };
      const pb = makeBox();
      for (let k = 0; k < 3; ++k) {
        const arr = frameData.primBuckets[k];
        for (let off = 0; off + 23 < arr.length; off += 24) pushPt(pb, arr[off + 12], arr[off + 13], arr[off + 14]);
      }
      const mb = makeBox();
      const meshYSet = new Set();
      for (const arr of frameData.meshBuckets.values()) {
        for (let off = 0; off + 23 < arr.length; off += 24) {
          const y = arr[off + 13];
          pushPt(mb, arr[off + 12], y, arr[off + 14]);
          if (Number.isFinite(y)) meshYSet.add(Math.round(y * 20) / 20);
        }
      }
      const db = makeBox();
      if (frameData.dynVerts && frameData.dynVertCount > 0) {
        const dv = frameData.dynVerts;
        for (let i = 0; i < frameData.dynVertCount && i * 9 + 2 < dv.length; ++i) {
          pushPt(db, dv[i * 9 + 0], dv[i * 9 + 1], dv[i * 9 + 2]);
        }
      }
      if (frameData.dynIdxVerts && frameData.dynIdxVertCount > 0) {
        const dv = frameData.dynIdxVerts;
        for (let i = 0; i < frameData.dynIdxVertCount && i * 9 + 2 < dv.length; ++i) {
          pushPt(db, dv[i * 9 + 0], dv[i * 9 + 1], dv[i * 9 + 2]);
        }
      }
      const ptb = makeBox();
      if (frameData.ptVerts && frameData.ptCount > 0) {
        const pv = frameData.ptVerts;
        for (let i = 0; i < frameData.ptCount && i * 7 + 2 < pv.length; ++i) {
          pushPt(ptb, pv[i * 7 + 0], pv[i * 7 + 1], pv[i * 7 + 2]);
        }
      }
      for (let bi = 0; bi < frameData.ptBatchCount; ++bi) {
        const b = frameData.ptBatches[bi];
        if (!b || !b.subArr || b.count <= 0) continue;
        const pv = b.subArr;
        const sf = b.strideFloats || 4;
        for (let i = 0; i < b.count && i * sf + 2 < pv.length; ++i) {
          pushPt(ptb, pv[i * sf + 0], pv[i * sf + 1], pv[i * sf + 2]);
        }
      }
      const payload = {
        snippet: snippetCfg.id,
        ok: gpuStats ? gpuStats.uncapturedErrors === 0 : false,
        frames: frameIdx,
        step0Ms: +(stepTimes[0] || 0).toFixed(2),
        avgStepMs: +avgMs.toFixed(2),
        tailAvgMs: +tailAvgMs.toFixed(2),
        submissionsPerFrame: gpuStats && frameIdx > 0 ? +(gpuStats.submissions / frameIdx).toFixed(2) : 0,
        dispatchesPerFrame: gpuStats && frameIdx > 0 ? +(gpuStats.dispatches / frameIdx).toFixed(1) : 0,
        prims: frameData.lastPrimCount,
        meshes: frameData.lastMeshCount,
        dynVerts: frameData.dynVertCount + frameData.dynIdxVertCount,
        points: totalPts,
        bounds: {
          prim: finBox(pb),
          mesh: finBox(mb, { uniqueY: meshYSet.size }),
          dyn: finBox(db),
          pt: finBox(ptb),
        },
        compiledKernels: globalThis.__pxWebGpu ? globalThis.__pxWebGpu.getCompiledKernels() : [],
        screenshotDataUrl: wantScreenshot ? canvas.toDataURL('image/png') : undefined,
        stats: gpuStats,
      };
      globalThis.__pxAutorunResult = payload;
      document.documentElement.dataset.pxAutorun = JSON.stringify({
        snippet: payload.snippet,
        ok: payload.ok,
        frames: payload.frames,
        avgStepMs: payload.avgStepMs,
        prims: payload.prims,
        meshes: payload.meshes,
        dynVerts: payload.dynVerts,
        points: payload.points,
        pipes: gpuStats ? gpuStats.pipelinesCompiled : 0,
        dispatches: gpuStats ? gpuStats.dispatches : 0,
        errs: gpuStats ? gpuStats.uncapturedErrors : -1,
        mode: document.getElementById('sMode') ? document.getElementById('sMode').textContent : '',
      });
      console.log('[PX_AUTORUN_RESULT]', document.documentElement.dataset.pxAutorun);
      if (canPostTelemetry) {
        fetch('/report', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        }).catch(() => {});
      }
    }
  },
  waitNextFrame: async () => {
    if (autorunDone) return 1;
    await new Promise((r) => requestAnimationFrame(() => r()));
    return 0;
  },
};

function loadScript(url) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = url;
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(tr().errScriptLoad(url)));
    document.head.appendChild(s);
  });
}

function decodeBase64ToUint8(b64) {
  if (typeof Uint8Array.fromBase64 === 'function') {
    return Uint8Array.fromBase64(b64);
  }
  const bin = atob(b64);
  const len = bin.length;
  const out = new Uint8Array(len);
  for (let i = 0; i < len; ++i) out[i] = bin.charCodeAt(i);
  return out;
}

async function gunzipBase64(b64) {
  const gz = decodeBase64ToUint8(b64);
  if (typeof DecompressionStream !== 'function') {
    throw new Error(tr().errNoDecomp);
  }
  const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'));
  return await new Response(stream).arrayBuffer();
}

(async () => {
  try {
    if (!navigator.gpu) {
      spinnerEl.style.display = 'none';
      overlayState = { kind: 'noGpu' };
      updateOverlayText();
      return;
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error(tr().errNoAdapter);
    const info = adapter.info || {};
    const simIos = qs.get('simIos');
    const wantSg = !simIos && !!(adapter.features && adapter.features.has('subgroups') &&
      info.subgroupMinSize === 32 && info.subgroupMaxSize === 32);
    const al = adapter.limits || {};
    const iosCapBytes = simIos === '128' ? 134217728 : (simIos === '1024' ? 1073741824 : (simIos ? 268435456 : 2147483648));
    const safeMaxBuf = Math.min(al.maxBufferSize || 268435456, iosCapBytes);
    const safeMaxBind = Math.min(al.maxStorageBufferBindingSize || 134217728, safeMaxBuf);
    const reqLimits = {
      maxStorageBuffersPerShaderStage: simIos ? 8 : Math.min(al.maxStorageBuffersPerShaderStage || 8, 16),
      maxStorageBufferBindingSize: safeMaxBind,
      maxBufferSize: safeMaxBuf,
      maxComputeWorkgroupStorageSize: al.maxComputeWorkgroupStorageSize || 16384,
      maxComputeInvocationsPerWorkgroup: al.maxComputeInvocationsPerWorkgroup || 256,
      maxComputeWorkgroupSizeX: al.maxComputeWorkgroupSizeX || 256,
      maxComputeWorkgroupSizeY: al.maxComputeWorkgroupSizeY || 256,
      maxComputeWorkgroupSizeZ: al.maxComputeWorkgroupSizeZ || 64,
    };
    let dev = null;
    try {
      dev = await adapter.requestDevice({
        requiredFeatures: wantSg ? ['subgroups'] : [],
        requiredLimits: reqLimits,
      });
    } catch (devErr) {
      console.warn('[PX_WEBGPU] requestDevice with subgroups/full limits failed, retrying safe limits:', devErr);
      pushDiag('[requestDevice fallback] ' + (devErr && devErr.message ? devErr.message : String(devErr)), false);
      try {
        dev = await adapter.requestDevice({ requiredLimits: reqLimits });
      } catch (devErr2) {
        console.warn('[PX_WEBGPU] requestDevice with reqLimits failed, retrying default limits:', devErr2);
        pushDiag('[requestDevice default fallback] ' + (devErr2 && devErr2.message ? devErr2.message : String(devErr2)), false);
        dev = await adapter.requestDevice();
      }
    }
    const dl = dev.limits || {};
    diagState.header =
      'Adapter: ' + (info.vendor || '-') + ' / ' + (info.architecture || '-') + ' / ' + (info.description || info.device || '-') +
      ' | UA: ' + (navigator.userAgent || '').slice(0, 80) + '\\n' +
      'Limits: storageBufs=' + dl.maxStorageBuffersPerShaderStage +
      ' maxBind=' + Math.round((dl.maxStorageBufferBindingSize || 0) / 1048576) + 'MB' +
      ' maxBuf=' + Math.round((dl.maxBufferSize || 0) / 1048576) + 'MB' +
      ' wgInvoc=' + dl.maxComputeInvocationsPerWorkgroup +
      ' wgSize=(' + dl.maxComputeWorkgroupSizeX + ',' + dl.maxComputeWorkgroupSizeY + ',' + dl.maxComputeWorkgroupSizeZ + ')' +
      ' wgShmem=' + dl.maxComputeWorkgroupStorageSize +
      ' subgroups=' + !!(dev.features && dev.features.has('subgroups'));
    renderDiag();
    const qArenaMb = parseInt(qs.get('arenaMb') || '0', 10) || 0;
    const autoArenaMb = qArenaMb >= 64 ? qArenaMb : 0;
    const preInfo = {
      vendor: info.vendor || '',
      architecture: info.architecture || '',
      device: info.device || '',
      description: info.description || '',
      type: info.type || '',
      subgroupMinSize: info.subgroupMinSize || 0,
      subgroupMaxSize: info.subgroupMaxSize || 0,
    };

    let prewarmList = null;
    if (qs.get('noprewarm') !== '1') {
      const prewarmKey = avbdSheet ? 'deformable_surface_avbd' : (avbdPbf ? 'pbf_avbd' : snippetCfg.id);
      try {
        if (!globalThis.__pxPrewarmManifest) {
          await loadScript(bustUrl(assetBase + 'prewarm_manifest.js'));
        }
        const mj = globalThis.__pxPrewarmManifest;
        if (mj && Array.isArray(mj[prewarmKey])) prewarmList = mj[prewarmKey];
        else if (mj && Array.isArray(mj[snippetCfg.id])) prewarmList = mj[snippetCfg.id];
      } catch (_e) {
        if (!isFileProto) {
          try {
            const mr = await fetch(bustUrl(assetBase + 'prewarm_manifest.json'), { cache: 'no-store' });
            if (mr.ok) {
              const mj = await mr.json();
              if (mj && Array.isArray(mj[prewarmKey])) prewarmList = mj[prewarmKey];
              else if (mj && Array.isArray(mj[snippetCfg.id])) prewarmList = mj[snippetCfg.id];
            }
          } catch (_e2) {}
        }
      }
    }

    let preloadedWasm = null;
    let preloadedData = null;
    loadModeKey = assetBase ? 'modeCdnRaw' : 'modeStaticRaw';

    if (!forceRawAssets) {
      const wasmKey = snippetCfg.id + '.wasm';
      const dataKey = 'pxg_wgsl.data';
      overlayState = { kind: 'loadBundles', w: wasmKey, d: dataKey };
      updateOverlayText();
      try {
        await Promise.all([
          loadScript(bustUrl(assetBase + wasmKey + '.js')),
          loadScript(bustUrl(assetBase + dataKey + '.js')),
        ]);
        const bundles = globalThis.__pxGzBundles || {};
        const wasmB64 = bundles[wasmKey];
        const dataB64 = bundles[dataKey];
        if (!wasmB64 || !dataB64) {
          throw new Error(tr().errBundleMissing);
        }
        delete bundles[wasmKey];
        delete bundles[dataKey];
        overlayState = { kind: 'decompress' };
        updateOverlayText();
        const [wasmBuf, dataBuf] = await Promise.all([
          gunzipBase64(wasmB64),
          gunzipBase64(dataB64),
        ]);
        preloadedWasm = new Uint8Array(wasmBuf);
        preloadedData = dataBuf;
        loadModeKey = isFileProto
          ? (assetBase ? 'modeFileCdn' : 'modeFileLocal')
          : (assetBase ? 'modeCdnGz' : 'modeStaticGz');
      } catch (bundleErr) {
        if (isFileProto) {
          throw new Error(tr().errFileBundle(
            wasmKey, dataKey,
            bundleErr && bundleErr.message ? bundleErr.message : String(bundleErr)
          ));
        }
        console.warn('[PX_LOADER] Bundle scripts unavailable, falling back to raw fetch:', bundleErr);
      }
    }

    const modeEl = document.getElementById('sMode');
    if (modeEl && loadModeKey && tr()[loadModeKey]) modeEl.textContent = tr()[loadModeKey];

    overlayState = { kind: 'prewarm', n: prewarmList ? prewarmList.length : 0, id: snippetCfg.id };
    updateOverlayText();

    globalThis.Module = {
      preRun: [() => {
        if (globalThis.Module && globalThis.Module.ENV) {
          if (autoArenaMb >= 64) globalThis.Module.ENV.PXG_WEBGPU_ARENA_MB = String(autoArenaMb);
          if (qs.get('noDemote') === '1') globalThis.Module.ENV.PXG_WEBGPU_NO_DEMOTE = '1';
        }
      }],
      locateFile: (p, prefix) => {
        const mapped = p.endsWith('.data') ? 'pxg_wgsl.data' : p;
        const base = assetBase || prefix || '';
        return bustUrl(base + mapped);
      },
      ...(preloadedWasm ? { wasmBinary: preloadedWasm } : {}),
      ...(preloadedData ? { getPreloadedPackage: () => preloadedData } : {}),
      preinitializedWebGPUDevice: dev,
      preinitializedWebGPUAdapterInfo: preInfo,
      ...(simIos ? { forceDisableAtomicCas: true } : {}),
      ...(qs.get('splitPass') === '1' ? { forceSplitComputePasses: true } : {}),
      prewarmWebGPUKernels: prewarmList,
      print: (t) => {
        console.log('[PX]', t);
        if (t.includes('out of memory') || t.includes('abort :') || t.includes('failed to initialize') || t.includes('invalid operation')) {
          pushDiag('[PX] ' + t, true);
        }
        if (snippetId === 'deformable_surface' && actionButtons['O']) {
          if (t.includes('[SELF_COLLISION]') && t.includes('mode=OGC')) {
            clothSelfCollisionMode = 'OGC';
            actionButtons['O'].textContent = tr().clothOgc;
            actionButtons['O'].classList.add('active');
          } else if (t.includes('[SELF_COLLISION]') && t.includes('mode=NATIVE')) {
            clothSelfCollisionMode = 'NATIVE';
            actionButtons['O'].textContent = tr().clothNative;
            actionButtons['O'].classList.remove('active');
          }
        }
        if (canPostTelemetry) fetch('/log', { method: 'POST', body: '[OUT] ' + t }).catch(() => {});
      },
      printErr: (t) => {
        console.error('[PX_ERR]', t);
        if (t.includes('[PXG_WEBGPU]')) pushDiag(t, false);
        if (canPostTelemetry) fetch('/log', { method: 'POST', body: '[ERR] ' + t }).catch(() => {});
      },
      onAbort: (w) => {
        spinnerEl.style.display = 'none';
        ov.classList.remove('hidden');
        overlayState = { kind: 'abort', msg: String(w) };
        updateOverlayText();
        document.documentElement.dataset.pxAutorun = JSON.stringify({ snippet: snippetCfg.id, ok: false, abort: String(w) });
        if (canPostTelemetry) {
          fetch('/report', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ snippet: snippetCfg.id, ok: false, abort: String(w) }),
          }).catch(() => {});
        }
      },
    };
    const s = document.createElement('script');
    s.src = bustUrl(assetBase + snippetCfg.id + '.js');
    s.onerror = () => {
      spinnerEl.style.display = 'none';
      overlayState = { kind: 'loadErr', src: assetBase + snippetCfg.id + '.js' };
      updateOverlayText();
    };
    document.body.appendChild(s);
  } catch (e) {
    spinnerEl.style.display = 'none';
    ov.classList.remove('hidden');
    overlayState = { kind: 'initErr', msg: String(e && e.stack ? e.stack : e) };
    updateOverlayText();
    document.documentElement.dataset.pxAutorun = JSON.stringify({
      snippet: snippetCfg.id,
      ok: false,
      error: String(e && e.message ? e.message : e),
    });
  }
})();
</script>
</body>
</html>
"""


def write_prewarm_manifest_js(out_dir: Path) -> None:
    manifest_json = out_dir / "prewarm_manifest.json"
    data: dict = {}
    if manifest_json.exists():
        try:
            data = json.loads(manifest_json.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    js = "globalThis.__pxPrewarmManifest=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (out_dir / "prewarm_manifest.js").write_text(js, encoding="utf-8")


def write_web_ui(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sj = json.dumps(SNIPPETS, ensure_ascii=False)
    stamp = str(int(time.time()))
    (out_dir / "index.html").write_text(
        INDEX_HTML.replace("__SNIPPETS_JSON__", sj).replace("__BUILD_STAMP__", stamp),
        encoding="utf-8",
    )
    (out_dir / "viewer.html").write_text(
        VIEWER_HTML.replace("__SNIPPETS_JSON__", sj).replace("__BUILD_STAMP__", stamp),
        encoding="utf-8",
    )
    write_prewarm_manifest_js(out_dir)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_gz_bundle_js(src: Path, dst: Path, bundle_key: str, compresslevel: int = 6) -> tuple[int, int]:
    raw = src.read_bytes()
    gz = gzip.compress(raw, compresslevel=compresslevel, mtime=0)
    b64 = base64.b64encode(gz).decode("ascii")
    payload = (
        "globalThis.__pxGzBundles=globalThis.__pxGzBundles||{};\n"
        f'globalThis.__pxGzBundles[{json.dumps(bundle_key)}]={json.dumps(b64)};\n'
    )
    dst.write_text(payload, encoding="ascii")
    return len(raw), len(payload)


def emit_serverless_bundles(out_dir: Path, selected: list[dict], force: bool = False) -> None:
    """Deduplicate shared pxg_wgsl.data and emit gzip+base64 .js bundles for file:// and CDN."""
    selected_ids = {s["id"] for s in selected}
    shared_data = out_dir / "pxg_wgsl.data"

    per_snippet_datas = [out_dir / f"{s['id']}.data" for s in SNIPPETS if (out_dir / f"{s['id']}.data").exists()]
    if per_snippet_datas:
        # Prefer newly linked selected snippets when picking canonical WGSL bundle.
        selected_datas = [p for p in per_snippet_datas if p.stem in selected_ids]
        canonical = max(selected_datas or per_snippet_datas, key=lambda p: p.stat().st_mtime)
        canonical_hash = _sha256_file(canonical)
        for p in selected_datas or per_snippet_datas:
            if p != canonical and _sha256_file(p) != canonical_hash:
                raise RuntimeError(f"Mismatched .data bundle hash between {canonical.name} and {p.name}")
        if not shared_data.exists() or _sha256_file(shared_data) != canonical_hash:
            shutil.copy2(canonical, shared_data)
            print(f"[BUNDLE] deduplicated shared {shared_data.name} ({shared_data.stat().st_size / 1e6:.2f} MB)", flush=True)
        for p in per_snippet_datas:
            p.unlink()

    jobs: list[tuple[Path, Path, str]] = []
    if shared_data.exists():
        data_js = out_dir / "pxg_wgsl.data.js"
        if force or not data_js.exists() or data_js.stat().st_mtime < shared_data.stat().st_mtime:
            jobs.append((shared_data, data_js, "pxg_wgsl.data"))

    for s in SNIPPETS:
        sid = s["id"]
        wasm_path = out_dir / f"{sid}.wasm"
        wasm_js = out_dir / f"{sid}.wasm.js"
        if wasm_path.exists() and (force or not wasm_js.exists() or wasm_js.stat().st_mtime < wasm_path.stat().st_mtime):
            jobs.append((wasm_path, wasm_js, f"{sid}.wasm"))

    if jobs:
        def pack_one(job: tuple[Path, Path, str]) -> None:
            src, dst, key = job
            raw_sz, js_sz = _write_gz_bundle_js(src, dst, key)
            print(f"[BUNDLE] {dst.name}: {raw_sz / 1e6:.2f} MB -> {js_sz / 1e6:.2f} MB", flush=True)

        with ThreadPoolExecutor(max_workers=min(6, len(jobs))) as ex:
            list(ex.map(pack_one, jobs))

    write_prewarm_manifest_js(out_dir)


STATIC_DIST_README = """PhysX 5.9 WebGPU GPU Snippets (Serverless Static / CDN Release)
================================================================

1. Local double-click (zero server, zero CLI flags):
   - Open `index.html` directly in Chrome / Edge 113+ (with WebGPU enabled).
   - Or open a specific snippet directly:
     `viewer.html?snippet=articulation_coupling`

2. Static website / CDN hosting (zero backend, zero COOP/COEP headers):
   - Upload all files in this folder as-is to GitHub Pages, Cloudflare Pages,
     Vercel, Netlify, S3/OSS/COS, jsDelivr, or any static HTTP(S) server.
   - Open `index.html` over HTTPS/HTTP.

3. Split HTML + external CDN asset hosting:
   - Host the `.js` asset files (`pxg_wgsl.data.js`, `prewarm_manifest.js`,
     `<snippet>.js`, `<snippet>.wasm.js`) on any static CDN.
   - Open `index.html?cdn=https://your-cdn.example.com/path/` (works even
     when opening `index.html` locally via `file://`, with zero CORS config).
"""


def pack_static_dist(out_dir: Path, dist_dir: Path, selected: list[dict]) -> None:
    """Export a clean ~35 MB static/CDN directory with zero server scripts or raw duplicates."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    required = [
        "index.html",
        "viewer.html",
        "prewarm_manifest.js",
        "pxg_wgsl.data.js",
    ]
    for s in selected:
        sid = s["id"]
        required.append(f"{sid}.js")
        required.append(f"{sid}.wasm.js")

    total_bytes = 0
    for name in required:
        src = out_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing serverless bundle asset: {src}")
        dst = dist_dir / name
        shutil.copy2(src, dst)
        total_bytes += dst.stat().st_size
    (dist_dir / "README.txt").write_text(STATIC_DIST_README, encoding="utf-8")
    print(f"[PACK_DIST] wrote {len(required)} assets ({total_bytes / 1e6:.2f} MB) to {dist_dir}", flush=True)


class StaticDemoHandler(http.server.SimpleHTTPRequestHandler):
    """Pure static file server with ZERO COOP/COEP headers (proves CDN compatibility)."""

    def __init__(self, *args, report_holder=None, report_event=None, **kwargs):
        self._report_holder = report_holder
        self._report_event = report_event
        super().__init__(*args, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        if self.path == "/log":
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln)
            msg = raw.decode("utf-8", errors="replace")
            if self._report_holder is not None:
                self._report_holder.setdefault("logs", []).append(msg)
            print(f"[CHROME_LOG] {msg}", flush=True)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/report" and self._report_holder is not None:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln)
            self._report_holder["data"] = json.loads(raw.decode("utf-8"))
            if self._report_event is not None:
                self._report_event.set()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        return


def verify_one_snippet(
    chrome: Path, out_dir: Path, sid: str, frames: int = 15, timeout_s: int = 360, screenshot: bool = False, query: str = ""
) -> dict:
    holder: dict = {}
    ev = threading.Event()
    handler = functools.partial(StaticDemoHandler, directory=str(out_dir), report_holder=holder, report_event=ev)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    prof = tempfile.mkdtemp(prefix=f"pxg_snip_{sid}_")
    extra_q = f"&{query.lstrip('&')}" if query else ""
    url = f"http://127.0.0.1:{port}/viewer.html?snippet={sid}&autorun={frames}" + ("&screenshot=1" if screenshot else "") + extra_q
    cmd = [
        str(chrome),
        "--headless=new",
        "--no-first-run",
        "--window-size=1280,720",
        "--disable-gpu-sandbox",
        "--force_high_performance_gpu",
        "--disable-background-timer-throttling",
        "--enable-unsafe-webgpu",
        "--js-flags=--no-experimental-wasm-memory64 --no-experimental-wasm-jspi",
        f"--user-data-dir={prof}",
        url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok_wait = ev.wait(timeout=timeout_s)
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    srv.shutdown()
    srv.server_close()
    shutil.rmtree(prof, ignore_errors=True)
    if not ok_wait or "data" not in holder:
        return {"snippet": sid, "ok": False, "error": f"timeout after {timeout_s}s", "logs": holder.get("logs", [])}
    rep = holder["data"]
    rep["logs"] = holder.get("logs", [])
    return rep


def verify_all(
    chrome: Path, out_dir: Path, selected: list[dict], frames: int = 15, screenshots_dir: Path | None = None, query: str = ""
) -> bool:
    manifest_path = out_dir / "prewarm_manifest.json"
    manifest: dict[str, list[str]] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    if screenshots_dir is not None:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    fatal_markers = (
        " : out of memory :",
        " : internal error :",
        " : invalid parameter :",
        " : invalid operation :",
        " : abort :",
    )

    all_ok = True
    for s in selected:
        sid = s["id"]
        print(f"[VERIFY] launching Chrome 158 for {sid} ({frames} frames)...", flush=True)
        res = verify_one_snippet(chrome, out_dir, sid, frames=frames, screenshot=(screenshots_dir is not None), query=query)
        shot_url = res.pop("screenshotDataUrl", None)
        if screenshots_dir is not None and isinstance(shot_url, str) and shot_url.startswith("data:image/png;base64,"):
            png_bytes = base64.b64decode(shot_url.split(",", 1)[1])
            (screenshots_dir / f"{sid}.png").write_bytes(png_bytes)
        ok = bool(res.get("ok"))
        geo = f"prims={res.get('prims',0)} meshes={res.get('meshes',0)} dynVerts={res.get('dynVerts',0)} pts={res.get('points',0)}"
        st = res.get("stats") or {}
        logs = res.get("logs") or []
        bad_logs = [ln for ln in logs if any(m in ln for m in fatal_markers)]
        geo_total = res.get("prims", 0) + res.get("meshes", 0) + res.get("dynVerts", 0) + res.get("points", 0)
        pipes = int(st.get("pipelinesCompiled", 0))
        dispatches = int(st.get("dispatches", 0))
        errs = int(st.get("uncapturedErrors", 0))
        bounds = res.get("bounds") or {}
        bparts = []
        total_nans = 0
        for bname in ("prim", "mesh", "dyn", "pt"):
            b = bounds.get(bname) or {}
            total_nans += int(b.get("nans", 0))
            if int(b.get("count", 0)) > 0 and "minY" in b:
                extra = f" uniqY={b['uniqueY']}" if "uniqueY" in b else ""
                bparts.append(
                    f"{bname}[y={b['minY']}..{b['maxY']} x={b['minX']}..{b['maxX']} z={b['minZ']}..{b['maxZ']}{extra}]"
                )
        bstr = " ".join(bparts)
        print(
            f"[VERIFY] {sid}: ok={ok} frames={res.get('frames')} "
            f"step0Ms={res.get('step0Ms')} avgStepMs={res.get('avgStepMs')} tailAvgMs={res.get('tailAvgMs')} "
            f"sub/f={res.get('submissionsPerFrame')} disp/f={res.get('dispatchesPerFrame')} "
            f"pipes={pipes} dispatches={dispatches} sg={st.get('subgroups')} "
            f"errs={errs} nans={total_nans} {geo}" + (f" {bstr}" if bstr else ""),
            flush=True,
        )
        if not ok or geo_total == 0 or pipes <= 0 or dispatches <= 0 or errs != 0 or total_nans != 0 or bad_logs:
            summary = {k: v for k, v in res.items() if k != "logs"}
            if bad_logs:
                summary["fatalLogSample"] = bad_logs[:5]
            print(f"[VERIFY_FAIL] {sid}: {summary}", flush=True)
            all_ok = False
        kernels = res.get("compiledKernels") or []
        if kernels:
            mkey = f"{sid}_avbd" if (sid in ("deformable_surface", "pbf") and "solver=avbd" in query) else sid
            prev = manifest.get(mkey) if isinstance(manifest.get(mkey), list) else []
            manifest[mkey] = sorted(set(prev) | set(kernels))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_prewarm_manifest_js(out_dir)
    print(f"[VERIFY] saved prewarm_manifest.json + prewarm_manifest.js ({len(manifest)} snippets)", flush=True)
    return all_ok


def serve(out_dir: Path, port: int) -> None:
    handler = functools.partial(StaticDemoHandler, directory=str(out_dir))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"[SERVE] PhysX WebGPU Snippets Gallery running at http://127.0.0.1:{port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--wgsl-dir", type=Path, default=DEFAULT_WGSL_DIR)
    ap.add_argument("--emsdk", type=Path, default=DEFAULT_EMSDK)
    ap.add_argument("--chrome", type=Path, default=Path(os.environ.get("PX_CHROME_EXE", str(DEFAULT_CHROME))))
    ap.add_argument("--snippets", default=None, help="Comma-separated snippet ids (default: all)")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--repack-bundles", action="store_true", help="Force regeneration of .wasm.js / pxg_wgsl.data.js")
    ap.add_argument("--pack-dist", type=Path, default=None, help="Export compact serverless/CDN release folder")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-frames", type=int, default=15)
    ap.add_argument("--save-screenshots", type=Path, default=None)
    ap.add_argument("--query", default="")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()

    target_ids = set(x.strip() for x in args.snippets.split(",") if x.strip()) if args.snippets else None
    selected = [s for s in SNIPPETS if target_ids is None or s["id"] in target_ids]
    empp = args.emsdk / "upstream" / "emscripten" / ("em++.bat" if os.name == "nt" else "em++")

    if not args.no_build:
        build_all(empp, args.out_dir, args.wgsl_dir, target_ids)
    emit_serverless_bundles(args.out_dir, selected, force=args.repack_bundles)
    write_web_ui(args.out_dir)

    if any(s["id"] == "deformable_surface" for s in selected):
        launchers = Path(__file__).with_name("webgpu_snippets")
        shutil.copyfile(launchers / "serve.py", args.out_dir / "serve.py")
        for name in ("start_demo.bat", "start_avbd.bat"):
            script = (launchers / name).read_text(encoding="ascii")
            (args.out_dir / name).write_bytes(script.replace("\n", "\r\n").encode("ascii"))

    if args.verify:
        if not verify_all(args.chrome, args.out_dir, selected, frames=args.verify_frames, screenshots_dir=args.save_screenshots, query=args.query):
            return 1

    if args.pack_dist is not None:
        pack_static_dist(args.out_dir, args.pack_dist, selected)

    if args.serve:
        serve(args.out_dir, args.port)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
