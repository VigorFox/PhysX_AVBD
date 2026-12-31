#!/usr/bin/env python3
"""Run the distilled Chainmail and deformable AVBD snippet matrices."""
from __future__ import print_function
import argparse, os, subprocess, sys

import avbd_benchmark_host
import avbd_gate

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN=avbd_benchmark_host.default_sdk_dir(ROOT)
SURFACE_REJECTIONS = {
 "world-pin": "cpu_surface_attachment_not_implemented",
 "dynamic-box": "cpu_surface_dynamic_rigid_contact_not_implemented",
 "sleep-wake": "cpu_surface_sleep_not_implemented",
 "self-collision": "surface_self_collision_not_implemented",
 "soft-soft": "soft_soft_not_implemented",
 "surface-volume": "soft_soft_not_implemented",
 "skinning": "surface_skinning_not_implemented",
}
MATRICES={
 "chainmail":("SnippetChainmail",[("topology",1,0),("sag",180,0),("impact",600,0),("projectile",360,0)]),
 "volume":("SnippetDeformableVolumeAVBD",[
     ("ground",180,0), ("rolling-sphere",120,0), ("static-box",180,0), ("dynamic-box",180,0),
     ("rigid-on-soft",180,0), ("rigid-on-soft-separated",180,0), ("soft-soft",180,0),
     ("soft-soft-unloaded",360,0), ("soft-soft-recovery",360,0),
     ("free-fall-triplet",60,0), ("rigid-squeeze",180,0),
     ("visual-showcase",360,0), ("embedded-sync",180,0), ("embedded-same-count",180,0),
     ("buffer-mutation",1,0)]),
 "surface":("SnippetDeformableSurfaceAVBD",[
     ("ground",180,0), ("stretch",180,0), ("stretch-damped",180,0), ("free-fall-flat",30,0), ("free-flight",60,0),
     ("bending",180,0), ("static-box",360,0), ("buffer-mutation",1,0), ("buffer-mutation-damped",1,0),
 ] + [(case,1,3) for case in SURFACE_REJECTIONS])
}

def known_cases(name):
 return [case for case,_,_ in MATRICES[name][1]]

def fields(line):
 out, errors = avbd_gate.parse_fields(line)
 return out if not errors else out

def overlap_witness(text, fields):
 # Require a real penetrating start and catch a transient launch even if the
 # box eventually settles back onto the soft body.
 before = [line for line in text.splitlines() if line.startswith("[AVBD_C01B] preStep ")]
 if len(before) != 1:
  return False
 values = dict(item.split("=", 1) for item in before[0].split()[2:] if "=" in item)
 depth = values.get("minCoveringHangingSdf")
 peak = fields.get("boxPeakY")
 return (values.get("intersecting", "").isdigit() and int(values["intersecting"]) > 0
         and avbd_gate.is_finite_token(depth) and float(depth) < 0
         and avbd_gate.is_finite_token(peak) and 0 < float(peak) < 4.0)

def run(bin_dir,name,solver,case,frames,expected,timeout):
 snippet=MATRICES[name][0]
 exe=avbd_benchmark_host.find_snippet(bin_dir,snippet)
 if exe is None:
  print("[AVBD_MIGRATION_ERROR] snippet=%s case=%s missing %s in %s"%(name,case,snippet,bin_dir))
  return False
 argv=[exe,"--headless","--solver="+solver,"--case="+case,"--frames="+str(frames),"--dispatcher-threads=2"]
 if name in ("volume","surface"): argv.append("--particle3") # Retain the public deformable actor contracts.
 try:p=subprocess.run(argv,cwd=bin_dir,text=True,capture_output=True,timeout=timeout)
 except subprocess.TimeoutExpired:print("[AVBD_MIGRATION_ERROR] snippet=%s case=%s timeout=1"%(name,case));return False
 text=p.stdout+(("\n"+p.stderr) if p.stderr else "")
 expected_status = "unsupported" if expected==3 else "pass"
 contract = dict(snippet=snippet, solver=solver, case=case, expected_status=expected_status)
 if expected==0:
  contract.update(frames=frames, completedFrames=frames, capability="SUPPORTED")
 ok, record = avbd_gate.evaluate_gate_text(text, contract)
 # Windows launchers can normalize non-zero application exits; the structured
 # capability record is authoritative for unsupported cells.
 ok=ok and avbd_gate.exit_matches_status(p.returncode, expected_status,
  normalized_nonzero=(os.name=="nt"))
 if expected==0:
  observed = record["fields"]
  if name=="volume" and case=="rigid-on-soft" and not overlap_witness(text, observed):
   record["errors"].append("missing initial penetration or excessive box height during recovery")
   ok=False
  if observed.get("validation") != "GATED" or observed.get("reason") != "none":
   record["errors"].append("expected a gated physical run without errors")
   ok=False
 elif expected==3:
  observed = record["fields"]
  if (name != "surface" or case not in SURFACE_REJECTIONS or
      observed.get("reason") != SURFACE_REJECTIONS[case] or
      observed.get("status") != "ERROR" or observed.get("validation") != "GATED" or
      avbd_gate.SDK_FATAL_RE.search(text)):
   record["errors"].append("expected the specific unsupported surface capability")
   ok=False
 print("[AVBD_MIGRATION] snippet=%s case=%s exit=%s result=%s"%(name,case,p.returncode,"PASS" if ok else "FAIL"));sys.stdout.write(text)
 for error in record.get("errors") or []:
  print("[AVBD_MIGRATION_ERROR] snippet=%s case=%s error=%s"%(name,case,error))
 return ok

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--bin-dir",default=DEFAULT_BIN);ap.add_argument("--snippet",choices=("all",)+tuple(MATRICES),default="all");ap.add_argument("--solver",default="avbd");ap.add_argument("--cases",default="all");ap.add_argument("--timeout",type=float,default=300);a=ap.parse_args();names=list(MATRICES.keys()) if a.snippet=="all" else [a.snippet]
 known=[]
 for name in names:
  known.extend(known_cases(name))
 error, selected = avbd_gate.resolve_selection(a.cases, set(known), aliases={"all": None})
 if error:
  print("[AVBD_MIGRATION_ERROR] %s"%error)
  print("[AVBD_MIGRATION_COUNTS] requested=%s selected=0 executed=0 completed=0"%(len(avbd_gate.parse_case_list(a.cases))))
  print("[AVBD_MIGRATION_MATRIX] result=FAIL")
  return avbd_gate.CONFIG_ERROR
 requested = len(known) if selected is None else len(selected)
 executed=0; completed=0; unsupported=0; ok=True
 for name in names:
  for case,frames,expected in MATRICES[name][1]:
   if selected is not None and case not in selected: continue
   executed += 1
   case_ok = run(os.path.abspath(a.bin_dir),name,a.solver,case,frames,expected,a.timeout)
   if case_ok: completed += 1
   if case_ok and expected==3: unsupported += 1
   ok = case_ok and ok
 if executed==0:
  print("[AVBD_MIGRATION_ERROR] empty execution set")
  ok=False
  code=avbd_gate.CONFIG_ERROR
 else:
  code = 0 if ok else 1
 print("[AVBD_MIGRATION_COUNTS] requested=%s selected=%s executed=%s completed=%s"%(requested, executed, executed, completed))
 print("[AVBD_MIGRATION_RESULTS] physicalPass=%s expectedUnsupported=%s"%(completed-unsupported, unsupported))
 print("[AVBD_MIGRATION_MATRIX] result=%s"%("PASS" if ok else "FAIL"));return code
if __name__=="__main__":sys.exit(main())
