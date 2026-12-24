"""Inspect completed observation bundles against the pinned episode-level split."""
import argparse
import json
from pathlib import Path
import numpy as np
from spacedreamer_tasks import active_inventory

def summarize(inventory, root):
    result=[]
    for task in inventory:
        episodes=task["episodes"]
        row=dict(task=task["task"],available_mcaps=task["available_mcaps"],selected=len(episodes),
                 usable_observation_metadata=sum(e["compatible_observation"] for e in episodes),
                 complete_command_topics=sum(bool(e["compatible_metadata"]) for e in episodes))
        for split in ("calibration","test"):
            data=[]
            for e in episodes:
                if e["split"]!=split:
                    continue
                p=root/task["task"]/split/(e["episode"]+".npz")
                if not p.is_file():
                    continue
                with np.load(p,allow_pickle=False) as d:
                    if (str(d["episode"])!=e["episode"] or d["head_rgb"].shape!=(512,640,3)
                        or d["state"].shape!=(14,) or not np.isfinite(d["state"]).all()
                        or d["depth_m"].shape!=(224,224) or not np.isfinite(d["depth_m"]).all()
                        or d["actions"].shape!=(32,14) or d["action_valid"].dtype!=bool
                        or not np.array_equal(np.isfinite(d["actions"]),d["action_valid"])
                        or not np.all(np.diff(d["target_ns"])==50_000_000)
                        or d["target_ns"][0]!=d["capture_ns"] or np.max(abs(d["state_offsets_ns"]))>50_000_000):
                        raise ValueError(f"Inconsistent observation {p}")
                    data.append(dict(episode=e["episode"],valid_action_values=int(d["action_valid"].sum()),
                                     valid_by_channel=d["action_valid"].sum(0).tolist()))
            row[split]=data
        result.append(row)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","observations","report"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    rows=summarize(active_inventory(a.inventory),a.observations)
    a.report.write_text(json.dumps(rows,indent=2)+"\n")
    for r in rows:
        counts=[len(r[s]) for s in ("calibration","test")]
        print(r["task"],*counts)
