#!/usr/bin/env python3
"""Print concise progress for the overnight SFT-2 pipeline."""

from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
data = root / 'data'


def count_files(path, pattern='*.json'):
    return len(list(path.glob(pattern))) if path.exists() else 0


def count_dirs(path):
    return sum(item.is_dir() for item in path.iterdir()) if path.exists() else 0


result={
  'tasks': count_dirs(data/'tasks'),
  'raw_rollout_tasks': count_dirs(data/'raw_rollouts'),
  'raw_rollouts': count_files(data/'raw_rollouts', '*/*.json'),
  'selected_rollouts': count_files(data/'selected_rollouts'),
  'teacher_reviews': count_files(data/'teacher_reviews'),
  'corrected_trajectories': count_files(data/'corrected_trajectories'),
  'accepted_corrected': sum(json.load(open(p)).get('quality_gate',{}).get('passed',False) for p in (data/'corrected_trajectories').glob('*.json')) if (data/'corrected_trajectories').exists() else 0,
}
manifest=data/'dataset/MANIFEST.json'
if manifest.exists(): result['dataset']=json.load(open(manifest))
print(json.dumps(result,ensure_ascii=False,indent=2))
