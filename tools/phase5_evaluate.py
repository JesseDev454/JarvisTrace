"""Evaluate the movement report against the reviewed Stage 7 control windows."""
import argparse
import json
from pathlib import Path
import time

import psutil

from src.phase5_movement import analyze
from src.stage10 import _file_hash

SOURCE = Path('scene-search-prototype/videos/test01.mp4')
LABELS = Path('scene-search-prototype/STAGE7_GROUND_TRUTH.json')
CASES = (
    ('backpack chair to desk','backpack','moving',2,4),
    ('bottle placed beside bag','bottle','moving',3,6.25),
    ('backpack stays on desk','backpack','stationary',6,9),
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=json.loads(args.analysis.read_bytes())
    labels=json.loads(LABELS.read_bytes())
    if not labels['verified_from_user_provided_frames'] or report['source_sha256']!=_file_hash(SOURCE):
        parser.error('Expected the source-bound reviewed test01 fixture')
    dimensions=[(name,category,state,start,end) for name,category,state,start,end in CASES]
    began=time.perf_counter()
    result=analyze(report,duration=10,static_camera=True,experimental=True)
    elapsed=time.perf_counter()-began
    cases=[]
    for name,category,state,start,end in dimensions:
        hits=[event['id'] for event in result['events'] if event['type']==state
              and result['histories'][event['object_track']]['category']==category
              and max(start,event['start'])<min(end,event['end'])]
        cases.append(dict(case=name,category=category,expected=state,start=start,end=end,matches=hits))
    false_backpack_moves=sum(e['type']=='moving' and result['histories'][e['object_track']]['category']=='backpack'
                             and max(6,e['start'])<min(9,e['end']) for e in result['events'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(cases=cases,false_backpack_moves_6_to_9=false_backpack_moves,
        labels_sha256=_file_hash(LABELS),analysis_sha256=_file_hash(args.analysis),
        elapsed_seconds=elapsed,process_rss_bytes=psutil.Process().memory_info().rss,report=result),
        indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
