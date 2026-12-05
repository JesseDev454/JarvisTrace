"""Recording-local image-plane movement and experimental association evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from uuid import uuid4

VERSION = 'movement-v1'


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def size(box):
    return math.hypot(box[2]-box[0], box[3]-box[1])


def intervals(observations, *, static_camera, cadence):
    states = []
    for left, right in zip(observations, observations[1:]):
        a, b = left['seconds'], right['seconds']
        if b-a > cadence*1.6:
            states.append(dict(type='temporarily_unobserved', start=a,end=b))
    if not static_camera:
        return sorted(states,key=lambda row:row['start'])
    for i in range(len(observations)-4):
        window = observations[i:i+5]
        times = [row['seconds'] for row in window]
        if any(b-a > cadence*1.6 for a,b in zip(times,times[1:])):
            continue
        boxes = [row['box'] for row in window]
        centers = [center(box) for box in boxes]
        first = [median(p[j] for p in centers[:2]) for j in range(2)]
        last = [median(p[j] for p in centers[-2:]) for j in range(2)]
        scale = median(map(size,boxes))
        ratios = [size(box)/scale for box in boxes]
        motion = math.dist(first,last)/scale
        state = 'unknown'
        if max(ratios)-min(ratios) <= .35:
            if motion >= .20:
                state = 'moving'
            elif max(math.dist(first,p) for p in centers)/scale <= .09:
                state = 'stationary'
        a,b=(times[1]+times[2])/2,(times[2]+times[3])/2
        if states and states[-1]['type']==state and states[-1]['end']>=a:
            states[-1]['end']=b
        else:
            states.append(dict(type=state,start=a,end=b))
    return sorted(states,key=lambda row:row['start'])


def candidates(objects, people, cadence):
    for person_id, person in people.items():
        by_time={r['seconds']:r['box'] for r in person}
        for object_id, rows in objects.items():
            for i in range(0,len(rows)-4,4):
                sample=rows[i:i+5]
                times=[r['seconds'] for r in sample]
                if (any(t not in by_time for t in times) or
                        any(b-a>cadence*1.6 for a,b in zip(times,times[1:]))):
                    continue
                p=[center(by_time[t]) for t in times]
                o=[center(r['box']) for r in sample]
                scale=median(size(by_time[t]) for t in times)
                if max(math.dist(a,b) for a,b in zip(p,o))>.55*scale:
                    continue
                person_delta=tuple(b-a for a,b in zip(p[0],p[-1]))
                object_delta=tuple(b-a for a,b in zip(o[0],o[-1]))
                if min(math.hypot(*person_delta),math.hypot(*object_delta))<.12*scale:
                    continue
                if math.dist(person_delta,object_delta)>.16*scale:
                    continue
                yield dict(type='possible_co_movement',object_track=object_id,person_track=person_id,
                           start=times[0],end=times[-1],quality='experimental_geometric_association',
                           observations=[r['frame'] for r in sample])


def analyze(report, *, duration, static_camera=False, experimental=False):
    sample_fps=float(report['sample_fps'])
    if not math.isfinite(sample_fps) or sample_fps<=0 or not math.isfinite(duration) or duration<=0:
        raise ValueError('Invalid sample rate or source duration')
    cadence=1/sample_fps
    grouped={}
    categories={}
    previous=-1
    for frame in report['frames']:
        seconds=float(frame['seconds'])
        if not previous < seconds < duration or seconds<0:
            raise ValueError('Invalid frame order or source time')
        previous=seconds
        for row in frame['detections']:
            identity=row['tracks'].get('bytetrack')
            if not identity:
                continue
            box=row['box']
            if (len(box)!=4 or not all(math.isfinite(x) for x in box) or
                    not (0<=box[0]<box[2] and 0<=box[1]<box[3])):
                raise ValueError('Invalid tracked box')
            if categories.setdefault(identity,row['category'])!=row['category']:
                raise ValueError('Track category changed')
            observations=grouped.setdefault(identity,[])
            if observations and observations[-1]['seconds']==seconds:
                raise ValueError('Duplicate track observation')
            confidence=float(row['confidence'])
            if not 0<=confidence<=1:
                raise ValueError('Invalid detection confidence')
            observations.append(dict(frame=frame['frame'],seconds=seconds,box=box,confidence=confidence))
    people={k:v for k,v in grouped.items() if categories[k]=='person'}
    objects={k:v for k,v in grouped.items() if categories[k]!='person'}
    histories={}
    events=[]
    for identity, rows in objects.items():
        first,last=rows[0],rows[-1]
        periods=intervals(rows,static_camera=static_camera,cadence=cadence)
        histories[identity]=dict(category=categories[identity],first_observed=first,last_observed=last,
            duration=last['seconds']-first['seconds'],observation_count=len(rows),
            trajectory=rows,representative=max(rows,key=lambda row:row['confidence']),
            intervals=periods,unclassified_state='unknown')
        for period in periods:
            events.append(dict(period,object_track=identity,quality='gap_between_observations'
                if period['type']=='temporarily_unobserved' else 'image_plane_estimate',
                observations=[r['frame'] for r in rows if period['start']<=r['seconds']<=period['end']]))
    if experimental and static_camera:
        events.extend(candidates(objects,people,cadence))
    binding={k:report[k] for k in ('camera_id','recording_id','source_sha256')}
    for event in events:
        event['representative_frame']=next(iter(event['observations']),None)
        event.update(binding,algorithm=VERSION)
        event['id']=hashlib.sha256(json.dumps(event,sort_keys=True).encode()).hexdigest()
    return dict(binding,algorithm=VERSION,source_duration=duration,static_camera=static_camera,
                sample_fps=sample_fps,histories=histories,events=events)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--static-camera',action='store_true')
    parser.add_argument('--experimental',action='store_true')
    args=parser.parse_args()
    import cv2
    with args.source.open('rb') as source:
        digest=hashlib.file_digest(source,'sha256').hexdigest()
    raw=args.analysis.read_bytes()
    report=json.loads(raw)
    if report['source_sha256']!=digest:
        parser.error('Analysis checksum does not match source video')
    video=cv2.VideoCapture(str(args.source))
    try:
        fps=video.get(cv2.CAP_PROP_FPS)
        frames=video.get(cv2.CAP_PROP_FRAME_COUNT)
        width=video.get(cv2.CAP_PROP_FRAME_WIDTH)
        height=video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not video.isOpened() or fps<=0 or frames<=0 or abs(fps-report['source_fps'])>1e-4:
            parser.error('CFR metadata differs from analysis')
    finally:
        video.release()
    for frame in report['frames']:
        if abs(frame['seconds']-frame['frame']/fps)>1e-5:
            parser.error('Analysis timestamp does not match frame index')
        if any(row['box'][2]>width or row['box'][3]>height for row in frame['detections']):
            parser.error('Analysis box is outside the source image')
    result=analyze(report,duration=frames/fps,static_camera=args.static_camera,
                   experimental=args.experimental)
    result['analysis_sha256']=hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_name(f'.{uuid4().hex}.tmp')
    try:
        temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)


if __name__=='__main__':
    main()
