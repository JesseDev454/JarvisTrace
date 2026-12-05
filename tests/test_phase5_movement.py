import pytest

from src.phase5_movement import analyze


def report(offsets, people=None):
    frames=[]
    for index, x in enumerate(offsets):
        rows=[]
        if x is not None:
            rows.append(dict(category='backpack',box=[x,60,x+20,90],confidence=.8,
                             tracks={'bytetrack':'bag'}))
        if people is not None:
            p=people[index]
            rows.append(dict(category='person',box=[p,10,p+40,110],confidence=.9,
                             tracks={'bytetrack':'person'}))
        frames.append(dict(frame=index*6,seconds=index/5,detections=rows))
    return dict(camera_id='A',recording_id='R',source_sha256='a'*64,sample_fps=5,frames=frames)


def test_jitter_is_stationary_and_unknown_camera_disables_motion():
    trace=report([10,11,9,10,11,10,9,10])
    fixed=analyze(trace,duration=2,static_camera=True)
    assert [e['type'] for e in fixed['events']]==['stationary']
    assert analyze(trace,duration=2)['events']==[]
    assert fixed['histories']['bag']['last_observed']['seconds']==1.4


def test_motion_gaps_do_not_create_continuity():
    result=analyze(report([10,17,24,31,38,None,None,99,99,99,99,99]),duration=3,static_camera=True)
    assert [e['type'] for e in result['events']]==['moving','temporarily_unobserved','stationary']
    assert result['events'][1]['start']==.8
    assert result['events'][1]['end']==1.4
    assert result['histories']['bag']['observation_count']==10


def test_passerby_is_not_associated_and_co_movement_is_opt_in():
    person=[10,20,30,40,50,60]
    near=analyze(report([45]*6,person),duration=2,static_camera=True,experimental=True)
    assert not any(e.get('person_track') for e in near['events'])
    trace=report([x+10 for x in person],person)
    assert not any(e.get('person_track') for e in analyze(trace,duration=2,static_camera=True)['events'])
    enabled=analyze(trace,duration=2,static_camera=True,experimental=True)
    assert [e['type'] for e in enabled['events'] if e.get('person_track')]==['possible_co_movement']


def test_invalid_timestamp_is_rejected():
    trace=report([10,20])
    trace['frames'][1]['seconds']=0
    with pytest.raises(ValueError,match='time'):
        analyze(trace,duration=2)


def test_repeated_local_ids_remain_distinct_between_segments():
    trace=report([10,10,10,10,10])
    first=analyze(trace,duration=1,static_camera=True)
    second=analyze(dict(trace,recording_id='next'),duration=1,static_camera=True)
    assert first['events'][0]['id']!=second['events'][0]['id']
    assert first['events'][0]['object_track']==second['events'][0]['object_track']=='bag'
