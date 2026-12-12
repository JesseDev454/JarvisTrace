"""Fabricated unit inputs are never included in any benchmark or review manifests."""
import pytest
import numpy as np
from tools.gate_d_joint import localize, multi_scores, evidence
from tools.gate_d_physical import evaluate
from tools.gate_d_regions import isolate
from tools.gate_d_motion import motion_decision
from tools.gate_d_intake import compare, TAKES, validate

CLIP=dict(width=1920,height=1080,duration=75,rate="25/1",sha256="unit-only")
SPEC=dict(sha256="unit-only",query_id="test",description="unit query",required_action="lift",required_attributes=["color"])
ROW=dict(sha256="unit-only",query_id="test",description="unit query",state="visible",object_id="fixture",
         category="cube",frame=25,start_s=0,end_s=2,box=[1,1,11,11],attributes={"color":"blue"},action="lift",
         movement_start_s=.9,movement_end_s=1.1,feature_px=3,distance_m=5,ruler_px=40,reviewer="tester",full_review=True)
PRED={k:ROW[k] for k in ("sha256","query_id","category","frame","box","attributes","action")}


@pytest.mark.parametrize('change',[dict(box=[12,1,22,11]),dict(frame=26),dict(action="contact"),
                          dict(attributes={"color":"red"}),dict(attributes={"color":"blue","text":"borrowed"}),
                          dict(category="sphere"),dict(box=None)])
def test_no_partial_credit(change):
    result=evaluate(CLIP,[ROW],[dict(PRED,**change),PRED],SPEC)
    assert not result['first'] and result['top5']
    assert result['rows'][0]['time']


def test_ambiguous_overlap():
    boxes=[dict(object_id=id,bbox_xyxy=[0,0,10,10]) for id in ['left','right']]
    assert localize([0,0,5,10],boxes)[0] is None
    assert localize([0,0,5,10],boxes[:1])==('left',.5)


def test_mask_leakage():
    im=np.full((8,8,3),40,np.uint8)
    im[:,4:]=224
    isolated,keep=isolate(im,[0,0,6,8],np.ones((8,8),bool),[[4,0,8,8]])
    assert not keep[:,4:].any() and np.all(isolated[:,4:]==128)
    assert np.all(isolated[:,:4]==40)


def test_key_and_uncertainty():
    o=dict(source='a',frame=1,id=0,box=[1,1,5,5],hashes={'mask':'aaa'},quality={},fraction=0,sam=.9)
    for i,v in enumerate(['b',2,1,[0,0,4,4],'bbb']):
        k=['a',1,0,o['box'],'aaa']
        assert evidence(o,{'key':k})=={}
        k[i]=v
        with pytest.raises(ValueError):
            evidence(o,{'key':k})


def test_no_cross_recording_or_ambiguous_vote():
    a=dict(source='a',vid='v',frame=0,box=[0,0,9,9],label='bag')
    b=dict(a,frame=16)
    assert multi_scores([a,b],[0,1])==[.5,.5]
    for change in [dict(vid='other'),dict(source='b'),dict(frame=32),dict(label='cup')]:
        assert multi_scores([a,dict(b,**change)],[0,1])==[0,1]
    assert multi_scores([a,b,b],[0,1,1])==[0,1,1]


def test_flow_has_no_identity_or_action_claim():
    box=[0,0,8,8]
    vectors=[[10,1],[9,0]]
    assert motion_decision(box,box,vectors,vectors,False)=='co_motion_only'
    assert motion_decision(box,box,vectors,vectors,True)=='track_discontinuity'
    assert motion_decision(box,None,vectors,[],False)=='unknown'
    assert motion_decision(box,box,[[0,0]]*2,vectors,False)=='low_motion'


@pytest.mark.parametrize('change',[dict(frame=50),dict(box=[1,3,2,2000]),dict(feature_px=0),
                          dict(start_s=float('nan')),dict(full_review=False),dict(movement_end_s=1)])
def test_bad_sample(change):
    with pytest.raises(ValueError):
        validate(dict(ROW,**change),CLIP)


def test_partition_and_review():
    clips={str(i):dict(CLIP,sha256=str(i),protocol=p,session=p,lighting=l,take=t,split='sealed',timezone='UTC')
           for i,(p,l,t) in enumerate(TAKES)}
    def check():
        qs=[dict(SPEC,sha256=k) for k in clips]
        sets=[[dict(ROW,sha256=k,reviewer=r) for k in clips] for r in ['one','two','final']]
        return compare(clips,qs,sets)
    assert check() is False
    clips['extra']=dict(clips['0'],split='calibration')
    with pytest.raises(ValueError,match='leakage'):
        check()
    del clips['0']
    with pytest.raises(ValueError,match='21'):
        check()


def test_unknown_and_absent():
    from tools.gate_d_intake import FIELDS
    blank={k:None for k in FIELDS[4:-2]}
    x=dict(ROW,**blank,state='uncertain')
    assert evaluate(CLIP,[x],[],SPEC)['excluded']
    x['state']='absent'
    assert evaluate(CLIP,[x],[],SPEC)['rejected']
    assert not evaluate(CLIP,[x],[PRED],SPEC)['rejected']
    with pytest.raises(ValueError):
        evaluate(CLIP,[x],[dict(PRED,sha256='other')],SPEC)
