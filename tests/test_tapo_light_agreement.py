from types import SimpleNamespace
import numpy as np
import pytest
from tools.tapo_light_agreement import Clip, build, Verifier, index

class Detector:
    def __init__(self, boxes):
        self.calls=[]
        self.boxes=boxes
    def detect(self,rgb,prompts,threshold):
        i=int(rgb[0,0,0])
        self.calls.append(i)
        return [SimpleNamespace(label=c,confidence=s,bbox_xyxy=b) for c,s,b in self.boxes.get(i,[])]

class Judge:
    model_id='v1'
    def score(self,q,ims):
        assert ims[0][0,0,0]==1
        return [.5 if q=='uncertain' else .8]

box=(0,0,4,4)
allowed={('a','v')}
def clip():
    return Clip('a','v','sha',('bag','book'))
def frames():
    return [(i,i+.1,np.full((8,8,3),i,dtype=np.uint8)) for i in range(3)]
def run(dense=False):
    d1=Detector({0:[('bag',.2,box)],1:[('bag',.8,box),('book',.6,box)],2:[('bag',.8,box)]})
    d2=Detector({0:[('book',.9,box)],1:[('bag',.4,(0,0,4,2)),('book',.4,(4,4,8,8))]})
    return build(clip(),frames(),d1,d2,dense=dense),d2.calls

def test_selective_matches_dense_and_rejects_other_frame_and_object():
    x,s=run()
    y,d=run(True)
    assert s==[1] and d==[0,1,2]
    assert x.best['bag'].seconds==1.1 and x.best['bag'].agreement==.5
    assert x.best['book'].crop is None
    v=Verifier(Judge())
    for cat in x.prompts:
        a=v.check(x,cat,cat,allowed=allowed)
        b=v.check(y,cat,cat,allowed=allowed,dense=True,reuse=False)
        assert a['accept']==b['accept']==(cat=='bag')
        assert a['called']==(cat=='bag') and b['called']

def test_permission_precedes_cache_and_keys_are_bound():
    x,_=run()
    v=Verifier(Judge(),capacity=2)
    def check(q='bag',scope=allowed):
        return v.check(x,'bag',q,allowed=scope)
    assert check()['called'] and check()['cached']
    with pytest.raises(PermissionError):check(scope=set())
    assert not check('uncertain')['accept']
    x.digest='other'
    assert check()['called']
    x.digest='sha'
    assert check()['called']
    v.model.model_id='v2'
    assert check()['called']
    x.camera='b'
    with pytest.raises(PermissionError):check()
    assert check(scope={('b','v')})['called']

def test_bounds_missing_and_unsupported(tmp_path):
    f=tmp_path/'x'
    f.write_bytes(b'x')
    with pytest.raises(ValueError,match='hash'):index(f,'a','v','wrong',('x',))
    with pytest.raises(MemoryError):build(clip(),frames(),Detector({0:[('book',1,box)]}),Detector({}),max_bytes=1)
    x=build(clip(),frames(),Detector({}),Detector({}))
    v=Verifier(Judge())
    assert not v.check(x,'bag','bag',allowed=allowed)['called']
    with pytest.raises(ValueError):v.check(x,'unknown','x',allowed=allowed)
