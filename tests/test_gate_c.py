from pathlib import Path
import pytest
from tools.gate_c_real import order,relevant
from tools.gate_c_integrity import check
from tools.gate_c_context import bounds


def test_scope_and_duplicate_windows():
    paths=[('a',0,'frame',None),('a',1,'frame',None),('a',2,'crop',None),
           ('a',4,'frame',None),('b',0,'crop',None)]
    r=order(paths,[.4,.5,.6,.9,1],['a'])
    assert r['frame']=={('a',1):3,('a',0):1}
    assert list(r['rrf'].values())==[2,3]
    assert r['crop']=={('a',0):2}


def test_half_open_and_camera():
    q={'relevant_intervals':[dict(video_id='A',start_seconds=1,end_seconds=2)]}
    assert relevant(q,'A',1)
    assert not relevant(q,'A',2)
    assert not relevant(q,'B',1)
    assert not relevant({'relevant_intervals':[]},'A',1)


def test_context_is_clamped():
    assert bounds((0,0,20,10),42,36)==[0,0,42,36]


def test_tamper_rejected(tmp_path):
    p=tmp_path/'asset'
    p.write_bytes(b'wrong')
    with pytest.raises(ValueError):
        check(p,'0'*64)


def test_frame_only():
    assert order([('a',8,'frame',Path('a'))],[1],['a'])['rrf']=={('a',2):0}



def test_exact_alias_without_substring_or_duplicate():
    from tools.gate_c_strict import strict
    gt = [dict(image_id='a', label='notebook', aliases=['spiral book'], bbox_xyxy=[0,0,10,10])]
    preds = [dict(image_id='a',label=l,confidence=.9,bbox_xyxy=[0,0,10,10])
             for l in ['book','Spiral Book','notebook']]
    r = strict(preds,gt)
    assert r['matched']==[0] and r['unmatched']==1 and r['ignored']==1


def test_no_credit_for_wrong_frame_or_small_overlap():
    from tools.gate_c_strict import strict
    gt = [dict(image_id='a',label='wallet',aliases=[],bbox_xyxy=[0,0,10,10])]
    preds = [dict(image_id='b',label='wallet',confidence=.9,bbox_xyxy=[0,0,10,10]),
             dict(image_id='a',label='wallet',confidence=.7,bbox_xyxy=[0,0,4,10])]
    assert strict(preds,gt)['pooled_ap50']==0


def test_fg_does_not_discard_other_images():
    import torch
    import numpy as np
    from PIL import Image
    from tools.gate_c_fg import FG
    fg=FG('cpu')
    class Processor:
        def __call__(self, images, **kwargs):
            self.vec=torch.tensor([[float(images.width),1.]])
            return self

        def to(self, device):
            return dict(x=self.vec)

    class Encoder:
        def get_image_features(self,x):
            return x
    fg.processor=Processor()
    fg.model=Encoder()
    out=fg.encode_images([Image.new('RGB',(40,16)),Image.new('RGB',(20,16))])
    assert out.shape==(2,2) and not np.array_equal(out[0],out[1])
