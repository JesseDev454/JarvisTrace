from tools.tapo_rules import select,device_ok,additional_ok

def test_tablet_veto_and_closed_laptop_no_new_acceptance():
    a={'before':{'i':6}}
    assert select('laptop',a,{'laptop':{'pair':[.8,.92]}},'combined') is None
    assert select('laptop',a,{'laptop':{'pair':[.96,.7]}},'combined')==a['before']
    assert select('laptop',{'before':None},{},'combined') is None
    assert not device_ok([.5,.5])

def test_second_frame_needs_strong_and_distinct_evidence():
    assert additional_ok('chair',[.95,.01])
    assert not additional_ok('chair',[.98,.97])
    assert not additional_ok('backpack',[.8,.01])
    a={'before':None,'test':{'i':30,'box':[1,2,33,55]}}
    assert select('chair',a,{'chair':{'pair':[.95,.01]}},'combined')==a['test']
    assert select('chair',a,{'chair':{'pair':[.83,.01]}},'combined') is None
    assert select('chair',a,{},'devices') is None

def test_preserve_event_and_keep_unscored_empty():
    a={'before':{'i':100},'plain':{'i':20}}
    assert select('water bottle',a,{},'no_penalty')['i']==20
    assert select('water bottle',a,{},'combined')['i']==100
    assert select('acoustic guitar',{'before':None},{},'combined') is None
