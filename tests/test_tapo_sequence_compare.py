from tools.tapo_sequence_compare import ranking

def proposal(**kw):
    return dict(dict(label="laptop",base=True,mode="original",support=True,
                     static=False,conf=.8,iou=.5,scores={"laptop":{"tight":.6,"specific":.7,"distractor":.2}}),**kw)
def rank(rows,**kw):
    return ranking(rows,"laptop","laptop",**kw)

def test_specialist_requires_agreement():
    row=proposal(iou=.49,single=.5)
    assert not rank([row])
    assert rank([row],specialist=True)==[row]
    assert not rank([proposal(iou=0,single=.49)],specialist=True)

def test_reject_weak_or_ambiguous():
    assert not rank([proposal(scores={"laptop":{"tight":.50}})],contrast=True)
    assert not rank([proposal(scores={"laptop":{"tight":.9,"specific":.8,"distractor":.8}})],contrast=True)
    assert not rank([proposal(label="backpack")])

def test_eligible_and_ordered():
    old=proposal(static=True)
    alt=proposal(mode="alternate",conf=.6)
    more=proposal(mode="extra",base=False,conf=.9)
    assert rank([old,alt,more],original=True)==[old]
    assert rank([old,alt,more])==[old,alt]
    assert rank([old,alt,more],event=True,adaptive=True)==[more,alt,old]

def test_laptop_fallback_requires_center_and_neighbor():
    from tools.tapo_sequence_guard import guard
    good=proposal(i=10,context=[[9,.8,.1],[10,.8,.1],[11,.2,.1]])
    assert guard([],"laptop","laptop",[good])==[good]
    for votes in ([[9,.8,.1],[10,.2,.1],[11,.8,.1]],[[9,.8,.79],[10,.8,.1]],[[10,.8,.1]]):
        assert not guard([],"laptop","laptop",[dict(good,context=votes)])
    assert not guard([],"laptop","laptop",[dict(good,base=False)])
    assert not guard([],"laptop","laptop",[dict(good,iou=.49)])
    assert not guard([],"chair","chair",[good])

def test_margin_rejects_near_ties():
    from tools.tapo_sequence_guard import guard
    assert not guard([proposal(scores={"laptop":{"tight":.92,"specific":.9,"distractor":.89}})],"laptop","laptop")
