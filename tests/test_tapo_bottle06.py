from tools.tapo_bottle06 import conflict,hold

def test_contrast_needs_strength_and_margin():
    assert not conflict([.1,.79])
    assert not conflict([.95,.99])
    assert conflict([.2,.8])

def test_single_view_cannot_remove_a_result():
    assert not hold([[.2,.97],[.98,.1]],'both')
    assert not hold([[.98,.1],[.2,.97]],'both')

def test_fabric_and_baseline():
    scores=[[.22,.99],[.62,.99]]
    assert hold(scores,'both')
    assert not hold(scores,'prior')

def test_ambiguous_bottle_with_supporting_context():
    assert not hold([[.38,.73],[.98,.65]],'both')
