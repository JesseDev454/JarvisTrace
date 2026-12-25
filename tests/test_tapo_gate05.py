from tools.tapo_rules import decision

def run(q,box,objects,median=80,others=()):
    return decision(q,[dict(b=box,objects=objects),*others],dict(height=720,median=median),[.2,.8],'combined')

def test_occupied_chair():
    box=[100,100,350,405]
    person=['person',.9,[80,50,360,481]]
    assert run('chair',box,[person])=='unsupported person region'
    assert run('chair',box,[person,['chair',.8,box]])=='keep'
    assert run('chair',box,[person,['couch',.8,box]])=='keep'
    assert run('black plastic chair',box,[person,['couch',.8,box]])!='keep'

def test_clipped_screen_review_even_with_votes():
    box=[10,600,910,720]
    hit=['laptop',.8,box]
    assert run('laptop',box,[])=='partial screen'
    assert run('laptop',box,[hit],others=[dict(b=box,objects=[hit])])=='partial screen, two votes'
    assert run('laptop',[10,550,910,700],[])=='keep'
    assert run('laptop',[10,430,320,720],[])=='keep'

def test_dark_seat():
    box=[100,100,350,405]
    assert run('chair',box,[],15)=='dark, uncorroborated seat'
    assert run('chair',box,[],16)=='keep'
    assert run('chair',box,[],5,[dict(b=box,objects=[['chair',.8,box]])])=='keep'
