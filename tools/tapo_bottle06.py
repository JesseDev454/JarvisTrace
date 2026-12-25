"""Offline policy. No grades or file-specific rules."""
def conflict(pair):
    bottle,cloth=pair
    return cloth>=.80 and cloth-bottle>.10

def hold(scores,arm):
    tight,wide=map(conflict,scores)
    return {'prior':False,'tight':tight,'context':wide,'both':tight and wide}[arm]
def run():
    from tools.tapo_fabric06 import folder,read,work,lab,digest,save
    assert all(digest(f)==h for f,h in read(folder/'freeze.json').items())
    evidence={(z['k'],tuple(z['fr'])):z['scores'] for z in map(read,folder.glob('p*.json'))}
    decisions={(a['k'],a['q']):a['arms']['combined'] for a in read(lab/'choices.json')}
    output=[]
    for k,q,z in read(work/'decisions.json'):
        fr=z['combined']
        route='empty' if not fr else 'primary' if decisions.get((k,q),'keep')=='keep' else 'review'
        choices={}
        for arm in ('prior','tight','context','both'):
            reject=route=='primary' and q in ('bottle','water bottle') and hold(evidence[k,tuple(fr)],arm)
            choices[arm]='review' if reject else route
        output.append([k,q,fr,choices])
    save(folder/'routes.json',output)
if __name__=='__main__':run()
