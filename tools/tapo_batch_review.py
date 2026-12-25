from tools.tapo_batch03 import *
import base64
def entries():
    keys={}
    for k,q,a,b in read(root/'results.json'):
        for x in (a,b):
            if x:keys.setdefault((k,*x),set()).add(q)
    return sorted(keys,key=lambda key:(sorted(keys[key])[0],key))
def render(ids,n=8,size=106):
    b={a['k']:a for a in read(root/'batch.json')}
    keys=entries()
    imgs=[]
    cv2.setNumThreads(1)
    for j in ids:
        k,i,t,x,y,u,v=keys[j]
        c=cv2.VideoCapture(b[k]['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        c.set(1,i);ok,img=c.read()
        assert ok and abs(c.get(0)/1000-t)<.001
        c.release()
        dx=max(14,(u-x)//8);dy=max(14,(v-y)//8)
        cv2.rectangle(img,(x,y),(u-1,v-1),(0,208,210),max(1,(u-x)//200))
        a=img[max(0,y-dy):v+dy,max(0,x-dx):u+dx]
        f=size/max(a.shape[:2])
        z=cv2.resize(a,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
        o=np.zeros((size+18,size+1,3),np.uint8)
        o[18:18+z.shape[0],:z.shape[1]]=z
        cv2.putText(o,str(j),(3,14),0,.45,(255,255,255),1)
        imgs.append(o)
    while len(imgs)%n:imgs.append(np.zeros_like(o))
    sheet=np.vstack([np.hstack(imgs[i:i+n]) for i in range(0,len(imgs),n)])
    print(base64.b64encode(cv2.imencode('.jpg',sheet)[1]).decode())
