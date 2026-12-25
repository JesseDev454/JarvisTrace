from tools.tapo_spatial05 import *
def run():
    ds={r['k']:r for r in load_data()}
    for (k,q),fr in targets().items():
        dest=lab/f'light{k}_{q}.json'
        if dest.exists():continue
        img=decode(ds[k],fr[0]);h,w=img.shape[:2]
        x,y,u,v=rect(fr)
        luma=cv2.cvtColor(img[y:v,x:u],cv2.COLOR_BGR2GRAY)
        save(dest,dict(fr=fr,width=w,height=h,median=float(np.median(luma))))
    print('quality',len(targets()))
if __name__=='__main__':run()
