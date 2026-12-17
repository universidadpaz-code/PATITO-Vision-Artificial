#!/usr/bin/env python3
"""F84.4: demostracion educativa con webcams independientes sobre mesa.
Solo observacion de muestras quietas, sin maquinaria, PLC, actuadores,
seguimiento ni conteo de productos. Fotogramas en RAM, CSV de evaluaciones.
"""
import argparse
import importlib.util
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import time
import math
import cv2
import numpy as np

SRC=Path(__file__).resolve().parent
WIN='RIKITOS | F84.4 | Mesa independiente'
VIEWS=('superior','lateral')
SIDES=('izquierda','derecha')

def load(name):
    path=SRC/name
    if not path.is_file():raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location('f844_'+path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Modelos:
    def __init__(self,root,cpu,old,diag,rec):
        self.old=old.Modelos(root,root/old.CANDIDATO,cpu)
        self.diag=diag;self.rec=rec
    def infer(self,v,im):
        m=self.old.m;rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        # Identical letterbox and normalization as the original PNG route,
        # but the current image is never written to a file.
        with m.torch.inference_mode():
            if v=='superior':
                x=m.prep.preparar(rgb,m.tf).unsqueeze(0).to(m.device)
                pp=float(m.nets[1](x).softmax(1)[0,1].item())
                if not math.isfinite(pp):raise ValueError('DL1: puntuacion invalida')
                p=int(pp>=.5)
            else:
                d=m.dobles
                x=d.f714.preparar(rgb,d.tf).unsqueeze(0).to(d.device)
                logits=d.net(x)
                if not m.torch.isfinite(logits).all():raise ValueError('DL3: puntuacion invalida')
                p=int(logits.argmax(1).item())
            if p==1:return 'DOBLE',[None,None]
            visor=m.visor
            boxes=self.diag.boxes(im,v,visor.cfg,visor.g)
            if v=='lateral':boxes={l:self.rec.regions(boxes[l],self.rec.VARIANTS[2]) for l in SIDES}
            valid=[l for l in SIDES if boxes[l] is not None];ss={l:None for l in SIDES}
            if valid:
                xx=m.torch.stack([visor.e.preprocess(self.diag.cut(im,boxes[l]),visor.d.canonical,l,visor.tf) for l in valid]).to(visor.dev)
                probs=visor.redes[v](xx).softmax(1)[:,1].cpu().tolist()
                for l,q in zip(valid,probs):
                    if not math.isfinite(q):raise ValueError('Sellado: puntuacion invalida')
                    ss[l]=m.ref.adapt(v,q) if v=='lateral' else q
        scores=[ss[l] for l in SIDES]
        return self.diag.photo(scores),scores

def evaluate(model,frames,stamp,base):
    t=time.perf_counter();states=[];scores=[];reds=[]
    keys={k:getattr(base,k) for k in ('CERRADO','ABIERTO','DOBLE','REVISAR','FONDO')}
    for v,im in zip(VIEWS,frames):
        r=base.red_fraction(im) if im is not None else 0.
        if im is None:label,ss='REVISAR',[None,None]
        elif r<.02:label,ss='FONDO',[None,None]
        else:label,ss=model.infer(v,im)
        states.append(keys[label]);scores.append(ss);reds.append(r)
    return states,scores,reds,(time.perf_counter()-t)*1000,stamp

def setup():
    old=load('83_8_3_demo_mesa_modelos_candidatos.py')
    base,orig=old.panel_setup(load('82_3_8_interfaz_estadisticas_mesa.py'))
    def panel(frames,states,scores,reds,fps,ms,age,reg,busy=False,error=''):
        out=orig(frames,states,scores,reds,fps,ms,age,reg,busy,error)
        def txt(s,x,y,scale=.48,col=(235,235,235)):
            cv2.putText(out,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,col,1,cv2.LINE_AA)
        out[:43]=27;txt('RIKITOS | F84.4 | DEMOSTRACION DE MESA INDEPENDIENTE',16,29,.70)
        for i,label in enumerate(('DL1 p2 | F83 R1','DL3 | F82 R3')):
            x=16+i*522;out[530:560,x:x+510]=27
            s=' / '.join('N/E' if z is None else f'{z:.3f}' for z in scores[i]);txt(label+' | I/D: '+s,x+3,545)
        out[795:840]=27
        txt('Fotogramas en RAM | '+('Procesando' if busy else 'Ultima evaluacion')+' | S: CSV | Q/ESC: salir',16,807)
        txt('Muestras quietas en mesa independiente. Conteos de evaluaciones, no productos. Sin control de equipos.',16,827,.45,(175,175,175))
        return out
    return old,base,panel

def live(root,model,base,panel,indices):
    cammod=load('81_2_1_visor_usb_mesa.py');cams=[];ex=ThreadPoolExecutor(max_workers=1);future=None
    reg=base.Registro();path=root/'resultados/fase84_4_demo_mesa'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_evaluaciones.csv')
    last=time.perf_counter();last_submit=-1.;fps=0.;latest=None;err=''
    try:
        for idx in indices:cams.append(cammod.open_cam(idx))
        cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1440,840)
        print('[MODO] Mesa independiente; muestras quietas. Sin guardado de imagenes. S: CSV. Q: salir.',flush=True)
        while True:
            frames=[im if ok and im is not None and im.size else None for ok,im in [c.read() for c in cams]]
            now=time.perf_counter();rate=1/max(now-last,1e-6);last=now;fps=rate if fps==0 else .9*fps+.1*rate
            if future is not None and future.done():
                try:latest=future.result();reg.add(latest[0],latest[3]);err=''
                except Exception as e:latest=None;err=str(e);print('[ERROR]',err,flush=True)
                future=None
            if future is None and now-last_submit>=.5:
                future=ex.submit(evaluate,model,[im.copy() if im is not None else None for im in frames],now,base);last_submit=now
            if latest is None:states=[base.REVISAR]*2;scores=[[None,None]]*2;reds=[0.,0.];ms=age=0.
            else:states,scores,reds,ms,stamp=latest;age=max(0,time.perf_counter()-stamp)
            # Do not show stale decisions as valid after a missing image.
            states=list(states);scores=[list(s) for s in scores]
            for i,im in enumerate(frames):
                if im is None or age>2:states[i]=base.REVISAR;scores[i]=[None,None]
            cv2.imshow(WIN,panel(frames,states,scores,reds,fps,ms,age,reg,future is not None,err))
            k=cv2.waitKey(1)&255
            if k in (ord('s'),ord('S')):print('[CSV]',reg.save(path),flush=True)
            if k in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:break
    finally:
        for c in cams:c.release()
        cv2.destroyAllWindows();ex.shutdown(wait=True,cancel_futures=True)
        if reg.rows:print('[CSV]',reg.save(path),flush=True)

def selftest(base,panel,rec):
    assert rec.regions((0,0,100,200),rec.VARIANTS[2])==(10,20,90,180)
    class Fake:
        def infer(self,v,im):return ('CERRADO',[.2,.3]) if v=='superior' else ('ABIERTO',[.2,.7])
    a=np.zeros((720,1280,3),np.uint8);b=a.copy();b[100:500,100:500]=(0,0,255)
    r=evaluate(Fake(),[b,b],time.perf_counter(),base);assert r[0]==[base.CERRADO,base.ABIERTO]
    assert evaluate(Fake(),[a,None],0.,base)[0]==[base.FONDO,base.REVISAR]
    reg=base.Registro();reg.add(r[0],r[3]);assert reg.counts[base.REVISAR]==1
    assert panel([b,b],*r[:3],15,r[3],.5,reg,True).shape==(840,1440,3)
    print('[OK] Recorte R3, evaluacion simulada en RAM, decisiones y panel. Sin modelos reales ni webcams.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=SRC.parent);p.add_argument('--superior',type=int,default=4);p.add_argument('--lateral',type=int,default=2);p.add_argument('--cpu',action='store_true');p.add_argument('--comprobar',action='store_true');p.add_argument('--autoprueba',action='store_true');a=p.parse_args()
    old,base,panel=setup();rec=load('84_1_evaluacion_final_sellado_offline.py')
    if a.autoprueba:selftest(base,panel,rec);return
    if min(a.superior,a.lateral)<0 or a.superior==a.lateral:p.error('Indicar dos webcams independientes distintas')
    root=a.base.resolve();model=Modelos(root,a.cpu,old,load('83_9_1_diagnostico_regiones_sellado_offline.py'),rec)
    if a.comprobar:print('[OK] Checkpoints cargados; sin captura.');return
    live(root,model,base,panel,(a.superior,a.lateral))

if __name__=='__main__':main()
