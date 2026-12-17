#!/usr/bin/env python3
"""Comparacion experimental de muestras quietas, webcams independientes sobre mesa.
Vista continua; cada evaluacion es manual y etiquetada. No controla equipos, no
identifica ni sigue productos, no guarda imagenes. No modifica modelos previos.
"""
import argparse, importlib.util, math, time, csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

SRC=Path(__file__).resolve().parent
WIN='RIKITOS | F84.4.8 | Muestras quietas en mesa independiente'

def load(name):
    path=SRC/name
    spec=importlib.util.spec_from_file_location('f8448_'+path.stem,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def variable(s,l):
    if not all(x is not None and math.isfinite(x) and 0<=x<=1 for x in (s,l)):
        return None,None
    a=.7*(.1+abs(s-.5));b=.3*(.1+abs(l-.5))
    w=max(.45,min(.85,a/(a+b)))
    return w,w*s+(1-w)*l

def compare(states,scores,base):
    # Keep double/type disagreement separate from the seal experiment.
    if states==[base.DOBLE,base.DOBLE]:return 'DOBLE',None,None
    if not all(k in (base.CERRADO,base.ABIERTO) for k in states):return 'REVISAR',None,None
    if not all(len(s)==2 and all(x is not None and math.isfinite(x) and 0<=x<=1 for x in s) for s in scores):return 'REVISAR',None,None
    w,p=variable(max(scores[0]),max(scores[1]))
    return ('ABIERTO' if p>=.5 else 'CERRADO'),w,p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=SRC.parent)
    ap.add_argument('--superior',type=int);ap.add_argument('--lateral',type=int)
    ap.add_argument('--cpu',action='store_true');ap.add_argument('--autoprueba',action='store_true')
    a=ap.parse_args()
    if a.autoprueba:
        w,p=variable(.19478,.69499);assert abs(w-.7622)<1e-5 and abs(p-.31373)<1e-5
        assert variable(None,.4)==(None,None)
        print('[OK] Formula F84.4.7 y puntuacion invalida.');return
    if a.superior is None or a.lateral is None or min(a.superior,a.lateral)<0 or a.superior==a.lateral:ap.error('Indica dos webcams independientes distintas.')
    f=load('84_4_RIKITOS_demo_mesa.py');old,base,panel=f.setup();reg=base.Registro()
    model=f.Modelos(a.base.resolve(),a.cpu,old,f.load('83_9_1_diagnostico_regiones_sellado_offline.py'),f.load('84_1_evaluacion_final_sellado_offline.py'))
    cammod=f.load('81_2_1_visor_usb_mesa.py');cams=[];executor=ThreadPoolExecutor(max_workers=1)
    job=None;latest=None;rows=[];fps=0.;last=time.perf_counter();error=''
    keys={base.CERRADO:'CERRADO',base.ABIERTO:'ABIERTO',base.DOBLE:'DOBLE',base.REVISAR:'REVISAR',base.FONDO:'SIN ROJO'}
    def work(ims,stamp,real):
        r=f.evaluate(model,ims,stamp,base);pred,w,p=compare(r[0],r[1],base)
        return r,ims,real,pred,w,p
    def save():
        if not rows:return
        path=a.base/'resultados/fase84_4_8_fusion_mesa'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_muestras.csv'
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf-8-sig') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        print('[CSV]',path,flush=True)
    def put(im,s,x,y,scale=.55,col=(225,225,225)):
        cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,col,1,cv2.LINE_AA)
    try:
        for idx in (a.superior,a.lateral):cams.append(cammod.open_cam(idx))
        cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1440,1050)
        print('[MODO] Mesa independiente, muestras quietas. C cerrado, A abierto, D doble, S CSV, Q salir.',flush=True)
        while True:
            frames=[im if ok and im is not None and im.size else None for ok,im in [c.read() for c in cams]]
            now=time.perf_counter();rate=1/max(now-last,1e-6);last=now;fps=rate if not fps else .9*fps+.1*rate
            if job is not None and job.done():
                try:
                    latest=job.result();r,ims,real,pred,w,p=latest;reg.add(r[0],r[3]);error=''
                    rows.append(dict(muestra=len(rows)+1,real=real,superior=keys[r[0][0]],lateral=keys[r[0][1]],s_i=r[1][0][0],s_d=r[1][0][1],l_i=r[1][1][0],l_d=r[1][1][1],fusion=pred,peso_superior=w,peso_lateral=None if w is None else 1-w,puntuacion=p,acierto=int(pred==real),ms=r[3]))
                except Exception as e:error=str(e);print('[ERROR]',error,flush=True)
                job=None
            # Original panel uses the evaluated pair (not the unrelated live frames).
            if latest is None:
                show=frames;st=[base.REVISAR]*2;sc=[[None,None]]*2;red=[0.,0.];ms=age=0.
            else:
                r,show,real,pred,w,p=latest;st,sc,red,ms,stamp=r;age=now-stamp
            img=panel(show,st,sc,red,fps,ms,age,reg,job is not None,error)
            out=np.full((1080,1440,3),27,np.uint8);out[:840]=img
            out[:43]=27;put(out,'RIKITOS | F84.4.8 | FUSION VARIABLE EXPERIMENTAL DE MESA',16,29,.70)
            out[795:840]=27;put(out,'Arriba: ultima muestra evaluada (acuerdo original) | Abajo: vista actual y candidato',16,815)
            put(out,'C: cerrado | A: abierto | D: doble | S: CSV | Q: salir',16,835,.5)
            for i,im in enumerate(frames):
                if im is not None:out[865:1034,16+i*320:316+i*320]=cv2.resize(im,(300,169))
            put(out,'Vista actual superior',16,858,.48);put(out,'Vista actual lateral',336,858,.48)
            put(out,'FUSION VARIABLE (CANDIDATO)',665,865,.66,(130,205,255))
            if latest is not None:
                color=(110,220,130) if pred==real else (100,150,255)
                put(out,f'Real: {real} | Fusion: {pred}',665,895,.66,color)
                if w is not None:put(out,f'Peso S/L: {100*w:.1f}% / {100*(1-w):.1f}% | Punt.: {p:.3f}',665,923)
                else:put(out,'Sin puntuacion de sellado aplicable.',665,923)
                put(out,f'Muestras: {len(rows)} | Aciertos: {sum(x["acierto"] for x in rows)} | Revision: {sum(x["fusion"]=="REVISAR" for x in rows)}',665,950)
                for j,label in enumerate(('CERRADO','ABIERTO','DOBLE')):
                    rr=[x for x in rows if x['real']==label];put(out,f'{label}: {sum(x["acierto"] for x in rr)}/{len(rr)}',665+j*250,980,.48)
            put(out,'Comparacion experimental; no usar para control de equipos. No verifica hermeticidad.',16,1065,.47,(180,180,180))
            cv2.imshow(WIN,out);k=cv2.waitKey(1)&255
            if k in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:break
            if k in (ord('s'),ord('S')):save()
            labels={ord('c'):'CERRADO',ord('a'):'ABIERTO',ord('d'):'DOBLE',ord('C'):'CERRADO',ord('A'):'ABIERTO',ord('D'):'DOBLE'}
            if k in labels and job is None and all(im is not None for im in frames):job=executor.submit(work,[im.copy() for im in frames],now,labels[k])
    finally:
        for c in cams:c.release()
        cv2.destroyAllWindows();executor.shutdown(wait=True,cancel_futures=True)
        save()
if __name__=='__main__':main()
