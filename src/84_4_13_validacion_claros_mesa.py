#!/usr/bin/env python3
"""F84.4.13. Comparacion academica de muestras quietas sobre mesa independiente.
Cada evaluacion es manual y etiquetada. No guarda fotos, controla equipos,
identifica productos en movimiento ni certifica hermeticidad.
"""
import argparse, csv, hashlib, importlib.util, json, math, time
from pathlib import Path
from datetime import datetime
from collections import Counter
import cv2
import numpy as np

SRC=Path(__file__).resolve().parent
VIEWS=('superior','lateral'); SIDES=('izquierda','derecha')
LABELS=('CERRADO','ABIERTO','DOBLE')
ORIGIN='resultados/fase78_1_candidatos_sellado/20261214_025543_847761'
PARAMS='F84_4_13_clasificador_sellado.json'

def load(name):
    p=SRC/name;s=importlib.util.spec_from_file_location('f84413_'+p.stem,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def logistic(x):
    return 1/(1+math.exp(-max(-700.,min(700.,float(x)))))

def score(f,h):
    x=np.concatenate([f.mean(0),f.max(0)]).astype(float)
    a,b,c=[np.asarray(h[k],float) for k in ('mean','scale','coef')]
    if x.shape!=a.shape or a.shape!=b.shape or a.shape!=c.shape or np.any(b<=0) or not all(np.isfinite(z).all() for z in (x,a,b,c)):
        raise ValueError('Caracteristicas incompatibles')
    return logistic(((x-a)/b)@c+h['intercept'])

class Candidate:
    def __init__(self,root,params,cpu):
        import torch
        from torchvision import models,transforms
        self.torch=torch;self.dev=torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')
        if self.dev.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
        self.h=json.loads(params.read_text(encoding='utf8'))
        if self.h['version']!='F84.4.11' or self.h['clases']!=['CERRADO','ABIERTO']:raise ValueError('Parametros incorrectos')
        self.h=self.h['heads'];self.diag=load('83_9_1_diagnostico_regiones_sellado_offline.py');self.rec=load('84_1_evaluacion_final_sellado_offline.py')
        self.geom=load('77_1_localizar_sellos_offline.py');self.cfg=json.loads((root/ORIGIN/'configuracion.json').read_text())['vistas'];self.nets={}
        self.tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        for v,variant in zip(VIEWS,(self.rec.VARIANTS[0],self.rec.VARIANTS[2])):
            h=self.h[v];p=root/ORIGIN/(v+'_cnn.pt')
            if h['recorte']!=variant or hashlib.sha256(p.read_bytes()).hexdigest()!=h['sha_modelo']:raise ValueError('Modelo original o recorte no coincide: '+v)
            if any(len(h[k])!=1152 for k in ('mean','scale','coef')):raise ValueError('Dimension incorrecta')
            cp=torch.load(p,map_location='cpu',weights_only=True);net=models.mobilenet_v3_small(weights=None)
            net.classifier[-1]=torch.nn.Linear(net.classifier[-1].in_features,2);net.load_state_dict(cp['state_dict'],strict=True);self.nets[v]=net.to(self.dev).eval()
    def predict(self,im,v):
        from PIL import Image,ImageOps
        qs=self.diag.boxes(im,v,self.cfg,self.geom);crops=[]
        for l in SIDES:
            q=self.rec.regions(qs[l],self.h[v]['recorte'])
            if q is None:return None
            crop=im[q[1]:q[3],q[0]:q[2]]
            if min(crop.shape[:2])<4:return None
            if l=='derecha':crop=cv2.flip(crop,1)
            hh,ww=crop.shape[:2];s=min(1.,320/max(hh,ww))
            if s<1:crop=cv2.resize(crop,(max(4,round(ww*s)),max(4,round(hh*s))),interpolation=cv2.INTER_AREA)
            pil=ImageOps.contain(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),(224,224),Image.Resampling.BILINEAR)
            can=Image.new('RGB',(224,224),(124,116,104));can.paste(pil,((224-pil.width)//2,(224-pil.height)//2));crops.append(self.tf(can))
        n=self.nets[v]
        with self.torch.inference_mode():f=n.avgpool(n.features(self.torch.stack(crops).to(self.dev))).flatten(1).cpu().numpy()
        return score(f,self.h[v])

def evaluate_pair(frames,oldmodel,base,oldscript,new,f):
    start=time.perf_counter();r=f.evaluate(oldmodel,frames,start,base);st,ss=r[:2];before,_,_=oldscript.compare(st,ss,base)
    pp=[None,None];w=p=None;after='REVISAR'
    if st==[base.DOBLE,base.DOBLE]:after='DOBLE'
    elif all(k in (base.ABIERTO,base.CERRADO) for k in st):
        pp=[new.predict(im,v) for im,v in zip(frames,VIEWS)]
        w,p=oldscript.variable(*pp)
        if p is not None:after='ABIERTO' if p>=.5 else 'CERRADO'
    names={getattr(base,k):k for k in ('ABIERTO','CERRADO','DOBLE','REVISAR','FONDO')}
    return dict(superior_anterior=names[st[0]],lateral_anterior=names[st[1]],fusion_anterior=before,p_superior_nuevo=pp[0],p_lateral_nuevo=pp[1],peso_superior=w,p_fusion_nueva=p,fusion_nueva=after,ms=1000*(time.perf_counter()-start))

def save(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    tmp.replace(path)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=SRC.parent);ap.add_argument('--superior',type=int);ap.add_argument('--lateral',type=int);ap.add_argument('--cpu',action='store_true');ap.add_argument('--comprobar',action='store_true');a=ap.parse_args();root=a.base.resolve()
    new=Candidate(root,root/'modelos'/PARAMS,a.cpu)
    f=load('84_4_RIKITOS_demo_mesa.py');old,base,_=f.setup();oldmodel=f.Modelos(root,a.cpu,old,f.load('83_9_1_diagnostico_regiones_sellado_offline.py'),f.load('84_1_evaluacion_final_sellado_offline.py'));oldscript=load('84_4_8_RIKITOS_fusion_mesa.py')
    if a.comprobar:print('[OK] Modelos y parametros compatibles. Sin webcams.');return
    if a.superior is None or a.lateral is None or min(a.superior,a.lateral)<0 or a.superior==a.lateral:ap.error('Indica dos webcams independientes distintas')
    cammod=load('81_2_1_visor_usb_mesa.py');cams=[];rows=[];last=None;err='';win='RIKITOS | F84.4.13 | Muestras quietas'
    path=root/'resultados/fase84_4_13_validacion_claros'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_muestras.csv'
    def put(out,text,x,y,scale=.62,color=(230,230,230)):
        cv2.putText(out,str(text),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    def fmt(x):return 'N/E' if x is None else f'{x:.3f}'
    try:
        for idx in (a.superior,a.lateral):cams.append(cammod.open_cam(idx))
        cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1280,800)
        while True:
            frames=[im if ok and im is not None and im.size else None for ok,im in [c.read() for c in cams]]
            out=np.full((800,1280,3),27,np.uint8)
            put(out,'RIKITOS | F84.4.13 | Comparacion de clasificadores',18,32,.85)
            put(out,'Muestras quietas sobre mesa independiente | Sin almacenamiento de imagenes',18,64,.55)
            for i,im in enumerate(frames):
                x=18+i*630;put(out,VIEWS[i].upper()+' | VISTA ACTUAL',x,100)
                if im is not None:out[112:449,x:x+600]=cv2.resize(im,(600,337))
            put(out,'ULTIMA MUESTRA ETIQUETADA (no corresponde necesariamente a la vista actual)',18,480,.55,(160,210,245))
            if last:
                put(out,f'Real: {last["real"]}  |  Fusion anterior: {last["fusion_anterior"]}  |  Candidato: {last["fusion_nueva"]}',18,514,.76,(100,220,130) if last['acierto_nuevo'] else (100,140,255))
                put(out,f'Puntuaciones por foto S/L: {fmt(last["p_superior_nuevo"])} / {fmt(last["p_lateral_nuevo"])}   | Fusion: {fmt(last["p_fusion_nueva"])} | {last["ms"]:.1f} ms',18,550,.58)
                put(out,f'Peso superior: {fmt(last["peso_superior"])} | Total: {len(rows)} | Aciertos anterior/nuevo: {sum(r["acierto_anterior"] for r in rows)} / {sum(r["acierto_nuevo"] for r in rows)}',18,586,.58)
            for i,l in enumerate(LABELS):
                rr=[r for r in rows if r['real']==l];put(out,f'{l}: {len(rr)}/3 pruebas | Nuevo: {sum(r["acierto_nuevo"] for r in rr)}/{len(rr)}',18+i*420,632,.55)
            put(out,'C: cerrado  | A: abierto  | D: doble  | Q: salir  | CSV automatico por muestra',18,699,.63)
            put(out,'No usar para control de equipos. Puntuaciones no certifican hermeticidad.',18,758,.55,(180,180,180))
            if err:put(out,err[:140],18,667,.5,(100,130,255))
            cv2.imshow(win,out);k=cv2.waitKey(1)&255
            if k in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            label={ord('c'):'CERRADO',ord('a'):'ABIERTO',ord('d'):'DOBLE',ord('C'):'CERRADO',ord('A'):'ABIERTO',ord('D'):'DOBLE'}.get(k)
            if label and all(im is not None for im in frames):
                try:
                    r=evaluate_pair([im.copy() for im in frames],oldmodel,base,oldscript,new,f);last=dict(muestra=len(rows)+1,real=label,**r,acierto_anterior=int(r['fusion_anterior']==label),acierto_nuevo=int(r['fusion_nueva']==label));rows.append(last);save(path,rows);err='';print('[CSV]',path,'[MUESTRA]',last,flush=True)
                except Exception as e:err=str(e);print('[ERROR]',err,flush=True)
    finally:
        for c in cams:c.release()
        cv2.destroyAllWindows();save(path,rows)
if __name__=='__main__':main()
