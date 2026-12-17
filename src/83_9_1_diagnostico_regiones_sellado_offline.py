#!/usr/bin/env python3
"""F83.9.1: inspeccion de regiones de sellado en fotografias guardadas.
Sin camaras, entrenamiento, actuadores ni modificaciones de modelos.
Genera HTML y CSV; no certifica hermeticidad ni valida un proceso industrial.
"""
import argparse, csv, hashlib, html, importlib.util, json, math
from datetime import datetime
from pathlib import Path
from collections import Counter
import cv2
import numpy as np

VIEWS=('superior','lateral'); SIDES=('izquierda','derecha')
METHODS=('F78_original','F82_adaptada','F83_transfer')
LABELS=['cerrado_visual','abierto_visible']
ORIGIN='resultados/fase78_1_candidatos_sellado/20261214_025543_847761'
TRANSFER='resultados/fase83_8_1_transfer_offline/20261215_123720_155976'
MANUAL='resultados/fase80_2_1_revision/F80_3_1_regiones_manuales.csv'

def load(p):
    s=importlib.util.spec_from_file_location('f8391_'+p.stem,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def inventory(base,manual):
    f80=load(base/'src/80_2_2_evaluar_muestras_offline.py');f83=load(base/'src/83_4_comparar_clasificadores.py')
    rr,_,_=f80.inventario(base/'resultados/fase80_2_1_revision/F80_2_1_revision_pares.csv',base/'resultados/fase80_1_fotos')
    rr=[r for r in rr if r['y'] is not None]; mm=read(manual)
    mi={(r['sha256'],r['lado']):r for r in mm}
    if len(mi)!=len(mm) or set(mi)!={(r['sha'],l) for r in rr for l in SIDES}:raise ValueError('Inventario manual incompatible')
    data=[]
    for r in rr:
        im=cv2.imread(str(r['path']))
        if im is None or im.shape!=(720,1280,3):raise ValueError('Foto F80 invalida: '+str(r['path']))
        man={}
        for l in SIDES:
            x=mi[r['sha'],l]
            if x['vista']!=r['v'] or int(x['par'])!=r['par'] or x['estado']!='seleccionado':raise ValueError('Referencia manual incompatible')
            q=tuple(int(x[k]) for k in ('x0','y0','x1','y1'));a,b,c,d=q
            if not (0<=a<c<=1280 and 0<=b<d<=720 and min(c-a,d-b)>=4):raise ValueError('ROI manual invalida')
            man[l]=q
        data.append(dict(conjunto='F80',id=f'par_{r["par"]:02}',v=r['v'],sha=r['sha'],im=im,real=max(r['y'].values()),y=r['y'],manual=man))
    for r in f83.inventario(base/'resultados/fase83_2_validacion_mesa'):
        if r['ref'] not in ('CERRADO','ABIERTO'):continue
        # For an open F83 photograph the exact end was not labelled.
        data.append(dict(conjunto='F83',id=r['sesion']+'_'+r['muestra'],v=r['v'],sha=r['sha'],im=r['im'],real=int(r['ref']=='ABIERTO'),y={l:None for l in SIDES},manual={}))
    if len(data)!=34 or len({r['sha'] for r in data})!=34:raise ValueError('Se esperaban 34 fotos individuales diferentes')
    return sorted(data,key=lambda r:(r['conjunto']!='F83',r['v']!='lateral',r['id']))

def state(p):return 'REVISAR' if p is None else ('ABIERTO' if p>=.5 else 'CERRADO')
def photo(ps):return 'ABIERTO' if any(state(p)=='ABIERTO' for p in ps) else ('REVISAR' if any(p is None for p in ps) else 'CERRADO')
def actual(y):return 'NO ETIQUETADO' if y is None else ('ABIERTO' if y else 'CERRADO')
def fmt(p):return 'N/E' if p is None else f'{p:.4f}'
def cut(im,q):return None if q is None else im[q[1]:q[3],q[0]:q[2]].copy()
def iou(q,m):
    if q is None or m is None:return None
    a,b,c,d=q;A,B,C,D=m
    i=max(0,min(c,C)-max(a,A))*max(0,min(d,D)-max(b,B));return i/((c-a)*(d-b)+(C-A)*(D-B)-i)

def boxes(im,v,cfg,geom):
    c=cfg[v];h,w=im.shape[:2];raw=geom.rojo(im,c['localizador']) or {};out={}
    for l in SIDES:
        q=raw.get(l)
        if q is not None:
            b=np.asarray(q,float);q=geom.clip(b+np.asarray(c['margenes'][l])*np.tile(b[2:]-b[:2],2),w,h)
        out[l]=None if q is None or min(q[2]-q[0],q[3]-q[1])<4 else tuple(q)
    return out

class Models:
    def __init__(self,base,origin,transfer,cpu):
        import torch
        from torch import nn
        from torchvision import models,transforms
        self.torch=torch;self.dev=torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')
        self.prep=load(base/'src/77_3_evaluar_recortes_automaticos.py');self.canon=load(base/'src/76_1_preparar_dataset_sellado.py').canonical
        self.geom=load(base/'src/77_1_localizar_sellos_offline.py');self.adapt=load(base/'src/83_4_comparar_clasificadores.py').adapt
        self.tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        cfg=json.loads((origin/'configuracion.json').read_text(encoding='utf-8'))
        if cfg['clases']!=LABELS or cfg['normalizacion_iluminacion'] is not False or cfg['umbral_cnn']!=.5:raise ValueError('Configuracion F78 incompatible')
        self.cfg=cfg['vistas'];self.nets={}
        for v in VIEWS:
            c=self.cfg[v]
            if c['localizador']!=('rojo_completo' if v=='superior' else 'rojo_sin_franja20') or c['ajuste']!='amplio80':raise ValueError('Localizador incompatible')
            for l in SIDES:
                b=np.asarray(c['margenes'][l],float)
                if b.shape!=(4,) or not np.isfinite(b).all():raise ValueError('Margen invalido')
            for name,path in [('F78_original',origin/(v+'_cnn.pt')),('F83_transfer',transfer/(v+'_cnn_candidato.pt'))]:
                cp=torch.load(path,map_location='cpu',weights_only=True)
                if cp['vista']!=v or cp['clases']!=LABELS:raise ValueError('Checkpoint incompatible: '+str(path))
                if name=='F78_original' and (cp['modelo']!=c['cnn'] or cp['modo']!='original'):raise ValueError('F78 incompatible')
                if name=='F83_transfer' and (cp['modelo']!='F83_8_1_transfer_offline' or cp['modo']!='investigacion' or cp['entrada']!='RGB 224 letterbox 124/116/104 ImageNet; canon F76.1'):raise ValueError('F83 incompatible')
                net=models.mobilenet_v3_small(weights=None);net.classifier[-1]=nn.Linear(net.classifier[-1].in_features,2)
                net.load_state_dict(cp['state_dict'],strict=True);self.nets[v,name]=net.to(self.dev).eval()
        print('[DISPOSITIVO]',self.dev,flush=True)
    def scores(self,im,v,qs):
        out={l:{m:None for m in METHODS} for l in SIDES};valid=[l for l in SIDES if qs.get(l) is not None]
        if not valid:return out
        x=self.torch.stack([self.prep.preprocess(cut(im,qs[l]),self.canon,l,self.tf) for l in valid]).to(self.dev)
        with self.torch.inference_mode():
            for m in ('F78_original','F83_transfer'):
                pp=self.nets[v,m](x).softmax(1)[:,1].cpu().tolist()
                for l,p in zip(valid,pp):
                    if not math.isfinite(p):raise ValueError('Puntuacion no finita')
                    out[l][m]=p
        for l in valid:out[l]['F82_adaptada']=self.adapt(v,out[l]['F78_original'])
        return out
    def analyze(self,r):
        qs=boxes(r['im'],r['v'],self.cfg,self.geom)
        return qs,self.scores(r['im'],r['v'],qs),self.scores(r['im'],r['v'],r['manual']) if r['manual'] else None

def saveimg(path,im):
    if im is None:return False
    h,w=im.shape[:2];s=min(1,1000/max(h,w))
    if s<1:im=cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,93]):raise IOError(path)
    return True

def report(out,data,model):
    out.mkdir(parents=True,exist_ok=False);(out/'imagenes').mkdir();rows=[];photos=[];cards=[]
    for i,r in enumerate(data,1):
        qs,ss,ms=model.analyze(r);im=r['im'];annot=im.copy();key=f'{i:02}_{r["conjunto"]}_{r["v"]}'
        for l in SIDES:
            for q,col in ((r['manual'].get(l),(70,210,90)),(qs[l],(0,205,255))):
                if q is not None:cv2.rectangle(annot,q[:2],(q[2]-1,q[3]-1),col,4)
        saveimg(out/'imagenes'/(key+'_original.jpg'),im);saveimg(out/'imagenes'/(key+'_cajas.jpg'),annot)
        def img(s,alt):return f'<img src="imagenes/{key}_{s}.jpg" alt="{alt}" loading="lazy">'
        pred={m:photo([ss[l][m] for l in SIDES]) for m in METHODS};selected='F83_transfer' if r['v']=='superior' else 'F82_adaptada'
        real=actual(r['real']);error=pred[selected]!=real
        for m in METHODS:
            photos.append(dict(conjunto=r['conjunto'],id=r['id'],vista=r['v'],sha256=r['sha'],metodo=m,real=real,pred=pred[m],acierto=int(pred[m]==real)))
        parts=[]
        for l in SIDES:
            q=qs[l];man=r['manual'].get(l); overlap=iou(q,man);sc=ss[l];manual_sc=ms[l] if ms else {m:None for m in METHODS}
            for mode,coord,values in [('auto',q,sc),('manual',man,manual_sc)]:
                if mode=='manual' and not ms:continue
                for m in METHODS:
                    rows.append(dict(conjunto=r['conjunto'],id=r['id'],vista=r['v'],sha256=r['sha'],lado=l,recorte=mode,metodo=m,real_extremo=actual(r['y'][l]),real_foto=real,x0=coord[0] if coord else None,y0=coord[1] if coord else None,x1=coord[2] if coord else None,y1=coord[3] if coord else None,iou_auto_manual=overlap,puntuacion=values[m],pred=state(values[m])))
            aimg=img(l+'_auto','Recorte automatico') if saveimg(out/'imagenes'/(key+'_'+l+'_auto.jpg'),cut(im,q)) else '<p>ROI no localizada</p>'
            mimg=img(l+'_manual','Recorte manual') if saveimg(out/'imagenes'/(key+'_'+l+'_manual.jpg'),cut(im,man)) else '<p>Sin referencia manual</p>'
            table=''.join(f'<tr><td>{m}</td><td>{fmt(sc[m])} · {state(sc[m])}</td><td>{fmt(manual_sc[m])}</td></tr>' for m in METHODS)
            parts.append(f'<section><h3>{l.capitalize()} — referencia: {actual(r["y"][l])}</h3><div class="grid"><div>Automatico{aimg}</div><div>Manual{mimg}</div></div><p>IoU auto/manual: {fmt(overlap)}</p><table><tr><th>Modelo</th><th>Automatico</th><th>Manual (score)</th></tr>{table}</table></section>')
        status='DISCREPANCIA' if error else 'COINCIDE'
        preds=' | '.join(f'{m}: {pred[m]}' for m in METHODS)
        cards.append((r['conjunto']!='F83',not error,r['v']!='lateral',f'<article class="{"error" if error else "ok"}"><h2>{r["conjunto"]} · {html.escape(r["id"])} · {r["v"]}</h2><p><b>Referencia foto: {real} | Candidato actual: {pred[selected]} | {status}</b></p><p>{preds}</p><div class="grid"><div>Original{img("original","Original")}</div><div>Amarillo: automatico / verde: manual{img("cajas","Regiones")}</div></div><div class="grid">{"".join(parts)}</div><small>SHA256: {r["sha"]}</small></article>'))
        print('[FOTO]',i,len(data),r['conjunto'],r['v'],r['id'],real,pred[selected],flush=True)
    write(out/'regiones.csv',rows);write(out/'predicciones_foto.csv',photos)
    summary=[]
    for c in ('F83','F80'):
        for v in VIEWS:
            for m in METHODS:
                g=[r for r in photos if (r['conjunto'],r['vista'],r['metodo'])==(c,v,m)]
                if not g:continue
                n=len(g);co=Counter((r['real'],r['pred']) for r in g);ok=sum(r['acierto'] for r in g)
                summary.append(dict(conjunto=c,vista=v,metodo=m,n=n,aciertos=ok,FP=co['CERRADO','ABIERTO'],FN=co['ABIERTO','CERRADO'],revisar=sum(r['pred']=='REVISAR' for r in g),exactitud_pct=round(100*ok/n,2)))
    write(out/'resumen.csv',summary)
    head='<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>F83.9.1 Diagnostico sellado</title><style>body{background:#14191f;color:#e5edf4;font:16px system-ui;margin:24px auto;max-width:1450px;padding:0 16px}article{border:1px solid #536170;border-left:6px solid #48b883;background:#202934;padding:16px;margin:20px 0;border-radius:8px}.error{border-left-color:#eaa752}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}img{display:block;width:100%;height:220px;object-fit:contain;background:#111820;margin-top:6px}section img{height:180px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #4d5b6b;padding:7px;text-align:left}small{overflow-wrap:anywhere;color:#b6c3cc}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style>'
    top='<h1>F83.9.1 | Diagnostico visual de sellado</h1><p>34 fotografias individuales guardadas. F83: conjunto ya explorado, no validacion independiente definitiva. F80: el candidato final fue ajustado con estas fotos; resultados descriptivos, no validacion cruzada. Sellado evaluado condicionado a individuales de referencia. Las puntuaciones no certifican hermeticidad. Umbral fijo 0.5. No se cambian modelos ni umbrales.</p><p>F83: sin etiquetas por extremo. F80: los recortes manuales son referencias visuales, no prueba de causa. IoU mide solapamiento geometrico (0 a 1).</p><h2>Resumen por fotografia (recorte automatico)</h2>'
    cols=list(summary[0]);tab='<table><tr>'+''.join(f'<th>{k}</th>' for k in cols)+'</tr>'+''.join('<tr>'+''.join(f'<td>{r[k]}</td>' for k in cols)+'</tr>' for r in summary)+'</table>'
    (out/'index.html').write_text(head+top+tab+''.join(x[3] for x in sorted(cards,key=lambda x:x[:3]))+'</html>',encoding='utf-8')
    print('[OK]',out/'index.html',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent.parent);p.add_argument('--modelos',type=Path);p.add_argument('--transfer',type=Path);p.add_argument('--manual',type=Path);p.add_argument('--cpu',action='store_true');p.add_argument('--comprobar',action='store_true');a=p.parse_args()
    base=a.base.resolve();data=inventory(base,a.manual or base/MANUAL);model=Models(base,a.modelos or base/ORIGIN,a.transfer or base/TRANSFER,a.cpu)
    if a.comprobar:
        for v in VIEWS:
            r=next(r for r in data if r['v']==v);q,s,_=model.analyze(r);print('[PRUEBA]',v,q,s)
        print('[OK] Inventario y modelos comprobados; sin escritura.');return
    out=base/'resultados/fase83_9_1_diagnostico_sellado'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');report(out,data,model)

if __name__=='__main__':main()
