#!/usr/bin/env python3
"""F77.1: evaluación geométrica de regiones de sellado en fotografías almacenadas.
No usa cámaras, equipos ni modelos de clasificación; no modifica fuentes.
"""
import argparse, csv, hashlib, json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

LADOS=('izquierda','derecha')
METODOS=('plantilla_train','rojo_completo','rojo_sin_franja20','rojo_central')

def leer(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def escribir(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ultima(base,carpeta,nombre):
    return sorted((base/'resultados'/carpeta).glob('*/'+nombre))[-1]
def clip(q,w,h):
    a,b,c,d=map(lambda x:int(round(x)),q); a=max(0,a);b=max(0,b);c=min(w,c);d=min(h,d)
    return (a,b,c,d) if c>a and d>b else None

def leer_im(base,r):
    p=(base/r['archivo']).resolve()
    if not p.is_relative_to(base/'dataset_prototipo'):raise ValueError(f'Ruta no permitida: {p}')
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError(f'Hash cambiado: {p}')
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(f'Imagen ilegible: {p}')
    return im

def cargar(base,registro,part):
    rr=leer(registro); pp=leer(part); refs={(r['sha256'],r['lado']):r for r in rr}; splits={(r['sha256'],r['lado']):r for r in pp}
    if len(refs)!=len(rr) or len(splits)!=len(pp) or set(refs)!=set(splits):raise ValueError('Regiones duplicadas o particiones incompatibles')
    fotos=defaultdict(dict); dims={}
    for k,r in refs.items():
        p=splits[k]; fold=int(p['pliegue'])
        if r['vista'] not in ('superior','lateral') or r['lado'] not in LADOS or fold not in (1,2,3) or any(r[c]!=p[c] for c in ('vista','etiqueta')):raise ValueError(f'Referencia incompatible: {k}')
        fotos[k[0]][k[1]]=dict(r,pliegue=fold,grupo=p['grupo'])
    group_folds=defaultdict(set)
    for sha,g in fotos.items():
        if set(g)!=set(LADOS):raise ValueError('Falta lado')
        l,d=(g[s] for s in LADOS)
        if any(l[c]!=d[c] for c in ('vista','archivo','pliegue','grupo')):raise ValueError('Foto dividida entre grupos')
        group_folds[(l['vista'],l['grupo'])].add(l['pliegue'])
        im=leer_im(base,l); h,w=im.shape[:2]; dims[sha]=(w,h)
        for r in g.values():
            q=tuple(int(r[c]) for c in ('x0','y0','x1','y1'))
            if clip(q,w,h)!=q:raise ValueError('ROI manual invalida')
            r['q']=q
    if any(len(v)!=1 for v in group_folds.values()):raise ValueError('Grupo compartido entre pliegues')
    return fotos,dims

def rojo(im,metodo):
    h,w=im.shape[:2]; hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(0,65,45),(12,255,255))|cv2.inRange(hsv,(165,65,45),(179,255,255))
    if metodo=='rojo_sin_franja20':mask[:round(.20*h)]=0
    k=max(3,round(min(h,w)*.012)//2*2+1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    _,_,stats,cent=cv2.connectedComponentsWithStats(mask)
    cs=[(tuple(map(int,r)),xy) for r,xy in zip(stats[1:],cent[1:]) if r[4]>=max(35,.0007*h*w)]
    if not cs:return None
    if metodo=='rojo_central':
        # Preferencia suave por componentes próximos al centro, sin ROI manual.
        r,xy=max(cs,key=lambda t:t[0][4]/(1+4*((t[1][0]/w-.5)**2+(t[1][1]/h-.5)**2)))
        x,y,bw,bh,_=r
        # Adjuntar componentes cercanos al principal, no toda la caja roja del fondo.
        cs=[(v,z) for v,z in cs if v[4]>=.12*r[4] and x-.2*bw<=z[0]<=x+1.2*bw and y-.2*bh<=z[1]<=y+1.2*bh]
    else:
        amax=max(r[4] for r,_ in cs);cs=[(r,z) for r,z in cs if r[4]>=.12*amax]
    x=min(r[0] for r,_ in cs);y=min(r[1] for r,_ in cs)
    X=max(r[0]+r[2] for r,_ in cs);Y=max(r[1]+r[3] for r,_ in cs)
    bw,bh=X-x,Y-y
    if bw<.04*w or bh<.02*h:return None
    # Incluye margen exterior para plástico transparente; constantes exploratorias.
    return {'izquierda':clip((x-.15*bw,y-.15*bh,x+.35*bw,Y+.15*bh),w,h),
            'derecha':clip((X-.35*bw,y-.15*bh,X+.15*bw,Y+.15*bh),w,h)}

def plantilla(fotos,dims,vista,fold,lado):
    qs=[]
    for sha,g in fotos.items():
        r=g[lado];w,h=dims[sha]
        if r['vista']==vista and r['pliegue']!=fold:qs.append(np.array(r['q'])/np.array([w,h,w,h]))
    if not qs:raise ValueError('Sin referencias de entrenamiento')
    return np.median(qs,axis=0)

def medidas(q,t):
    if q is None:return (0.,0.,0.)
    a,b,c,d=q;A,B,C,D=t
    inter=max(0,min(c,C)-max(a,A))*max(0,min(d,D)-max(b,B));area=(c-a)*(d-b);ref=(C-A)*(D-B)
    return inter/(area+ref-inter),inter/ref,inter/area

def dibujar(im,g,propuestas):
    # Manual en verde, automática en amarillo; no se usan cajas manuales al predecir.
    panels=[]
    for m,qs in propuestas.items():
        out=im.copy();h,w=out.shape[:2];th=max(2,round(min(h,w)*.006))
        for lado,r in g.items():
            for q,col in [(r['q'],(70,220,70)),(qs.get(lado),(0,220,255))]:
                if q:cv2.rectangle(out,q[:2],(q[2]-1,q[3]-1),col,th)
        f=min(540/w,300/h);nw=max(1,round(w*f));nh=max(1,round(h*f));tile=np.full((330,560,3),28,np.uint8)
        tile[30:30+nh,(560-nw)//2:(560-nw)//2+nw]=cv2.resize(out,(nw,nh),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,m,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1,cv2.LINE_AA);panels.append(tile)
    return np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:])))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parent.parent);ap.add_argument('--registro',type=Path);ap.add_argument('--particiones',type=Path);ap.add_argument('--comprobar',action='store_true');a=ap.parse_args();base=a.base.resolve()
    reg=a.registro or ultima(base,'fase75_5_pixeles_sellado','caracteristicas.csv');part=a.particiones or ultima(base,'fase75_6_validacion_umbrales','particiones.csv')
    print('[REGISTRO]',reg);print('[PARTICIONES]',part);fotos,dims=cargar(base,reg,part)
    plant={(v,f,l):plantilla(fotos,dims,v,f,l) for v in ('superior','lateral') for f in (1,2,3) for l in LADOS}
    print('[FOTOS]',len(fotos),'[REGIONES]',2*len(fotos));rows=[]; ranking=[]
    if not a.comprobar:
        out=base/'resultados/fase77_1_localizacion_offline'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True);(out/'mosaicos').mkdir()
    for sha,g in fotos.items():
        r=g['izquierda'];v=r['vista'];f=r['pliegue'];w,h=dims[sha];im=leer_im(base,r)
        qs={'plantilla_train':{l:clip(plant[v,f,l]*np.array([w,h,w,h]),w,h) for l in LADOS}}
        for m in METODOS[1:]:qs[m]=rojo(im,m) or {l:None for l in LADOS}
        for m,boxes in qs.items():
            for l in LADOS:
                t=g[l]['q'];q=boxes[l];iou,cov,purity=medidas(q,t)
                rows.append(dict(vista=v,pliegue=f,sha256=sha,archivo=r['archivo'],lado=l,etiqueta=g[l]['etiqueta'],metodo=m,x0=q[0] if q else '',y0=q[1] if q else '',x1=q[2] if q else '',y1=q[3] if q else '',iou=iou,cobertura=cov,pureza_roi=purity,sin_region=int(q is None)))
        ranking.append((min(medidas(qs[m][l],g[l]['q'])[1] for m in METODOS[1:] for l in LADOS),sha))
    if a.comprobar:print('[OK] Originales, cajas, pliegues y propuestas verificados; sin escritura.');return
    resumen=[]
    for v in ('superior','lateral'):
        for m in METODOS:
            rr=[r for r in rows if r['vista']==v and r['metodo']==m];openr=[r for r in rr if r['etiqueta']=='abierto_visible']
            s=dict(vista=v,metodo=m,n=len(rr),iou_mediana=float(np.median([r['iou'] for r in rr])),cobertura_mediana=float(np.median([r['cobertura'] for r in rr])),pureza_mediana=float(np.median([r['pureza_roi'] for r in rr])),cobertura_ge90=sum(r['cobertura']>=.9 for r in rr),abiertos_cobertura_ge90=sum(r['cobertura']>=.9 for r in openr),abiertos_total=len(openr),sin_region=sum(r['sin_region'] for r in rr));resumen.append(s)
            print(f'{v:8s} {m:23s} IoU={s["iou_mediana"]:.3f} cobertura={s["cobertura_mediana"]:.3f} pureza={s["pureza_mediana"]:.3f} >=90%={s["cobertura_ge90"]}/{s["n"]} abiertos={s["abiertos_cobertura_ge90"]}/{s["abiertos_total"]} sinROI={s["sin_region"]}')
    # Priorizar defectos abiertos y casos de cobertura baja; hasta 12 por vista.
    for v in ('superior','lateral'):
        candidates=[(c,sha) for c,sha in ranking if fotos[sha]['izquierda']['vista']==v]
        candidates.sort(key=lambda t:(not any(r['etiqueta']=='abierto_visible' for r in fotos[t[1]].values()),t[0]))
        for _,sha in candidates[:12]:
            g=fotos[sha];r=g['izquierda'];w,h=dims[sha];im=leer_im(base,r);qs={m:{} for m in METODOS}
            for rr in rows:
                if rr['sha256']==sha:qs[rr['metodo']][rr['lado']]=None if rr['sin_region'] else tuple(rr[k] for k in ('x0','y0','x1','y1'))
            if not cv2.imwrite(str(out/'mosaicos'/f'{v}_{sha[:12]}.jpg'),dibujar(im,g,qs)):raise OSError('No se pudo guardar mosaico')
    escribir(out/'regiones.csv',rows);escribir(out/'metricas.csv',resumen)
    (out/'resumen.json').write_text(json.dumps({'fotos':len(fotos),'regiones':2*len(fotos),'metricas':resumen,'nota':'Comparacion geometrica interna. Plantilla usa solo otros pliegues; HSV fijo exploratorio. Pureza = fraccion de propuesta dentro de ROI manual, no segmentacion de material. No clasifica sellos ni prueba hermeticidad.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('[OK]',out)
if __name__=='__main__':main()
