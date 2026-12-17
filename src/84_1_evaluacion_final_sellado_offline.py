#!/usr/bin/env python3
"""F84.1: comparacion experimental de sellado en fotografias existentes.
No abre webcams, no entrena, no cambia modelos ni controla equipos.
"""
import argparse, csv, importlib.util, json, zipfile
from pathlib import Path
from datetime import datetime
from collections import Counter

VIEWS=('superior','lateral'); SIDES=('izquierda','derecha')
METHODS=('F78_original','F82_adaptada','F83_transfer')
VARIANTS=('R1_original','R2_altura_70pct','R3_ancho_alto_80pct')


def load(p):
    spec=importlib.util.spec_from_file_location('f841_'+p.stem,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def inventory(base,src):
    old=load(src/'83_4_comparar_clasificadores.py')
    cap=load(src/'83_9_6_evaluacion_sellado_mesa.py')
    data=cap.inventory_zip(cap.latest(base,'fase83_9_2_muestras_cerradas','F83_9_2_'),False)
    data+=cap.inventory_zip(cap.latest(base,'fase83_9_5_muestras_abiertas','F83_9_5_'),True)
    for r in old.inventario(base/'resultados/fase83_2_validacion_mesa'):
        if r['ref'] in ('ABIERTO','CERRADO'):
            data.append(dict(muestra=r['sesion']+'_'+r['muestra'],conjunto='F83.2',vista=r['v'],real=r['ref'],im=r['im'],sha256=r['sha']))
    assert len(data)==36 and len({r['sha256'] for r in data})==36, 'Inventario incompleto o duplicado'
    assert Counter((r['vista'],r['real']) for r in data)==Counter({(v,y):9 for v in VIEWS for y in ('ABIERTO','CERRADO')}), 'Clases incompatibles'
    for r in data:
        assert r['muestra']!='A005'
    print('[INVENTARIO] 18 pares; 36 fotos; 9 abiertos y 9 cerrados por vista; A005 excluida',flush=True)
    return data


def regions(q,variant):
    if q is None or variant==VARIANTS[0]:return q
    x,y,X,Y=q; dx=0 if variant==VARIANTS[1] else .10; dy=.15 if variant==VARIANTS[1] else .10
    b=(round(x+dx*(X-x)),round(y+dy*(Y-y)),round(X-dx*(X-x)),round(Y-dy*(Y-y)))
    return b if min(b[2]-b[0],b[3]-b[1])>=4 else None


def evaluate(data,diag,model):
    rows=[];boxes=[]
    for r in data:
        v=r['vista']; im=r['im']; original=diag.boxes(im,v,model.cfg,model.geom)
        for variant in VARIANTS:
            qs={l:regions(original[l],variant) for l in SIDES}; ss=model.scores(im,v,qs)
            for l in SIDES:
                q=qs[l];boxes.append(dict(muestra=r['muestra'],conjunto=r['conjunto'],vista=v,sha256=r['sha256'],recorte=variant,lado=l,x0=q[0] if q else '',y0=q[1] if q else '',x1=q[2] if q else '',y1=q[3] if q else ''))
            for m in METHODS:
                p=[ss[l][m] for l in SIDES]
                # Reuse the baseline decision definition exactly, including missing ROI handling.
                pred=diag.photo(p)
                rows.append(dict(muestra=r['muestra'],conjunto=r['conjunto'],vista=v,sha256=r['sha256'],real=r['real'],recorte=variant,metodo=m,izquierda=p[0],derecha=p[1],pred=pred))
        print('[FOTO]',r['conjunto'],r['muestra'],v,r['real'],flush=True)
    return rows,boxes


def metrics(rows):
    result=[]
    for source in ('TOTAL',*sorted({r['conjunto'] for r in rows})):
        for v in VIEWS:
            for variant in VARIANTS:
                for m in METHODS:
                    g=[r for r in rows if r['vista']==v and r['recorte']==variant and r['metodo']==m and (source=='TOTAL' or r['conjunto']==source)]
                    if not g:continue
                    c=Counter((r['real'],r['pred']) for r in g); n=len(g); na=sum(r['real']=='ABIERTO' for r in g); nc=n-na
                    tp=c['ABIERTO','ABIERTO'];tn=c['CERRADO','CERRADO'];fp=c['CERRADO','ABIERTO'];fn=c['ABIERTO','CERRADO'];rev=n-tp-tn-fp-fn
                    pct=lambda a,b:round(a/b*100,2) if b else None
                    result.append(dict(conjunto=source,vista=v,recorte=variant,metodo=m,n=n,abiertos=na,cerrados=nc,TP=tp,TN=tn,FP=fp,FN=fn,revisar=rev,exactitud_pct=pct(tp+tn,n),sensibilidad_pct=pct(tp,na),especificidad_pct=pct(tn,nc),cobertura_decision_pct=pct(n-rev,n)))
    return result


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parent.parent);ap.add_argument('--cpu',action='store_true');ap.add_argument('--inventario',action='store_true');a=ap.parse_args();base=a.base.resolve();src=Path(__file__).resolve().parent
    data=inventory(base,src)
    if a.inventario:return
    diag=load(src/'83_9_1_diagnostico_regiones_sellado_offline.py')
    model=diag.Models(base,base/diag.ORIGIN,base/diag.TRANSFER,a.cpu)
    rows,boxes=evaluate(data,diag,model);mm=metrics(rows)
    parent=base/'resultados/fase84_1_evaluacion_final_sellado';out=parent/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    write(out/'predicciones.csv',rows);write(out/'regiones.csv',boxes);write(out/'metricas.csv',mm)
    (out/'nota.json').write_text(json.dumps(dict(variantes={'R1':'caja original','R2':'recorte centrado, 70% altura original','R3':'recorte centrado, 80% ancho y altura originales'},umbral=.5,exclusion='A005; A003 solo etiqueta de foto',limites='Comparacion exploratoria retrospectiva de individuales conocidos. No prueba independiente de seleccion; independencia fisica entre sesiones no confirmada. No mide hermeticidad, rechazo fisico ni cumplimiento URS. No cambia configuraciones existentes. Recortes menores no garantizan eliminar fondo.'),ensure_ascii=False,indent=2),encoding='utf8')
    path=parent/('F84_1_'+out.name+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    for r in mm:
        if r['conjunto']=='TOTAL':print('[METRICA]',r,flush=True)
    print('[ZIP]',path,flush=True)

if __name__=='__main__':main()
