#!/usr/bin/env python3
"""F84.4.18: demostracion visual de mesa con tela desplazada a mano.
Conteo por paso visual separado por fondo; webcams independientes.
No controla equipos, no mide velocidad mecanica ni guarda fotografias.
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import importlib.util
from pathlib import Path
import time
import cv2
import numpy as np

SRC = Path(__file__).resolve().parent
if not (SRC/'84_4_13_validacion_claros_mesa.py').exists() and (SRC/'src'/'84_4_13_validacion_claros_mesa.py').exists():
    SRC = SRC/'src'
WIN = 'RIKITOS | F84.4.18 | Mesa independiente'
CLASSES = ('CERRADO', 'ABIERTO', 'DOBLE', 'REVISAR', 'FONDO')
COLORS = {'CERRADO': (100,220,140), 'ABIERTO': (100,100,255),
          'DOBLE': (60,170,255), 'REVISAR': (110,220,255), 'FONDO': (170,170,170)}

def load(name):
    p = SRC / name
    spec = importlib.util.spec_from_file_location('f84418_'+p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

PRODUCTOS = ('CERRADO','ABIERTO','DOBLE','REVISAR')

def etiqueta(r):
    label = 'FONDO' if r['superior_anterior']==r['lateral_anterior']=='FONDO' else r['fusion_nueva']
    return label if label in CLASSES else 'REVISAR'

def guardar_filas(rows,path):
    if not rows: return False
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    tmp.replace(path);return True

class Registro:
    """Auditoria de evaluaciones (no confundir con productos)."""
    def __init__(self): self.rows=[];self.counts=Counter()
    def add(self,r):
        label=etiqueta(r);self.counts[label]+=1
        self.rows.append(dict(evaluacion=len(self.rows)+1,fecha=datetime.now().isoformat(timespec='milliseconds'),categoria_estadistica=label,**r))
        return label
    def save(self,path): return guardar_filas(self.rows,path)

class ConteoPasos:
    """Un episodio visual = un paso candidato; requiere fondo entre envases."""
    def __init__(self, sesion, fondo_min=2):
        self.sesion=sesion;self.fondo_min=fondo_min;self.rows=[];self.counts=Counter()
        self.votos=Counter();self.secuencia=[];self.inicio=None;self.ultima=None;self.fondo=0;self.listo=False
    def add(self,label,fecha,fuente='SUPERIOR+LATERAL',resultado=None):
        if label=='FONDO':
            self.fondo+=1
            if self.fondo>=self.fondo_min:
                if self.inicio is not None: self.cerrar(fecha)
                self.listo=True
            return
        self.fondo=0
        if not self.listo and self.inicio is None: return
        if self.inicio is None:
            self.inicio=fecha;self.fuente=fuente
        label=label if label in PRODUCTOS else 'REVISAR'
        trans=False
        if resultado is not None and label=='REVISAR':
            vistas=[resultado.get('superior_anterior'),resultado.get('lateral_anterior')]
            trans=(vistas.count('FONDO')==1 and resultado.get('p_fusion_nueva') in (None,''))
        self.secuencia.append((label,trans))
        self.votos[label]+=1;self.ultima=fecha
    def cerrar(self,fecha,interrupcion=''):
        if self.inicio is None:return
        n=sum(self.votos.values());label='REVISAR';motivo=interrupcion or 'sin mayoria suficiente'
        # Solo excluir transiciones exteriores; las incertidumbres interiores permanecen.
        a,b=0,len(self.secuencia)
        while a<b and self.secuencia[a][1]:a+=1
        while b>a and self.secuencia[b-1][1]:b-=1
        utiles=Counter(k for k,_ in self.secuencia[a:b]);nu=sum(utiles.values())
        if not interrupcion and self.votos['DOBLE']:
            label='DOBLE';motivo='doble detectado y retenido durante el paso'
        elif not interrupcion and nu>=2:
            k,v=utiles.most_common(1)[0]
            if v>nu/2 and k!='REVISAR':label=k;motivo='mayoria sin transiciones exteriores'
        self.counts[label]+=1
        self.rows.append(dict(id_envase=f'{self.sesion}-{len(self.rows)+1:05d}',fecha_inicio=self.inicio,fecha_ultima_vista=self.ultima,fecha_fin=fecha,resultado=label,motivo=motivo,fuente_camaras=self.fuente,estado_paso='INTERRUMPIDO' if interrupcion else 'FINALIZADO',evaluaciones=n,votos_cerrado=self.votos['CERRADO'],votos_abierto=self.votos['ABIERTO'],votos_doble=self.votos['DOBLE'],votos_revisar=self.votos['REVISAR'],transiciones_excluidas=n-nu,evaluaciones_utiles=nu,votos_utiles_cerrado=utiles['CERRADO'],votos_utiles_abierto=utiles['ABIERTO'],votos_utiles_doble=utiles['DOBLE'],votos_utiles_revisar=utiles['REVISAR'],producto='Rikitos',modo='MESA_MANUAL'))
        self.votos.clear();self.secuencia.clear();self.inicio=None;self.ultima=None
    def invalidar(self,fecha,motivo):
        self.cerrar(fecha,motivo);self.listo=False;self.fondo=0
    def save(self,path):return guardar_filas(self.rows,path)

class MovimientoVisual:
    """Referencia visual de tela azul manual; no mide maquinaria."""
    def __init__(self):
        self.rois=[];self.manual=False;self.prev=None;self.active_until=0.
        self.validas=0;self.motivo='esperando referencia';self.dx=None
    def reset(self):
        self.prev=None;self.active_until=0.;self.validas=0;self.dx=None
    def configurar(self,im):
        self.rois=[];self.manual=False;self.reset()
        if im is None:return
        view=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        for i in range(2):
            win=f'Tela libre {i+1}: selecciona zona y ENTER (ESC cancela)'
            x,y,w,h=map(int,cv2.selectROI(win,view,showCrosshair=True,fromCenter=False));cv2.destroyWindow(win)
            if min(w,h)<20:self.rois=[];return
            self.rois.append((x,y,w,h))
        x,y,w,h=self.rois[0];X,Y,W,H=self.rois[1]
        if min(x+w,X+W)>max(x,X) and min(y+h,Y+H)>max(y,Y):self.rois=[];return
        self.manual=True
    def medir(self,im,now):
        self.validas=0;self.dx=None
        if im is None or not im.size:
            self.reset();self.motivo='imagen no disponible';return None
        view=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(view,cv2.COLOR_BGR2HSV)
        # Solo referencia de tela: no altera ROI ni umbrales del clasificador.
        blue=cv2.inRange(hsv,(95,55,25),(145,255,255))
        g=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY).astype(np.float32)
        if not self.manual:
            self.rois=[(x,y,96,48) for y in (76,132,188,244) for x in (12,116,220,324,428,532)]
        prev=self.prev;self.prev=(g,blue)
        if prev is None:self.motivo='primera referencia';return None
        oldg,oldblue=prev;shifts=[]
        for x,y,w,h in self.rois:
            m=blue[y:y+h,x:x+w];om=oldblue[y:y+h,x:x+w]
            if min(np.mean(m>0),np.mean(om>0))<.97:continue
            old=oldg[y:y+h,x:x+w].copy();cur=g[y:y+h,x:x+w].copy()
            # Quitar cambios lentos de iluminacion; conservar textura.
            old-=cv2.GaussianBlur(old,(0,0),3);cur-=cv2.GaussianBlur(cur,(0,0),3)
            if min(old.std(),cur.std())<.65:continue
            window=cv2.createHanningWindow((w,h),cv2.CV_32F)
            (dx,dy),response=cv2.phaseCorrelate(old,cur,window)
            if not np.isfinite([dx,dy,response]).all() or response<.22:continue
            shifts.append((dx,dy))
        self.validas=len(shifts)
        if len(shifts)<2:
            self.active_until=0.;self.motivo='poca textura o tela cubierta';return None
        d=np.array(shifts);dx,dy=np.median(d,axis=0);self.dx=float(dx)
        # Desplazamiento horizontal coherente entre referencias independientes.
        stationary=np.sum(np.linalg.norm(d,axis=1)<.65)
        moving=np.sum((np.abs(d[:,0]-dx)<=max(.8,abs(dx)*.5)) & (np.abs(d[:,1])<=max(1.,abs(dx)*.6)) & (np.abs(d[:,0])>=.65))
        need=max(2,int(np.ceil(.67*len(d))))
        if abs(dx)>=.65 and abs(dy)<=max(1.,abs(dx)*.6) and moving>=need:
            self.active_until=now+.4;self.motivo='desplazamiento coherente';return True
        if stationary>=need:
            self.motivo='referencia estable';return now<self.active_until
        self.active_until=0.;self.motivo='referencias no coherentes';return None

def fmt(x):return 'N/E' if x is None else f'{x:.3f}'

def panel(frames,result,age,fps,busy,error,reg,readings,mov,productos,motion_ref=None):
    out=np.full((840,1440,3),27,np.uint8)
    def put(s,x,y,scale=.56,col=(235,235,235),th=1):
        cv2.putText(out,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,col,th,cv2.LINE_AA)
    put('RIKITOS | F84.4.18 | DEMOSTRACION VISUAL',18,35,.86)
    put('Tela desplazada a mano | Webcams independientes | Sin control de equipos',18,65,.54,(180,180,180))
    for i,(v,im,reading) in enumerate(zip(('SUPERIOR','LATERAL'),frames,readings)):
        x=18+i*520;state=reading[0];bad=state in ('POCO DETALLE','POSIBLE BLOQUEO')
        lab='POSIBLE BLOQUEO' if bad else state
        color=(100,220,140) if lab=='IMAGEN DISPONIBLE' else (100,100,255) if bad or lab=='SIN IMAGEN' else (110,220,255)
        put(v,x,103,.72);put(lab,x,132,.55,color)
        if im is not None:out[144:425,x:x+500]=cv2.resize(im,(500,281))
        else:put('SIN IMAGEN',x+20,280,.75,color)
    valid=result is not None and all(im is not None for im in frames) and age<=2
    cv2.rectangle(out,(18,442),(1038,727),(40,40,40),-1)
    put('ULTIMA EVALUACION COMPLETADA',32,474,.58,(165,205,240))
    if valid:
        label='FONDO' if result['superior_anterior']==result['lateral_anterior']=='FONDO' else result['fusion_nueva']
        put('NUEVO: '+label,32,520,1.05,COLORS.get(label,(235,235,235)),2)
        put('Anterior: '+result['fusion_anterior'],32,557,.72)
        put('Vistas anteriores S/L: '+result['superior_anterior']+' / '+result['lateral_anterior'],32,589,.58)
        put('Puntuaciones nuevas S/L: '+fmt(result['p_superior_nuevo'])+' / '+fmt(result['p_lateral_nuevo'])+' | Fusion: '+fmt(result['p_fusion_nueva']),32,620,.56)
        w=result['peso_superior'];put('Pesos S/L: '+('N/E' if w is None else f'{100*w:.1f}% / {100*(1-w):.1f}%'),32,651,.56)
        put(f'Inferencia: {result["ms"]:.1f} ms | Antiguedad: {age:.2f} s',32,686,.58)
    else:put('Sin evaluacion vigente / REVISAR',32,520,.75,COLORS['REVISAR'])
    cv2.rectangle(out,(1056,88),(1422,727),(42,42,42),-1)
    put('ESTADISTICAS',1072,123,.75);put('Pasos registrados',1072,160,.55);put(len(productos.rows),1072,210,1.45,(235,235,235),2)
    n=len(productos.rows)
    for i,k in enumerate(PRODUCTOS):
        y=260+64*i;put(k,1072,y,.61,COLORS[k]);put(productos.counts[k],1300,y,.74,COLORS[k],2)
        put(f'{100*productos.counts[k]/n if n else 0:.1f}% de pasos',1072,y+23,.45,(180,180,180))
    put('Evaluaciones: '+str(len(reg.rows)),1072,531,.52)
    put('EN SEGUIMIENTO' if productos.inicio else 'ESPERANDO' if productos.listo else 'ESPERANDO FONDO',1072,565,.50)
    if productos.inicio and productos.votos['DOBLE']:
        put('DOBLE RETENIDO',1072,590,.52,COLORS['DOBLE'],2)
    elif productos.rows:
        ult=productos.rows[-1]['resultado'];put('Ultimo paso: '+ult,1072,596,.50,COLORS[ult])
    mean=sum(r['ms'] for r in reg.rows)/len(reg.rows) if reg.rows else 0.
    put(f'Promedio: {mean:.1f} ms',1072,624,.55)
    motion='MOVIMIENTO DE LA TELA' if mov is True else 'SIN MOVIMIENTO DE LA TELA' if mov is False else 'TELA: NO VERIFICADA'
    put(motion,1072,680,.49,(100,220,140) if mov is True else (180,180,180) if mov is False else (110,220,255),2)
    if motion_ref is not None:put(f'Referencias validas: {motion_ref.validas}',1072,706,.46,(180,180,180))
    put(f'{fps:.1f} FPS | '+('Procesando' if busy else 'Vista actual')+' | M: zonas tela | S: CSV | Q/ESC: salir',18,760,.61)
    put('Un paso por episodio separado por fondo. Sin etiquetas no se calcula exactitud.',18,790,.54,(180,180,180))
    put('Tela manual: cambio visual informativo, no sensor de maquinaria ni de seguridad.',18,817,.47,(180,180,180))
    if error:put(error[:100],450,760,.47,(100,100,255))
    return out

def selftest():
    p=ConteoPasos('test');seq=['FONDO']*2+['CERRADO']*8+['FONDO']+['CERRADO']*3+['FONDO']*2+['ABIERTO']*4+['FONDO']*2+['DOBLE']*4+['FONDO']*2+['REVISAR']*4+['FONDO']*2
    for i,k in enumerate(seq):p.add(k,str(i))
    assert len(p.rows)==4 and all(p.counts[k]==1 for k in PRODUCTOS)
    p.add('CERRADO','a');p.invalidar('b','camara invalida');p.add('CERRADO','c');p.add('FONDO','d');p.add('FONDO','e');assert len(p.rows)==5
    assert len({r['id_envase'] for r in p.rows})==5
    c=ConteoPasos('doble')
    for i,k in enumerate(['FONDO']*2+['ABIERTO']*3+['DOBLE']+['ABIERTO']*5+['FONDO']*2):c.add(k,str(i))
    assert len(c.rows)==1 and c.counts['DOBLE']==1
    m=MovimientoVisual()
    rng=np.random.default_rng(4);g=rng.integers(70,160,(360,640),dtype=np.uint8)
    im=np.stack([g,np.full_like(g,35),np.full_like(g,25)],axis=-1)
    assert m.medir(im,0) is None;assert m.medir(im,1) is False
    changed=im.copy();changed[110:250,180:480]=(0,0,200);assert m.medir(changed,2) is False
    assert m.medir(np.roll(changed,5,axis=1),3) is True
    assert m.medir(None,4) is None
    flat=np.full_like(im,(110,35,25));m.medir(flat,5);assert m.medir(flat,6) is None
    # Caso reproducido del CSV y conservacion de incertidumbre interna.
    t=dict(superior_anterior='FONDO',lateral_anterior='ABIERTO',p_fusion_nueva=None)
    for interno in (False,True):
        c=ConteoPasos('transicion');c.add('FONDO','0');c.add('FONDO','1')
        c.add('REVISAR','2',resultado=t)
        for k in ['CERRADO']*5+['ABIERTO']*2+(['REVISAR']*3 if interno else []):c.add(k,'3')
        c.add('REVISAR','4',resultado=t);c.add('REVISAR','5',resultado=t)
        c.add('FONDO','6');c.add('FONDO','7')
        assert len(c.rows)==1 and c.rows[0]['resultado']==('REVISAR' if interno else 'CERRADO')
        assert c.rows[0]['transiciones_excluidas']==3
    print('[OK] Paso unico, transiciones exteriores, incertidumbre interna, doble retenido, interrupcion, IDs y movimiento sintetico.')

def replay(path):
    p=ConteoPasos('REPLAY');last=''
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            last=r['fecha'];p.add(r['categoria_estadistica'],last,resultado=r)
    if p.inicio is not None:p.invalidar(last,'fin del CSV sin salida confirmada')
    print('Pasos candidatos del CSV (no validacion fisica):',len(p.rows),dict(p.counts))
    for r in p.rows:print(r['id_envase'],r['resultado'],r['evaluaciones'],r['motivo'])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=SRC.parent);ap.add_argument('--superior',type=int,default=2);ap.add_argument('--lateral',type=int,default=4);ap.add_argument('--cpu',action='store_true');ap.add_argument('--comprobar',action='store_true');ap.add_argument('--autoprueba',action='store_true');ap.add_argument('--replay-csv',type=Path);a=ap.parse_args()
    if a.autoprueba:selftest();return
    if a.replay_csv:replay(a.replay_csv);return
    if a.superior==a.lateral or min(a.superior,a.lateral)<0:ap.error('Indica dos webcams independientes distintas')
    root=a.base.resolve();v=load('84_4_13_validacion_claros_mesa.py');new=v.Candidate(root,root/'modelos'/v.PARAMS,a.cpu)
    f=v.load('84_4_RIKITOS_demo_mesa.py');old,base,_=f.setup();oldmodel=f.Modelos(root,a.cpu,old,f.load('83_9_1_diagnostico_regiones_sellado_offline.py'),f.load('84_1_evaluacion_final_sellado_offline.py'));oldscript=v.load('84_4_8_RIKITOS_fusion_mesa.py')
    if a.comprobar:print('[OK] Modelos cargados; sin webcams.');return
    cammod=v.load('81_2_1_visor_usb_mesa.py');diag=load('82_3_7_avisos_bloqueo_mesa.py');qs=[diag.CalidadWebcam(),diag.CalidadWebcam()];motion=MovimientoVisual();readings=[('SIN IMAGEN',None,None,None,None,'')]*2;mov=None;last_diag=-1.
    sesion=f'{datetime.now():%Y%m%d_%H%M%S_%f}';reg=Registro();productos=ConteoPasos(sesion);folder=root/'resultados/fase84_4_18_conteo_mesa';path=folder/f'{sesion}_evaluaciones.csv';path_productos=folder/f'{sesion}_productos.csv';path_diag=folder/f'{sesion}_diagnostico.csv';diagnosticos=[]
    folder.mkdir(parents=True,exist_ok=True)
    print('[CARPETA CSV]',folder.resolve(),flush=True)
    for destino in (path,path_productos,path_diag):print('[RUTA CSV]',destino.resolve(),flush=True)
    stamp_invalid=-1.;cams=[];future=None;ex=ThreadPoolExecutor(max_workers=1);latest=None;stamp=0.;submitted=0.;last=time.perf_counter();fps=0.;err=''
    def job(frames,when):return v.evaluate_pair(frames,oldmodel,base,oldscript,new,f),when
    try:
        for idx in (a.superior,a.lateral):cams.append(cammod.open_cam(idx))
        cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1440,840)
        while True:
            frames=[im if ok and im is not None and im.size else None for ok,im in [c.read() for c in cams]]
            now=time.perf_counter();rate=1/max(now-last,1e-6);last=now;fps=rate if fps==0 else .9*fps+.1*rate
            if now-last_diag>=.15:
                readings=[q.medir(im,now) for q,im in zip(qs,frames)];mov=motion.medir(frames[0] if readings[0][0]=='IMAGEN DISPONIBLE' else None,now);last_diag=now
                diagnosticos.append(dict(fecha=datetime.now().isoformat(timespec='milliseconds'),superior=readings[0][0],lateral=readings[1][0],tela='MOVIMIENTO' if mov is True else 'SIN MOVIMIENTO' if mov is False else 'SIN REFERENCIA',zonas_configuradas=len(motion.rois),referencia_1=str(motion.rois[0]) if motion.rois else '',referencia_2=str(motion.rois[1]) if len(motion.rois)>1 else '',referencias_validas=motion.validas,motivo_tela=motion.motivo,dx_visual=motion.dx))
            valid_cams=all(im is not None for im in frames) and all(r[0]=='IMAGEN DISPONIBLE' for r in readings)
            if not valid_cams:
                productos.invalidar(datetime.now().isoformat(timespec='milliseconds'),'imagen ausente o aviso de bloqueo');stamp_invalid=now
            if future is not None and future.done():
                try:
                    latest,stamp=future.result();label=reg.add(latest);err=''
                    if valid_cams and stamp>stamp_invalid:productos.add(label,reg.rows[-1]['fecha'],resultado=latest)
                except Exception as e:
                    latest=None;err=str(e);productos.invalidar(datetime.now().isoformat(timespec='milliseconds'),'error de evaluacion');stamp_invalid=now;print('[ERROR]',err,flush=True)
                future=None
            if not all(im is not None for im in frames):latest=None
            if future is None and all(im is not None for im in frames) and now-submitted>=.5:
                future=ex.submit(job,[im.copy() for im in frames],now);submitted=now
            cv2.imshow(WIN,panel(frames,latest,time.perf_counter()-stamp,fps,future is not None,err,reg,readings,mov,productos,motion))
            k=cv2.waitKey(1)&255
            if k in (ord('m'),ord('M')):
                productos.invalidar(datetime.now().isoformat(timespec='milliseconds'),'pausa para seleccionar zonas de tela');stamp_invalid=time.perf_counter();motion.configurar(frames[0]);mov=None
            if k in (ord('s'),ord('S')):
                if reg.save(path):print('[CSV evaluaciones]',path,flush=True)
                if productos.save(path_productos):print('[CSV pasos]',path_productos,flush=True)
                if guardar_filas(diagnosticos,path_diag):print('[CSV diagnostico]',path_diag,flush=True)
            if k in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:break
    finally:
        for c in cams:c.release()
        ex.shutdown(wait=True,cancel_futures=True);cv2.destroyAllWindows()
        productos.invalidar(datetime.now().isoformat(timespec='milliseconds'),'fin de sesion sin salida confirmada')
        if reg.save(path):print('[CSV evaluaciones]',path,flush=True)
        if productos.save(path_productos):print('[CSV pasos]',path_productos,flush=True)
        if guardar_filas(diagnosticos,path_diag):print('[CSV diagnostico]',path_diag,flush=True)

if __name__=='__main__':main()
