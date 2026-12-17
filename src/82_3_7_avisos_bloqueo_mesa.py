#!/usr/bin/env python3
"""F82.3.7. Calidad de imagen de webcams USB independientes sobre mesa.
No usar en maquinaria en movimiento. Avisos informativos, no certifican bloqueo,
parada o seguridad. No cambia la inferencia, contadores ni controla equipos.
"""
import importlib.util
from pathlib import Path
import sys
import time
import cv2
import numpy as np


def cargar_previo():
    path = Path(__file__).resolve().with_name('82_3_5_avisos_visuales_mesa.py')
    if not path.is_file():
        raise SystemExit(f'Falta {path}')
    spec = importlib.util.spec_from_file_location('f8235', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CalidadWebcam:
    """Heuristica generica, sin calibracion industrial ni deteccion de maquinaria."""
    def __init__(self):
        self.prev = None
        self.candidato = None
        self.desde = None

    def medir(self, frame, now=None):
        now = time.monotonic() if now is None else now
        if frame is None or not frame.size:
            self.prev = self.candidato = self.desde = None
            return 'SIN IMAGEN', None, None, None, None, 'No hay fotograma'
        gray = cv2.cvtColor(cv2.resize(frame, (320,180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        spread = float(np.percentile(gray,95)-np.percentile(gray,5))
        detail = float(np.mean(cv2.Canny(gray,35,90)>0)*100)
        change = None if self.prev is None else 100*float(np.mean(cv2.absdiff(gray,self.prev)>20))
        self.prev = gray
        # Una escena uniforme puede ser una superficie lisa, una tapa o desenfoque.
        if spread < 20 and detail < 0.8:
            candidate = 'POSIBLE BLOQUEO'
            reason = 'Contraste y detalle muy bajos'
        elif mean < 45:
            candidate = 'ILUMINACION BAJA'
            reason = 'Imagen oscura; no implica bloqueo'
        elif mean > 235:
            candidate = 'ILUMINACION ALTA'
            reason = 'Imagen clara; no implica bloqueo'
        elif detail < 0.8:
            candidate = 'POCO DETALLE'
            reason = 'Posible desenfoque o fondo uniforme'
        else:
            candidate = 'IMAGEN DISPONIBLE'
            reason = 'Sin indicios simples de bloqueo'
        if candidate != self.candidato:
            self.candidato, self.desde = candidate, now
        # Persistencia solo del aviso de calidad, no de decisiones de producto.
        if candidate != 'IMAGEN DISPONIBLE' and now-self.desde < 0.6:
            state = 'VERIFICANDO IMAGEN'
        else:
            state = candidate
        return state, mean, spread, change, detail, reason



# Solo cambia la presentacion de los avisos existentes de calidad de imagen.
ROJO = (90,90,255)
AMARILLO = (110,220,255)
VERDE = (100,220,140)

def aviso(vista, estado):
    nombre = 'CAMARA ' + vista.upper()
    if estado in ('POCO DETALLE', 'POSIBLE BLOQUEO'):
        return nombre + ': POSIBLE BLOQUEO', ROJO
    if estado == 'SIN IMAGEN':
        return nombre + ': SIN IMAGEN', ROJO
    if estado == 'IMAGEN DISPONIBLE':
        return nombre + ': IMAGEN DISPONIBLE', VERDE
    return nombre + ': ' + estado, AMARILLO


def aviso_conjunto(readings):
    states = [r[0] for r in readings]
    suspects = [i for i, s in enumerate(states) if s in ('POCO DETALLE','POSIBLE BLOQUEO')]
    if len(suspects) == 2:
        return 'POSIBLE BLOQUEO DE AMBAS CAMARAS', ROJO
    if suspects:
        return 'POSIBLE BLOQUEO ' + ('SUPERIOR' if suspects[0] == 0 else 'LATERAL'), ROJO
    if 'SIN IMAGEN' in states:
        return 'CAMARA SIN IMAGEN - REVISAR DISPONIBILIDAD', ROJO
    if all(s == 'IMAGEN DISPONIBLE' for s in states):
        return 'IMAGENES DISPONIBLES - NO CERTIFICA VISTA LIBRE', VERDE
    return 'CALIDAD DE IMAGEN EN REVISION', AMARILLO


def instalar(base, hist, prev):
    hist.instalar_panel(base)
    original = base.panel
    sensores = [CalidadWebcam(), CalidadWebcam()]
    def panel(frames,states,scores,reds,fps,ms,age,registro=None):
        old = original(frames,states,scores,reds,fps,ms,age,registro)
        out = np.full((1150,1280,3),27,np.uint8)
        out[:890] = old
        cv2.rectangle(out,(0,0),(1279,39),(27,27,27),-1)
        base.text(out,'F82.3.7 | MESA INDEPENDIENTE | DIAGNOSTICO DE IMAGEN',(14,30),.7)
        base.text(out,'ESTADO DE LAS CAMARAS - INDICADORES INFORMATIVOS',(14,910),.60)
        readings = [sensor.medir(frame) for sensor,frame in zip(sensores,frames)]
        for i,(state,mean,spread,change,detail,reason) in enumerate(readings):
            x=14+i*633
            cv2.rectangle(out,(x,920),(x+617,1027),(44,44,44),-1)
            label,color=aviso(base.VISTAS[i],state)
            base.text(out,label,(x+8,943),.55,color,1)
            base.text(out,'Sin datos' if mean is None else f'Brillo: {mean:.1f}/255 | Contraste: {spread:.1f}',(x+8,963),.49)
            base.text(out,'Detalle: N/E' if detail is None else f'Detalle de bordes: {detail:.2f}%',(x+8,982),.49)
            base.text(out,reason,(x+8,1000),.47)
            base.text(out,'Cambio: sin referencia' if change is None else f'Cambio entre imagenes: {change:.2f}%',(x+8,1018),.49)
        label,color=prev.cambio_visual([r[:4] for r in readings])
        cv2.rectangle(out,(14,1037),(1264,1124),(44,44,44),-1)
        summary,summary_color=aviso_conjunto(readings)
        base.text(out,summary,(24,1059),.62,summary_color)
        base.text(out,label,(24,1082),.61,color)
        base.text(out,'CINTA: ESTADO NO VERIFICADO POR ESTA DEMOSTRACION',(24,1105),.60,(175,175,175))
        base.text(out,'Diagnostico de imagen, no de seguridad. Una imagen disponible no garantiza una vista libre.',(14,1140),.48)
        return out
    base.panel=panel
    base.WIN='F82.3.7 | DIAGNOSTICO DE WEBCAMS INDEPENDIENTES'
    resize=cv2.resizeWindow
    def resize_new(win,w,h):
        return resize(win,w,1150 if win==base.WIN else h)
    cv2.resizeWindow=resize_new


def autoprueba(base,hist,prev):
    black=np.zeros((180,320,3),np.uint8)
    flat=np.full_like(black,110)
    white=np.full_like(black,255)
    yy,xx=np.indices((180,320)); pattern=((xx//12+yy//12)%2).astype(np.uint8)
    texture=np.repeat((40+pattern*150)[...,None],3,axis=2).astype(np.uint8)
    dark=np.repeat((5+pattern*55)[...,None],3,axis=2).astype(np.uint8)
    a,b=CalidadWebcam(),CalidadWebcam()
    assert a.medir(texture,0)[0]=='IMAGEN DISPONIBLE'
    assert a.medir(black,1)[0]=='VERIFICANDO IMAGEN'
    assert a.medir(black,1.7)[0]=='POSIBLE BLOQUEO'
    assert b.medir(texture,1.7)[0]=='IMAGEN DISPONIBLE'
    assert a.medir(texture,2)[0]=='IMAGEN DISPONIBLE'
    for im in (flat,white):
        c=CalidadWebcam(); c.medir(im,0)
        assert c.medir(im,1)[0]=='POSIBLE BLOQUEO'
    a.medir(dark,3)
    assert a.medir(dark,4)[0]=='ILUMINACION BAJA'
    assert a.medir(None,5)[0]=='SIN IMAGEN'
    assert aviso('superior','POCO DETALLE')[0]=='CAMARA SUPERIOR: POSIBLE BLOQUEO'
    assert aviso('lateral','POCO DETALLE')[0]=='CAMARA LATERAL: POSIBLE BLOQUEO'
    assert 'AMBAS' in aviso_conjunto([('POCO DETALLE',),('POSIBLE BLOQUEO',)])[0]
    assert 'SUPERIOR' in aviso_conjunto([('POCO DETALLE',),('IMAGEN DISPONIBLE',)])[0]
    assert 'LATERAL' in aviso_conjunto([('IMAGEN DISPONIBLE',),('POCO DETALLE',)])[0]
    assert 'REVISION' in aviso_conjunto([('ILUMINACION BAJA',),('IMAGEN DISPONIBLE',)])[0]
    instalar(base,hist,prev)
    r=base.Registro();r.add([base.DOBLE,base.REVISAR],25)
    out=base.panel([texture,flat],[base.DOBLE,base.REVISAR],[[None,None],[None,None]],[.1,.1],20,25,.1,r)
    assert out.shape==(1150,1280,3) and sum(r.counts.values())==1
    print('[OK] Avisos independientes, persistencia, recuperacion, iluminacion y panel. Solo imagenes sinteticas.')


if __name__=='__main__':
    prev=cargar_previo(); prior=prev.cargar_previo();hist=prior.cargar_historial();base=hist.cargar_base()
    if '--autoprueba' in sys.argv: autoprueba(base,hist,prev)
    else:
        instalar(base,hist,prev)
        base.main()
