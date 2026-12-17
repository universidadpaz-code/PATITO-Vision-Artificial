#!/usr/bin/env python3
"""Demostracion visual en mesa con webcams USB independientes.
Sin PLC, actuadores, conexiones industriales ni clasificacion de productos.
"""
import argparse
import time
import cv2
import numpy as np


def gray_small(frame):
    return cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY), (5, 5), 0)


def view(frame, prev, name, fps):
    current = gray_small(frame)
    if prev is None:
        mask = np.zeros_like(current)
    else:
        mask = cv2.threshold(cv2.absdiff(current, prev), 22, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    changed = 100.0 * cv2.countNonZero(mask) / mask.size
    display = cv2.resize(frame, (640, 360))
    visual = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.putText(display, name, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .72, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(visual, f'Cambio: {changed:.2f}% | {fps:.1f} FPS', (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,220,255), 2, cv2.LINE_AA)
    return np.hstack((display, visual)), current, changed


def open_cam(index):
    cam = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cam.isOpened():
        cam.release()
        raise RuntimeError(f'No se pudo abrir /dev/video{index}.')
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cam


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--superior', type=int, default=4)
    p.add_argument('--lateral', type=int, default=2)
    p.add_argument('--autoprueba', action='store_true')
    args = p.parse_args()
    if args.autoprueba:
        a = np.zeros((720,1280,3), np.uint8)
        b = a.copy(); b[100:300,200:400] = 255
        panel, prev, change = view(a, None, 'Prueba', 0)
        assert panel.shape == (360,1280,3) and change == 0
        _, _, change = view(b, prev, 'Prueba', 20)
        assert change > 0
        print(f'[OK] Panel y diferencia de imagen sintetica: {change:.2f}%')
        return
    if args.superior == args.lateral or min(args.superior,args.lateral)<0:
        p.error('Selecciona dos indices de webcam distintos y positivos o cero.')
    cams = []
    try:
        for index in (args.superior,args.lateral):
            cams.append(open_cam(index))
        for name, cam in zip(('Superior','Lateral'),cams):
            print(f'[{name}] {cam.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cam.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}')
        print('Demostracion en mesa. Q o ESC: salir. R: reiniciar referencia temporal.')
        prev = [None,None]; last = time.perf_counter(); fps = 0.; misses = 0
        title = 'F81.2.1 | Visualizacion USB independiente - mesa'
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1100, 650)
        while True:
            samples = [cam.read() for cam in cams]
            if not all(ok and frame is not None for ok,frame in samples):
                misses += 1
                if misses >= 10: raise RuntimeError('Lecturas fallidas de una webcam. Comprueba disponibilidad.')
                if cv2.waitKey(20)&255 in (27,ord('q')): break
                continue
            misses = 0
            now = time.perf_counter(); instant = 1 / max(now-last, 1e-6); last = now
            fps = instant if fps == 0 else .9*fps+.1*instant
            rows=[]
            for i, ((ok,frame),name) in enumerate(zip(samples,('Superior USB','Lateral USB'))):
                panel, prev[i], _ = view(frame,prev[i],name,fps)
                rows.append(panel)
            cv2.imshow(title,np.vstack(rows))
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')): break
            if key==ord('r'): prev=[None,None]
            if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: break
    except (RuntimeError,cv2.error) as e:
        print(f'[ERROR] {e}')
        return 1
    finally:
        for cam in cams: cam.release()
        try: cv2.destroyAllWindows()
        except cv2.error: pass
    return 0

if __name__=='__main__':
    raise SystemExit(main())
