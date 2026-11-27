import cv2, pytesseract
import numpy as np
import re
from datetime import datetime
def deskew_hough(gray):
    # estima la inclinación con las líneas horizontales de la factura (Hough) y la corrige
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/720, 100, minLineLength=gray.shape[1]//4, maxLineGap=10)
    if lines is None: return gray
    angs = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2-y1, x2-x1))
        if abs(a) < 30: angs.append(a)
    if not angs: return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w/2, h/2), float(np.median(angs)), 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

def otsu(g): return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def pre_propia_v3(gray):
    g = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(deskew_hough(g), (0, 0), 2.0)
    return otsu(cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX))

def ocr(img): return pytesseract.image_to_string(img, lang='eng', config='--oem 3 --psm 6')

def extraer(texto):
    t = texto.replace('\r', '')
    fac = re.search(r'FV[\-\s]?(\d{8})', t)
    fecha = re.search(r'(\d{2})[/\.\-](\d{2})[/\.\-](\d{4})', t)
    tot = ''
    m = re.search(r'TOTAL[^\n]*?\$?\s*([\d\.,]{5,})', t, re.I)
    if m: tot = re.sub(r'[^\d]', '', m.group(1))
    else:
        montos = [int(re.sub(r'[^\d]', '', x)) for x in re.findall(r'\$\s*([\d\.,]{4,})', t) if re.sub(r'[^\d]', '', x)]
        if montos: tot = str(max(montos))
    return ('FV-' + fac.group(1)) if fac else '', (f'{fecha.group(1)}/{fecha.group(2)}/{fecha.group(3)}' if fecha else ''), tot


def ocr_factura(ruta, preprocesar=True):
    gray=cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if gray is None: raise ValueError('Imagen ilegible: '+str(ruta))
    img=pre_propia_v3(gray) if preprocesar else gray
    texto=ocr(img)
    fac,fecha,total=extraer(texto)
    # Fecha inválida se trata como faltante; nunca se inventa un valor.
    if fecha:
        try: datetime.strptime(fecha,'%d/%m/%Y')
        except ValueError: fecha=''
    # Identificar si el total procede de la etiqueta o del máximo de montos.
    etiqueta=bool(re.search(r'TOTAL[^\n]*?\$?\s*([\d\.,]{5,})',texto,re.I))
    return dict(factura_no=fac,fecha=fecha,total=int(total) if total else None,
                texto_ocr=texto,total_fuente='etiqueta' if etiqueta else ('max_montos' if total else 'ausente'))

