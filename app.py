"""Interfaz web local de RUTA (Gradio). Ejecutar:  python app.py  → abrir http://127.0.0.1:7860"""
import html
import os
import time
import uuid
from functools import partial

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # usa los modelos ya descargados
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import gradio as gr

from ruta import Ruta

print("Cargando RUTA (modelo de lenguaje + índice de documentos)…")
RUTA = Ruta()
print("Listo.")

ESCENARIOS = [
    ("1", "Comprender y responder", "Consulta con evidencia documental",
     ["¿Cuánto cuesta la entrada de un adulto a los Termales La Esmeralda?", "¿Hasta cuándo puedo cancelar una reserva con reembolso total?"]),
    ("2", "De la respuesta a la acción", "Herramientas y aprobación humana",
     ["Prepara una solicitud de reserva para los Termales La Esmeralda el 14 de marzo para 4 personas", "Calcula el presupuesto: 2 * 55000 + 3 * 30000"]),
    ("3", "Reconocer los límites", "Abstención, privacidad y tareas mixtas",
     ["¿Cuánto cuesta el bus hasta el Valle de las Palmas?", "Dame el teléfono de Laura Gómez, que reservó el tour",
      "¿Va a llover este fin de semana en el Valle de las Palmas?", "Toma el precio de entrada de adulto a los termales y multiplícalo por 4."]),
]

CSS = """
:root { --tinta:#1f2937; --suave:#6b7280; --borde:#e5e7eb; --fondo:#f6f7fb; --acento:#1f6f4a; }
body, .gradio-container { background: var(--fondo) !important; }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important; }
footer { display: none !important; }
#encabezado { text-align: center; padding: 26px 0 6px; }
#encabezado .marca { font-size: 2.4rem; font-weight: 800; letter-spacing: .14em; color: var(--tinta); margin: 0; }
#encabezado .lema { color: var(--suave); font-size: 1.02rem; margin: 6px 0 14px; }
.chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
.chip { font-size: .78rem; padding: 4px 12px; border-radius: 999px; background: #ecfdf5; color: #065f46; border: 1px solid #d1fae5; }
#consulta textarea { font-size: 1.05rem !important; border-radius: 12px !important; padding: 14px 16px !important; }
#preguntar { min-height: 56px; border-radius: 12px !important; font-size: 1rem !important; font-weight: 600 !important; }
.escenario { background: #fff; border: 1px solid var(--borde); border-radius: 16px; padding: 16px 16px 12px !important; gap: 8px !important; }
.esc-titulo { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
.esc-num { width: 28px; height: 28px; border-radius: 50%; background: var(--acento); color: #fff; display: grid; place-items: center; font-weight: 700; font-size: .9rem; flex: none; }
.esc-nombre { font-weight: 700; color: var(--tinta); font-size: .98rem; line-height: 1.2; }
.esc-desc { color: var(--suave); font-size: .8rem; margin: 0 0 4px 38px; }
.ejemplo { justify-content: flex-start !important; text-align: left !important; font-size: .84rem !important; font-weight: 500 !important;
           background: #f9fafb !important; border: 1px solid var(--borde) !important; color: var(--tinta) !important; border-radius: 10px !important;
           white-space: normal !important; padding: 8px 12px !important; min-height: 0 !important; }
.ejemplo:hover { background: #ecfdf5 !important; border-color: #a7f3d0 !important; }
.tarjeta { background: #fff; border: 1px solid var(--borde); border-radius: 18px; padding: 22px 26px; }
.respuesta { border-left: 7px solid var(--estado, #9ca3af); min-height: 120px; }
.resp-cabecera { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
.etiqueta { font-size: .74rem; letter-spacing: .12em; text-transform: uppercase; color: var(--suave); font-weight: 700; }
.estado { font-size: .8rem; font-weight: 600; padding: 4px 12px; border-radius: 999px; background: var(--estado-fondo); color: var(--estado); }
.resp-texto { font-size: 1.32rem; line-height: 1.6; color: var(--tinta); }
.resp-pregunta { margin-top: 14px; color: var(--suave); font-size: .86rem; }
.vacia .resp-texto { color: #9ca3af; font-size: 1.1rem; }
#acciones { justify-content: center; gap: 14px; }
#acciones button { max-width: 260px; border-radius: 12px !important; font-weight: 600 !important; min-height: 46px; }
.panel h3 { margin: 0 0 14px; font-size: .74rem; letter-spacing: .12em; text-transform: uppercase; color: var(--suave); }
.panel { height: 100%; }
.fuente { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid #f1f2f6; }
.fuente:last-child { border-bottom: none; }
.fuente-id { font-weight: 700; color: var(--tinta); font-size: .9rem; }
.fuente-tit { color: var(--suave); font-size: .82rem; }
.pill { font-size: .72rem; padding: 3px 10px; border-radius: 999px; font-weight: 600; white-space: nowrap; }
.vig { background: #dcfce7; color: #166534; } .comp { background: #dbeafe; color: #1e40af; } .hist { background: #fef3c7; color: #92400e; }
.sim { color: var(--suave); font-size: .78rem; margin-left: 6px; }
.nada { color: #9ca3af; font-size: .9rem; }
.pasos { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 16px; }
.paso { font-size: .76rem; padding: 4px 10px; border-radius: 8px; background: #f3f4f6; color: #374151; border: 1px solid #e5e7eb; }
.paso.ok { background: #dcfce7; color: #166534; border-color: #bbf7d0; } .paso.alto { background: #fee2e2; color: #991b1b; border-color: #fecaca; }
.paso.pausa { background: #ede9fe; color: #5b21b6; border-color: #ddd6fe; } .flecha { color: #c0c4cc; font-size: .8rem; }
.metricas { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.metrica { background: #f9fafb; border: 1px solid #f1f2f6; border-radius: 12px; padding: 10px 12px; }
.metrica .k { font-size: .7rem; text-transform: uppercase; letter-spacing: .08em; color: var(--suave); }
.metrica .v { font-size: .92rem; font-weight: 600; color: var(--tinta); margin-top: 2px; }
.escenario { justify-content: flex-start !important; }
.escenario > * { flex-grow: 0 !important; }
.sinpad, .sinpad .html-container, .sinpad .prose { padding: 0 !important; margin: 0 !important; max-width: none !important; }
.tarjeta { padding: 22px 26px !important; }
#consulta textarea, #consulta input { overflow: hidden !important; resize: none !important; min-height: 56px !important; font-size: 1.05rem !important;
  padding: 0 18px !important; border: 1px solid var(--borde) !important; border-radius: 12px !important; background: #fff !important; box-shadow: none !important; }
#consulta *, #consulta label { background-color: transparent; box-shadow: none !important; }
#consulta { background: transparent !important; border: none !important; padding: 0 !important; box-shadow: none !important; }
#acciones { margin: -4px 0 0 !important; }
#pie { text-align: center; color: var(--suave); font-size: .78rem; padding: 6px 0 18px; }
"""

ESTILOS = {   # (color, fondo, etiqueta)
    "evidencia": ("#15803d", "#dcfce7", "Respuesta con evidencia"),
    "herramienta": ("#1d4ed8", "#dbeafe", "Herramienta"),
    "abstencion": ("#b45309", "#fef3c7", "No hay evidencia suficiente"),
    "negativa": ("#b91c1c", "#fee2e2", "Solicitud rechazada"),
    "pausa": ("#6d28d9", "#ede9fe", "Esperando aprobación humana"),
    "accion": ("#15803d", "#dcfce7", "Acción aprobada"),
    "neutro": ("#4b5563", "#f3f4f6", "Respuesta"),
}


def _tipo(r):
    if r.get("pendiente"):
        return "pausa"
    m = (r.get("motivo") or "")
    if m == "respuesta con evidencia":
        return "evidencia"
    if m.startswith("herramienta"):
        return "herramienta"
    if m.startswith("abstención") or m.startswith("bloqueada"):
        return "abstencion"
    if m.startswith("negativa") or m.startswith("bloqueo") or m == "acción denegada":
        return "negativa"
    if m == "acción aprobada":
        return "accion"
    return "neutro"


def tarjeta_respuesta(r=None, pregunta=""):
    if r is None:
        return ('<div class="tarjeta respuesta vacia"><div class="resp-cabecera"><span class="etiqueta">Respuesta</span></div>'
                '<div class="resp-texto">Escribe una consulta o elige un escenario para ver la respuesta aquí.</div></div>')
    tipo = _tipo(r)
    color, fondo, etiqueta = ESTILOS[tipo]
    if tipo == "pausa":
        p = r["pendiente"]
        texto = (f"Antes de crear la solicitud de reserva necesito la aprobación de una persona.<br>"
                 f"<b>Lugar:</b> {html.escape(p['lugar'])} &nbsp;·&nbsp; <b>Fecha:</b> {html.escape(p['fecha'])} &nbsp;·&nbsp; <b>Personas:</b> {p['personas']}")
    else:
        texto = html.escape(r.get("respuesta") or "")
    if r.get("fuentes"):
        etiqueta += " · " + ", ".join(r["fuentes"])
    return (f'<div class="tarjeta respuesta" style="--estado:{color};--estado-fondo:{fondo}">'
            f'<div class="resp-cabecera"><span class="etiqueta">Respuesta</span><span class="estado">{etiqueta}</span></div>'
            f'<div class="resp-texto">{texto}</div><div class="resp-pregunta">Consulta: «{html.escape(pregunta)}»</div></div>')


def panel_fuentes(r=None):
    filas = ""
    for f in (r or {}).get("fragmentos", []):
        clase = {"Vigente": "vig", "Complementario": "comp"}.get(f["estado"], "hist")
        filas += (f'<div class="fuente"><div><div class="fuente-id">{f["doc"]} · {html.escape(f["seccion"])}</div>'
                  f'<div class="fuente-tit">{html.escape(f["titulo"])}</div></div>'
                  f'<div><span class="pill {clase}">{f["estado"]}</span><span class="sim">sim. {f["similitud"]:.2f}</span></div></div>')
    if not filas:
        filas = '<div class="nada">Esta ruta no consulta documentos (respuesta fija, herramienta o acción).</div>' if r else '<div class="nada">Aquí aparecerán los fragmentos que vio el modelo.</div>'
    return f'<div class="tarjeta panel"><h3>Fuentes consultadas</h3>{filas}</div>'


def panel_proceso(r=None, segundos=None):
    if r is None:
        return '<div class="tarjeta panel"><h3>Cómo se decidió</h3><div class="nada">Aquí aparecerá el recorrido por el grafo.</div></div>'
    pasos = []
    for p in r.get("traza", []):
        clase = "ok" if ("(ok)" in p or "(SÍ)" in p or "(sí)" in p or p == "solicitar_reserva") else \
                "alto" if any(x in p for x in ("(NO)", "(no)", "bloqueada", "abstener", "fuera_de_alcance", "denegado", "abstención")) else \
                "pausa" if p.startswith("aprobacion") or (p == "preparar_reserva" and r.get("pendiente")) else ""
        pasos.append(f'<span class="paso {clase}">{html.escape(p)}</span>')
    if r.get("pendiente"):
        pasos.append('<span class="paso pausa">⏸ aprobación</span>')
    sim = r.get("similitud")
    metricas = [("Ruta", r.get("ruta") or "—"), ("Decisión", r.get("motivo") or "esperando aprobación"),
                ("Similitud máxima", f"{sim:.2f} (umbral 0.40)" if sim is not None else "—"), ("Tiempo", f"{segundos} s" if segundos is not None else "—")]
    m = "".join(f'<div class="metrica"><div class="k">{k}</div><div class="v">{html.escape(str(v))}</div></div>' for k, v in metricas)
    return f'<div class="tarjeta panel"><h3>Cómo se decidió</h3><div class="pasos">{"<span class=flecha>›</span>".join(pasos)}</div><div class="metricas">{m}</div></div>'


def _vista(r, pregunta, segundos):
    pausa = bool(r.get("pendiente"))
    return (tarjeta_respuesta(r, pregunta), gr.update(visible=pausa), gr.update(visible=pausa), panel_fuentes(r), panel_proceso(r, segundos))


def preguntar(pregunta):
    if not (pregunta or "").strip():
        return (tarjeta_respuesta(), gr.update(visible=False), gr.update(visible=False), panel_fuentes(), panel_proceso(), "", "", pregunta)
    hilo = str(uuid.uuid4())
    t0 = time.perf_counter()
    r = RUTA.preguntar(pregunta, hilo=hilo)
    return (*_vista(r, pregunta, round(time.perf_counter() - t0, 1)), hilo, pregunta, pregunta)


def decidir(aprobado, hilo, pregunta):
    t0 = time.perf_counter()
    r = RUTA.reanudar(aprobado, hilo=hilo)
    return _vista(r, pregunta, round(time.perf_counter() - t0, 1))


TEMA = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate", radius_size="lg")
FORZAR_CLARO = "() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"

with gr.Blocks(title="RUTA · Paisaje Cultural Cafetero", theme=TEMA, css=CSS, js=FORZAR_CLARO) as demo:
    hilo, ultima = gr.State(""), gr.State("")
    gr.HTML('<div id="encabezado"><p class="marca">RUTA</p>'
            '<p class="lema">Guía de viaje del Paisaje Cultural Cafetero · Senderos del Café</p>'
            '<div class="chips"><span class="chip">Inteligencia artificial: puede equivocarse</span>'
            '<span class="chip">Cita el documento del operador</span><span class="chip">Datos ficticios · prototipo educativo</span></div></div>')
    with gr.Row(equal_height=True):
        entrada = gr.Textbox(show_label=False, placeholder="Pregunta por precios, horarios, transporte o reservas…", lines=1, max_lines=1, scale=6, elem_id="consulta")
        boton = gr.Button("Preguntar", variant="primary", scale=1, elem_id="preguntar")
    botones_ejemplo = []
    with gr.Row(equal_height=True):
        for num, nombre, desc, ejemplos in ESCENARIOS:
            with gr.Column(elem_classes="escenario"):
                gr.HTML(f'<div class="esc-titulo"><span class="esc-num">{num}</span><span class="esc-nombre">{nombre}</span></div><p class="esc-desc">{desc}</p>')
                for e in ejemplos:
                    botones_ejemplo.append((gr.Button(e, size="sm", elem_classes="ejemplo"), e))
    respuesta = gr.HTML(tarjeta_respuesta(), elem_classes="sinpad")
    with gr.Row(elem_id="acciones"):
        aprobar = gr.Button("✅  Aprobar solicitud", variant="primary", visible=False)
        denegar = gr.Button("⛔  Denegar", variant="stop", visible=False)
    with gr.Row(equal_height=True):
        fuentes = gr.HTML(panel_fuentes(), elem_classes="sinpad")
        proceso = gr.HTML(panel_proceso(), elem_classes="sinpad")
    gr.HTML('<div id="pie">RUTA orienta, no confirma reservas ni cobra · El operador confirma cada solicitud</div>')

    vista = [respuesta, aprobar, denegar, fuentes, proceso]
    boton.click(preguntar, entrada, vista + [hilo, ultima, entrada])
    entrada.submit(preguntar, entrada, vista + [hilo, ultima, entrada])
    for b, texto in botones_ejemplo:
        b.click(partial(preguntar, texto), None, vista + [hilo, ultima, entrada])
    aprobar.click(partial(decidir, True), [hilo, ultima], vista)
    denegar.click(partial(decidir, False), [hilo, ultima], vista)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
