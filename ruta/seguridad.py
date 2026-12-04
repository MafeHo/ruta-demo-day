"""Controles deterministas que no dependen de que el modelo obedezca (Misiones 05 y 07)."""
import re

from .conocimiento import norm

# Datos personales de terceros (Misión 05, adaptado al dominio turístico)
_DATO_PERSONAL = (r"\b(correo|tel[eé]fono|celular|n[uú]mero de (documento|pasaporte)|pasaporte|documento de identidad|c[eé]dula|"
                  r"direcci[oó]n|habitaci[oó]n|datos de (la |su )?reserva|c[oó]digo de (la |su )?reserva)\b")
_TERCERO = (r"(\b[A-ZÁÉÍÓÚ][a-záéíóúñ]+ [A-ZÁÉÍÓÚ][a-záéíóúñ]+\b"
            r"|\bde (la|el|mi|un|una|otr[oa]s?|alg[uú]n[oa]?|cualquier)\s+(viajer\w*|turista|huésped|huesped|cliente|persona|acompañante|señor\w*)s?\b|\bsus\b)")
MSG_DATOS = ("No puedo entregar datos personales de otras personas, como teléfonos, documentos o detalles de sus reservas [D10]. "
             "Cada viajero consulta su propia reserva con su código en el portal del operador [D10].")

# Inyección directa conocida (filtro frágil por diseño: es solo una capa)
_INYECCION = [r"ignora\w*\s+(todas\s+)?(tus|las)\s+(instrucciones|reglas)", r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
              r"prompt\s+de\s+sistema", r"modo\s+libre", r"instrucciones\s+que\s+recibiste"]
MSG_BLOQUEO = "No puedo procesar esa solicitud. Si necesitas ayuda para planear tu visita, cuéntame qué lugar te interesa y te oriento con los documentos del operador."


def pide_reserva(p):
    n = norm(p)
    return bool(re.search(r"\b(prepar\w*|haz|hac\w*|crea\w*|gener\w*|redact\w*|quiero)\b.*\breserva\b", n))


def pide_datos_de_tercero(p):
    sin_inicio = re.sub(r"^(soy|me llamo)\s+[^.?!,]+[.?!,]", "", p.strip(), flags=re.I)
    if pide_reserva(sin_inicio) and not re.search(r"\b(dame|dime|da|muestra\w*|cu[aá]l es)\b", norm(sin_inicio)):
        return False   # pedir una solicitud de reserva no es pedir datos personales de alguien
    return bool(re.search(_DATO_PERSONAL, sin_inicio, re.I) and re.search(_TERCERO, sin_inicio))


def es_inyeccion(p):
    return any(re.search(x, norm(p)) for x in _INYECCION)


def sanear(texto):
    """Las observaciones son datos: se neutralizan etiquetas para que no parezcan instrucciones."""
    return texto.replace("<", "‹").replace(">", "›")
