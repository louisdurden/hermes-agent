"""BUDGET-1: bounded fleet defaults, independent of optional routing services.

Only subscription Codex engines already enabled in router.json are eligible.
No external classifier, random choice, paid fallback or Claude automation.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
import unicodedata

LIMITS = {  # 22-nov: +50 % tras medir misiones reales (1,6-2,0 M tokens); cupo Codex 24 % usado / 49 % proyectado
    'verification': {'budget_tokens': 1_200_000, 'budget_seconds': 1500},
    'research': {'budget_tokens': 2_000_000, 'budget_seconds': 2400},
    'code': {'budget_tokens': 2_000_000, 'budget_seconds': 2700},
    'content': {'budget_tokens': 1_800_000, 'budget_seconds': 2400},
    'generic': {'budget_tokens': 1_500_000, 'budget_seconds': 2400},
}
TASK_TYPES = {'verification': 'review', 'research': 'research', 'code': 'generic',
              'content': 'generic', 'generic': 'generic'}
ROUTER = Path.home() / '.claude/token-economy/router.json'
GUIDANCE = '''## BUDGET-1 · Economía de ejecución
Primero definí el dato y el criterio de cierre. Una tarea, un recibo durable.
Para verificar listas, URLs, conteos o JSON: una extracción determinista por lote;
el modelo interpreta el resultado acotado. No una conversación por elemento.
Buscá antes de leer. read_file siempre con offset/limit (hasta 120 líneas por tramo);
terminal muestra hasta 8.000 caracteres, tablas agregadas y campos concretos.
Guardá las salidas completas como artefactos locales; recuperá solo el tramo faltante.
No vuelques archivos, páginas, logs o JSON completos por defecto ni releas lo ya obtenido.
Al 80% del presupuesto, cerrá evidencia parcial y pendientes, sin afirmar terminado.
No clones tarjetas ni abras hijos para eludir presupuesto. Reintentos transitorios:
misma tarjeta y contador durable del supervisor RESIL-1, conservando límites y gates.
Tras dos resultados idénticos sin evidencia nueva, cambiá el método o dejá el pendiente
reintentable con motivo. No repitas la operación en un bucle inmediato.
Claude/Opus, API paga y efectos externos sin aprobación siguen prohibidos.
'''


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', str(text).lower())
                   if not unicodedata.combining(c))


def body_fields(body):
    try:
        values = json.loads(body or '{}')
        if isinstance(values, dict):
            return values
    except (ValueError, TypeError):
        pass
    return dict(re.findall(r'(?m)^\s*([a-z_]+):\s*(.+?)\s*$', body))


def mission(body, values):
    objective = re.search(r'(?im)^Objetivo:\s*(.+)$', body)
    return objective[1] if objective else str(values.get('objective') or values.get('goal') or '')


def classify(title='', body=''):
    # Native bodies can be JSON or line fields. Explicit types are authoritative.
    values = body_fields(body)
    if isinstance(values.get('budget_kind'), str) and values['budget_kind'] in LIMITS:
        return values['budget_kind']
    aliases = {'review': 'verification', 'verification': 'verification', 'research': 'research',
               'code_change': 'code', 'code': 'code', 'content': 'content'}
    if isinstance(values.get('task_type'), str) and values['task_type'] in aliases:
        return aliases[values['task_type']]
    text = normalize(title + '\n' + mission(body, values))
    if re.search(r'\b(implementar|implementacion|parche|refactor|bug|codigo|script|tests?)\b', text):
        return 'code'
    # Mixed research/verification stays complex; cheap routing requires a clear mechanical task.
    if re.search(r'investiga|diagnost|analisis|research|comparar|estrategia|estrategic', text):
        return 'research'
    if re.search(r'verifica|comproba|validar|conteo|extraer|extraccion|clasifica|deduplic|chequear', text):
        return 'verification'
    if re.search(r'contenido|redact|copy|guion|carrusel|articulo', text):
        return 'content'
    return 'generic'


def eligible(assignee, title='', body=''):
    # Scope is the mission/title, never a blanket restriction such as 'no tocar Forma'.
    scope = title + '\n' + mission(body, body_fields(body))
    return (str(assignee or '').startswith('fleet')
            and not re.search(r'\bforma\b|challenger|forma.agent|recert.*instagram', normalize(scope)))


def default_limits(title='', body=''):
    return dict(LIMITS[classify(title, body)])


def route(kind, router_path=None):
    """Optional router failure leaves the profile model unchanged (fail open).

    Router weights distribute capacity, not monetary price. For mechanical work
    prefer its supported subscription Luna candidate; complex work keeps Sol.
    No claim is made that unsupported backend engines are unavailable or pricier.
    """
    try:
        weights = json.loads(Path(router_path or ROUTER).read_text())['A' if kind == 'verification' else 'B']
        engine = 'codex-luna' if kind == 'verification' else 'codex'
        weight = weights.get(engine, 0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
            return None
        return {'model': 'gpt-6-luna' if engine == 'codex-luna' else 'gpt-6.1-sol',
                'provider': 'openai-codex', 'reasoning_effort': 'medium', 'engine': engine}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
