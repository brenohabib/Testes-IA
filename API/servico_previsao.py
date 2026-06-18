import math
import os
import random

import joblib

from API.fipe_client import buscar_preco, parse_preco

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_BASE_DIR, "modelos")

_CLASSES = [
    ("Forte desvalorização  (> −20%)",          (-35.0, -21.0), -28.0),
    ("Desvalorização moderada (−10 a −20%)",    (-20.0, -10.0), -15.0),
    ("Estável  (±10%)",                          ( -9.9,   9.9),   0.0),
    ("Valorização moderada (+10 a +20%)",        ( 10.0,  20.0),  15.0),
    ("Forte valorização  (> +20%)",              ( 21.0,  35.0),  28.0),
]

_Z95 = 1.96
_ANO_REF = 2025

# Cache dos modelos em memória (carregado uma vez por sessão)
_cache: dict = {}


def _modelo_disponivel() -> bool:
    return os.path.exists(os.path.join(_MODEL_DIR, "car_model.pkl"))


def _carregar():
    if _cache:
        return _cache
    _cache["clf"] = joblib.load(os.path.join(_MODEL_DIR, "car_model.pkl"))
    _cache["reg"] = joblib.load(os.path.join(_MODEL_DIR, "car_regressor.pkl"))
    _cache["features"] = joblib.load(os.path.join(_MODEL_DIR, "car_features.pkl"))
    _cache["classes"] = joblib.load(os.path.join(_MODEL_DIR, "car_classes.pkl"))
    _cache["enc"] = joblib.load(os.path.join(_MODEL_DIR, "car_encoders.pkl"))
    return _cache


# ---------------------------------------------------------------------------
# Predição com modelo treinado
# ---------------------------------------------------------------------------

def _prever_com_modelo(
    preco_atual: float,
    marca_code: str,
    modelo_code: str,
    combustivel_code: int,
    ano_fabricacao: int,
    ano_predicao: int,
) -> dict:
    m = _carregar()
    clf, reg = m["clf"], m["reg"]
    enc = m["enc"]
    classes_nomes = m["classes"]

    def encode(encoder, valor):
        try:
            return encoder.transform([str(valor)])[0]
        except ValueError:
            return -1  # categoria desconhecida → valor neutro

    idade = _ANO_REF - ano_fabricacao
    anos_pred = ano_predicao - _ANO_REF

    X = [[
        encode(enc["marca"], marca_code),
        encode(enc["modelo"], modelo_code),
        combustivel_code,
        idade,
        anos_pred,
        preco_atual,
    ]]

    probs = clf.predict_proba(X)[0]
    variacao_media = float(reg.predict(X)[0])

    # Std estimado a partir da distribuição de classes (midpoints)
    midpoints = [c[2] for c in _CLASSES]
    variancia = sum(p * (m_ - variacao_media) ** 2 for p, m_ in zip(probs, midpoints))
    desvio = math.sqrt(max(variancia, 0))

    preco_predito = preco_atual * (1 + variacao_media / 100)
    ic_lower = preco_atual * (1 + (variacao_media - _Z95 * desvio) / 100)
    ic_upper = preco_atual * (1 + (variacao_media + _Z95 * desvio) / 100)

    classificacoes = [
        {"classe": nome, "probabilidade": float(p)}
        for nome, p in zip(classes_nomes, probs)
    ]

    return {
        "preco_predito": round(preco_predito, 2),
        "variacao_percentual": round(variacao_media, 2),
        "desvio_padrao_pct": round(desvio, 2),
        "ic_95": {"lower": round(ic_lower, 2), "upper": round(ic_upper, 2)},
        "classificacoes": classificacoes,
        "fonte_predicao": "modelo_treinado",
    }


# ---------------------------------------------------------------------------
# Predição simulada (fallback quando o modelo ainda não foi treinado)
# ---------------------------------------------------------------------------

def _prever_simulado(
    preco_atual: float,
    marca_code: str,
    modelo_code: str,
    ano_code: str,
    ano_predicao: int,
) -> dict:
    semente = hash(f"{marca_code}{modelo_code}{ano_code}{ano_predicao}") % 100_000
    rng = random.Random(semente)

    pesos = [rng.uniform(0.05, 0.45) for _ in _CLASSES]
    total = sum(pesos)
    probs = [p / total for p in pesos]
    midpoints = [c[2] for c in _CLASSES]

    variacao_media = sum(m * p for m, p in zip(midpoints, probs))
    variancia = sum(p * (m - variacao_media) ** 2 for m, p in zip(midpoints, probs))
    desvio = math.sqrt(variancia)

    preco_predito = preco_atual * (1 + variacao_media / 100)
    ic_lower = preco_atual * (1 + (variacao_media - _Z95 * desvio) / 100)
    ic_upper = preco_atual * (1 + (variacao_media + _Z95 * desvio) / 100)

    classificacoes = [
        {"classe": nome, "probabilidade": prob}
        for (nome, _, __), prob in zip(_CLASSES, probs)
    ]

    return {
        "preco_predito": round(preco_predito, 2),
        "variacao_percentual": round(variacao_media, 2),
        "desvio_padrao_pct": round(desvio, 2),
        "ic_95": {"lower": round(ic_lower, 2), "upper": round(ic_upper, 2)},
        "classificacoes": classificacoes,
        "fonte_predicao": "simulado",
    }


# ---------------------------------------------------------------------------
# Ponto de entrada público
# ---------------------------------------------------------------------------

def prever_valor_carro(
    marca_code: str,
    modelo_code: str,
    ano_code: str,
    ano_predicao: int,
) -> dict:
    dados_fipe = buscar_preco(marca_code, modelo_code, ano_code)
    preco_atual = parse_preco(dados_fipe["price"])
    ano_fabricacao = int(ano_code.split("-")[0])
    combustivel_code = int(ano_code.split("-")[1])

    if _modelo_disponivel():
        predicao = _prever_com_modelo(
            preco_atual, marca_code, modelo_code,
            combustivel_code, ano_fabricacao, ano_predicao,
        )
    else:
        predicao = _prever_simulado(
            preco_atual, marca_code, modelo_code, ano_code, ano_predicao,
        )

    return {
        "dados_fipe": dados_fipe,
        "preco_fipe_base": round(preco_atual, 2),
        **predicao,
    }
