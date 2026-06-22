import math
import os
import random
import joblib
import pandas as pd

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_BASE_DIR, "modelos")
_CSV_PATH = os.path.join(_BASE_DIR, "dados", "fipe_historico.csv")

_CLASSES = [
    ("Forte desvalorização  (> −20%)",          (-35.0, -21.0), -28.0),
    ("Desvalorização moderada (−10 a −20%)",    (-20.0, -10.0), -15.0),
    ("Estável  (±10%)",                         ( -9.9,   9.9),   0.0),
    ("Valorização moderada (+10 a +20%)",        ( 10.0,  20.0),  15.0),
    ("Forte valorização  (> +20%)",              ( 21.0,  35.0),  28.0),
]

_Z95 = 1.96
_ANO_REF = 2025

_cache: dict = {}

def carregar_opcoes_veiculos():
    """Função offline para alimentar os selects do frontend"""
    if not os.path.exists(_CSV_PATH): return {}
    df = pd.read_csv(_CSV_PATH, usecols=['marca', 'modelo'])
    opcoes = {}
    for marca in df['marca'].dropna().unique():
        opcoes[marca] = sorted(df[df['marca'] == marca]['modelo'].dropna().unique().tolist())
    return opcoes

def _buscar_preco_base_csv(marca: str, modelo: str, ano: int) -> float:
    """Busca o preço mais recente do carro no próprio CSV, substituindo a API online"""
    if not os.path.exists(_CSV_PATH): return 50000.0
    df = pd.read_csv(_CSV_PATH)
    filtro = df[(df['marca'] == marca) & (df['modelo'] == modelo) & (df['anoModelo'] == ano)]
    if filtro.empty: return 50000.0
    return float(filtro.sort_values('anoReferencia', ascending=False).iloc[0]['valor'])

def _modelo_disponivel() -> bool:
    return os.path.exists(os.path.join(_MODEL_DIR, "car_model.pkl"))

def _carregar():
    if _cache: return _cache
    _cache["clf"] = joblib.load(os.path.join(_MODEL_DIR, "car_model.pkl"))
    _cache["reg"] = joblib.load(os.path.join(_MODEL_DIR, "car_regressor.pkl"))
    _cache["enc"] = joblib.load(os.path.join(_MODEL_DIR, "car_encoders.pkl"))
    _cache["classes"] = joblib.load(os.path.join(_MODEL_DIR, "car_classes.pkl"))
    return _cache

# ---------------------------------------------------------------------------
# Predição com modelo treinado
# ---------------------------------------------------------------------------
def _prever_com_modelo(
    preco_atual: float,
    marca_nome: str,
    modelo_nome: str,
    ano_fabricacao: int,
    ano_predicao: int,
) -> dict:
    m = _carregar()
    clf, reg, enc = m["clf"], m["reg"], m["enc"]
    classes_nomes = m["classes"]

    def encode(encoder, valor):
        try: return encoder.transform([str(valor)])[0]
        except ValueError: return -1

    idade = _ANO_REF - ano_fabricacao
    anos_pred = ano_predicao - _ANO_REF

    # Combina com as features do nosso treinamento offline:
    # ["marca_enc", "modelo_enc", "idade_veiculo", "anos_predicao", "preco_base"]
    X = [[
        encode(enc["marca"], marca_nome),
        encode(enc["modelo"], modelo_nome),
        idade,
        anos_pred,
        preco_atual,
    ]]

    probs = clf.predict_proba(X)[0]
    variacao_media = float(reg.predict(X)[0])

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
# Predição simulada (fallback)
# ---------------------------------------------------------------------------
def _prever_simulado(preco_atual: float, marca_nome: str, modelo_nome: str, ano_predicao: int) -> dict:
    semente = hash(f"{marca_nome}{modelo_nome}{ano_predicao}") % 100_000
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
def prever_valor_carro(marca_nome: str, modelo_nome: str, ano_veiculo: int, ano_predicao: int) -> dict:
    
    # 1. Substituímos a chamada da API FIPE pela busca no CSV local
    preco_atual = _buscar_preco_base_csv(marca_nome, modelo_nome, ano_veiculo)
    
    # Mock visual para o dicionário que a sua interface espera receber
    dados_fipe_mock = {
        "brand": marca_nome,
        "model": modelo_nome,
        "referenceMonth": "Base CSV Histórica",
        "codeFipe": "N/A",
        "fuel": "N/A"
    }

    if _modelo_disponivel():
        predicao = _prever_com_modelo(preco_atual, marca_nome, modelo_nome, ano_veiculo, ano_predicao)
    else:
        predicao = _prever_simulado(preco_atual, marca_nome, modelo_nome, ano_predicao)

    return {
        "dados_fipe": dados_fipe_mock,
        "preco_fipe_base": round(preco_atual, 2),
        **predicao,
    }