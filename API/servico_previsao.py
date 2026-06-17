# API/servico_previsao.py
import joblib
import pandas as pd
import os
import random

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'modelos', 'car_model.pkl')
FEATURES_PATH = os.path.join(BASE_DIR, 'modelos', 'car_features.pkl')
CLASSES_PATH = os.path.join(BASE_DIR, 'modelos', 'car_classes.pkl')

_model = None
_features = None
_classes = None

def _carregar_modelos():
    global _model, _features, _classes
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Modelos não encontrados. Rode 'python main/treinamento.py' primeiro.")
        _model = joblib.load(MODEL_PATH)
        _features = joblib.load(FEATURES_PATH)
        _classes = joblib.load(CLASSES_PATH)
    return _model, _features, _classes

def prever_valor_carro(marca: str, modelo: str, ano_veiculo: int, ano_predicao: int, preco_fipe_atual: float):
    """
    Atende ao contrato da 'API do Modelo de IA (predição)'.
    Retorna o JSON estruturado para o frontend.
    """
    model_ia, features, classes = _carregar_modelos()

    # 1. Preparar entrada
    dados_entrada = {
        'marca': marca,
        'modelo': modelo,
        'ano_veiculo': ano_veiculo,
        'ano_predicao': ano_predicao
    }
    df_entrada = pd.DataFrame([dados_entrada], columns=features)

    # 2. Realizar predição e extrair probabilidades
    predicao_classe = model_ia.predict(df_entrada)[0]
    probabilidades = model_ia.predict_proba(df_entrada)[0]

    # 3. Montar a lista de classificações (soma deve ser 1.0)
    lista_classificacoes = [
        {"classe": classes[i], "probabilidade": float(prob)} 
        for i, prob in enumerate(probabilidades)
    ]

    # 4. Calcular confiança (baseado na probabilidade da classe vencedora)
    confianca = int(max(probabilidades) * 100)

    # 5. Simular a variação percentual e o preço predito baseado na classe vencedora
    variacao_percentual = 0.0
    if "Forte desvalorização" in predicao_classe:
        variacao_percentual = random.uniform(-30.0, -21.0)
    elif "Desvalorização moderada" in predicao_classe:
        variacao_percentual = random.uniform(-20.0, -10.0)
    elif "Estável" in predicao_classe:
        variacao_percentual = random.uniform(-9.9, 9.9)
    elif "Valorização moderada" in predicao_classe:
        variacao_percentual = random.uniform(10.0, 20.0)
    elif "Forte valorização" in predicao_classe:
        variacao_percentual = random.uniform(21.0, 30.0)

    preco_predito = preco_fipe_atual * (1 + (variacao_percentual / 100))

    return {
        "preco_predito": round(preco_predito, 2),
        "variacao_percentual": round(variacao_percentual, 2),
        "confianca": confianca,
        "classificacoes": lista_classificacoes
    }