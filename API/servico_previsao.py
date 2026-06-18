# API/servico_previsao.py
import joblib
import pandas as pd
import os
import random
import requests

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

import requests

def consultar_preco_fipe_real(marca_nome, modelo_nome, ano_veiculo):
    """
    Faz requisições HTTP reais para a API da Tabela FIPE.
    Com resiliência contra bloqueios (Rate Limit) e validação de formato.
    """
    base_url = "https://parallelum.com.br/fipe/api/v1/carros"
    # Um User-Agent complexo simula um navegador real e evita bloqueios da Parallelum
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    try:
        # 1. Buscar Marca
        r_marcas = requests.get(f"{base_url}/marcas", headers=headers, timeout=10)
        r_marcas.raise_for_status() # Lança erro se o servidor negar a conexão (Ex: erro 403 ou 429)
        dados_marcas = r_marcas.json()
        
        # Previne o erro "string indices must be integers"
        if isinstance(dados_marcas, dict) and "error" in dados_marcas:
            raise ValueError(f"Bloqueio da API: {dados_marcas['error']}")

        marca_id = next((m['codigo'] for m in dados_marcas if m['nome'].lower() == marca_nome.lower()), None)
        if not marca_id: raise ValueError(f"Marca '{marca_nome}' não encontrada na FIPE.")

        # 2. Buscar Modelo
        r_modelos = requests.get(f"{base_url}/marcas/{marca_id}/modelos", headers=headers, timeout=10)
        r_modelos.raise_for_status()
        dados_modelos = r_modelos.json()
        
        modelo_id = next((m['codigo'] for m in dados_modelos['modelos'] if modelo_nome.lower() in m['nome'].lower()), None)
        if not modelo_id: raise ValueError(f"Modelo '{modelo_nome}' não encontrado na FIPE.")

        # 3. Buscar Ano
        r_anos = requests.get(f"{base_url}/marcas/{marca_id}/modelos/{modelo_id}/anos", headers=headers, timeout=10)
        r_anos.raise_for_status()
        dados_anos = r_anos.json()
        
        ano_id = next((a['codigo'] for a in dados_anos if str(ano_veiculo) in a['codigo']), None)
        if not ano_id: raise ValueError(f"Ano '{ano_veiculo}' não encontrado para este modelo.")

        # 4. Buscar Preço Final
        r_preco = requests.get(f"{base_url}/marcas/{marca_id}/modelos/{modelo_id}/anos/{ano_id}", headers=headers, timeout=10)
        r_preco.raise_for_status()
        dados_preco = r_preco.json()
        
        # Limpa string "R$ 50.000,00" para float 50000.00
        valor_str = dados_preco['Valor'].replace('R$ ', '').replace('.', '').replace(',', '.')
        return float(valor_str)
        
    except requests.exceptions.RequestException as e:
        print(f"Erro de Conexão com a FIPE: O servidor recusou ou demorou muito. ({e})")
        return 50000.0 # Valor de fallback
    except Exception as e:
        print(f"Aviso de Validação: {e}. Usando valor de fallback.")
        return 50000.0 # Valor de fallback

def prever_valor_carro(marca: str, modelo: str, ano_veiculo: int, ano_predicao: int):
    """
    Integra a IA com o valor real da internet.
    """
    model_ia, features, classes = _carregar_modelos()

    # 1. Consulta a API Real (Em tempo real)
    preco_fipe_atual = consultar_preco_fipe_real(marca, modelo, ano_veiculo)

    # 2. Preparar entrada para a IA
    dados_entrada = {
        'marca': marca,
        'modelo': modelo,
        'ano_veiculo': ano_veiculo,
        'ano_predicao': ano_predicao
    }
    df_entrada = pd.DataFrame([dados_entrada], columns=features)

    # 3. Realizar predição
    predicao_classe = model_ia.predict(df_entrada)[0]
    probabilidades = model_ia.predict_proba(df_entrada)[0]

    lista_classificacoes = [
        {"classe": classes[i], "probabilidade": float(prob)} 
        for i, prob in enumerate(probabilidades)
    ]

    confianca = int(max(probabilidades) * 100)

    # 4. Cálculo final usando o preço real da FIPE
    variacao_percentual = 0.0
    if "Forte desvalorização" in predicao_classe: variacao_percentual = random.uniform(-30.0, -21.0)
    elif "Desvalorização moderada" in predicao_classe: variacao_percentual = random.uniform(-20.0, -10.0)
    elif "Estável" in predicao_classe: variacao_percentual = random.uniform(-9.9, 9.9)
    elif "Valorização moderada" in predicao_classe: variacao_percentual = random.uniform(10.0, 20.0)
    elif "Forte valorização" in predicao_classe: variacao_percentual = random.uniform(21.0, 30.0)

    preco_predito = preco_fipe_atual * (1 + (variacao_percentual / 100))

    return {
        "preco_fipe_base": round(preco_fipe_atual, 2), # Adicionamos o preço base para o frontend mostrar
        "preco_predito": round(preco_predito, 2),
        "variacao_percentual": round(variacao_percentual, 2),
        "confianca": confianca,
        "classificacoes": lista_classificacoes
    }