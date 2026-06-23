import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# Configurações do seu horizonte temporal
ANOS_PREDICAO_RANGE = [1, 2, 3, 4, 5]  # Intervalos de anos que o modelo vai tentar prever

CLASSES = [
    "Forte desvalorização  (> −20%)",
    "Desvalorização moderada (−10 a −20%)",
    "Estável  (±10%)",
    "Valorização moderada (+10 a +20%)",
    "Forte valorização  (> +20%)",
]

LIMITES = [-20.0, -10.0, 10.0, 20.0]  # Fronteiras entre as classes de desvalorização

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "dados", "fipe_historico.csv")
MODEL_DIR = os.path.join(BASE_DIR, "modelos")

def classificar(variacao_pct: float) -> str:
    if variacao_pct < LIMITES[0]: return CLASSES[0]
    elif variacao_pct < LIMITES[1]: return CLASSES[1]
    elif variacao_pct <= LIMITES[2]: return CLASSES[2]
    elif variacao_pct <= LIMITES[3]: return CLASSES[3]
    return CLASSES[4]

def gerar_amostras(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrupa o mesmo carro (Marca + Modelo + Ano de Fabricação)
    e compara o preço em diferentes Anos de Referência da FIPE.
    """
    amostras = []
    
    # Agrupa pelo carro exato
    grupos = df.groupby(["marca", "modelo", "anoModelo"])

    for (marca, modelo, ano_modelo), grupo in grupos:
        # Ordena cronologicamente pelas tabelas FIPE
        grupo = grupo.sort_values("anoReferencia")
        
        anos_ref = grupo["anoReferencia"].values
        precos = grupo["valor"].values

        for i in range(len(anos_ref)):          # Ano base da consulta
            for j in range(i + 1, len(anos_ref)): # Ano futuro da consulta
                
                anos_diff = int(anos_ref[j] - anos_ref[i])
                
                # Só nos importamos com o intervalo se ele estiver no nosso alvo (1 a 5 anos)
                if anos_diff not in ANOS_PREDICAO_RANGE:
                    continue

                # Cálculo de desvalorização/valorização real do carro
                variacao_total = ((precos[j] - precos[i]) / precos[i]) * 100
                
                # Idade que o carro tinha no ano da primeira consulta
                idade_veiculo = int(anos_ref[i] - ano_modelo)

                amostras.append({
                    "marca": marca,
                    "modelo": modelo,
                    "idade_veiculo": idade_veiculo,
                    "anos_predicao": anos_diff,
                    "preco_base": precos[i],
                    "variacao_total_pct": variacao_total,
                    "classe": classificar(variacao_total),
                })

    return pd.DataFrame(amostras)

def treinar():
    print("--- Iniciando Motor de IA de Carros ---")
    
    if not os.path.exists(CSV_PATH):
        print(f"Erro: Arquivo não encontrado em {CSV_PATH}")
        return

    # 1. Leitura e Limpeza dos Dados Reais
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=['marca', 'modelo', 'anoModelo', 'anoReferencia', 'valor'])
    
    # Amostragem Inteligente: Sorteia 20% dos carros, mas mantém todo o histórico deles
    carros_unicos = df[['marca', 'modelo', 'anoModelo']].drop_duplicates()
    carros_amostra = carros_unicos.sample(frac=0.20, random_state=42)
    df = df.merge(carros_amostra, on=['marca', 'modelo', 'anoModelo'])
    
    print(f"Registros após amostragem inteligente: {len(df)}")

    # 2. Geração da Lógica Temporal
    amostras = gerar_amostras(df)
    if len(amostras) < 50:
        print(f"Amostras geradas insuficientes ({len(amostras)}). Seu CSV precisa de mais histórico do mesmo carro.")
        return

    print(f"Amostras de treinamento geradas com sucesso: {len(amostras)}")
    print("\nDistribuição de classes encontradas na realidade:")
    print(amostras["classe"].value_counts())

    # 3. Encoding (Transformar texto em números para a IA)
    le_marca = LabelEncoder()
    le_modelo = LabelEncoder()
    le_classe = LabelEncoder()

    amostras["marca_enc"] = le_marca.fit_transform(amostras["marca"].astype(str))
    amostras["modelo_enc"] = le_modelo.fit_transform(amostras["modelo"].astype(str))
    amostras["classe_enc"] = le_classe.fit_transform(amostras["classe"])

    # Estrutura simplificada sem o combustível
    FEATURES = ["marca_enc", "modelo_enc", "idade_veiculo", "anos_predicao", "preco_base"]

    X = amostras[FEATURES].values
    y_cls = amostras["classe_enc"].values
    y_reg = amostras["variacao_total_pct"].values

    # 4. Classificador — Prediz a categoria geral
    print("\nTreinando Classificador...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_cls = cross_val_score(clf, X, y_cls, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"-> Acurácia Validada (CV): {scores_cls.mean():.2%} ± {scores_cls.std():.2%}")
    clf.fit(X, y_cls)

    # 5. Regressor — Prediz o percentual exato
    print("\nTreinando Regressor...")
    reg = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    scores_reg = cross_val_score(reg, X, y_reg, cv=5, scoring="r2", n_jobs=-1)
    print(f"-> R² Validado (CV): {scores_reg.mean():.3f} ± {scores_reg.std():.3f}")
    reg.fit(X, y_reg)

    # 5.1 Calcular e salvar o RMSE real do regressor
    from sklearn.metrics import mean_squared_error
    import numpy as np
    y_pred_reg = reg.predict(X)
    rmse = np.sqrt(mean_squared_error(y_reg, y_pred_reg))
    print(f"-> RMSE do Regressor (treino): {rmse:.2f} p.p.")

    # 6. Salvar Inteligência
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, os.path.join(MODEL_DIR, "car_model.pkl"))
    joblib.dump(reg, os.path.join(MODEL_DIR, "car_regressor.pkl"))
    joblib.dump(rmse, os.path.join(MODEL_DIR, "car_rmse.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "car_features.pkl"))
    joblib.dump(le_classe.classes_.tolist(), os.path.join(MODEL_DIR, "car_classes.pkl"))
    
    # Salva os encoders para a API saber como traduzir os nomes que o usuário digitar
    joblib.dump(
        {"marca": le_marca, "modelo": le_modelo, "classe": le_classe},
        os.path.join(MODEL_DIR, "car_encoders.pkl"),
    )

    print("\n[OK] Modelos salvos com sucesso na pasta 'modelos/'")

if __name__ == "__main__":
    treinar()