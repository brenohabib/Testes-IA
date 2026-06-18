"""
Treina o modelo de predição de valorização/desvalorização de veículos FIPE.

Pipeline:
  1. Lê dados/historico_fipe.csv (gerado por coletar_dados.py)
  2. Gera pares de treinamento: para cada (marca, modelo, combustivel),
     calcula a depreciação total de idade A até idade A+N para vários N
  3. Classifica cada par numa das 5 classes de variação
  4. Treina RandomForestClassifier + RandomForestRegressor
  5. Salva modelos em modelos/
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ANO_REFERENCIA = 2025
ANOS_PREDICAO_RANGE = [1, 2, 3, 4, 5]  # horizontes de predição gerados

CLASSES = [
    "Forte desvalorização  (> −20%)",
    "Desvalorização moderada (−10 a −20%)",
    "Estável  (±10%)",
    "Valorização moderada (+10 a +20%)",
    "Forte valorização  (> +20%)",
]

LIMITES = [-20.0, -10.0, 10.0, 20.0]  # fronteiras entre classes

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH = os.path.join(BASE_DIR, "dados", "historico_fipe.csv")
MODEL_DIR = os.path.join(BASE_DIR, "modelos")


def classificar(variacao_pct: float) -> str:
    if variacao_pct < LIMITES[0]:
        return CLASSES[0]
    elif variacao_pct < LIMITES[1]:
        return CLASSES[1]
    elif variacao_pct <= LIMITES[2]:
        return CLASSES[2]
    elif variacao_pct <= LIMITES[3]:
        return CLASSES[3]
    return CLASSES[4]


def gerar_amostras(df: pd.DataFrame) -> pd.DataFrame:
    """
    Para cada veículo com múltiplos anos disponíveis, gera pares
    (ano_origem → ano_destino) como amostras de treinamento.
    """
    amostras = []
    grupos = df.groupby(["marca_code", "modelo_code", "combustivel_code"])

    for (m_code, mo_code, comb), grupo in grupos:
        grupo = grupo.sort_values("ano_fabricacao")
        anos = grupo["ano_fabricacao"].values
        precos = grupo["preco"].values

        for i in range(len(anos)):          # i = carro mais novo (base atual)
            for j in range(i):             # j < i → ano menor → carro mais velho (estado futuro)
                anos_diff = int(anos[i] - anos[j])
                if anos_diff not in ANOS_PREDICAO_RANGE:
                    continue

                # Quanto o carro mais novo valerá quando envelhecer anos_diff anos
                # (representado pelo preço do carro mais velho de mesmo modelo)
                variacao_total = (precos[j] - precos[i]) / precos[i] * 100
                idade_veiculo = ANO_REFERENCIA - int(anos[i])

                amostras.append({
                    "marca_code": m_code,
                    "modelo_code": mo_code,
                    "combustivel_code": comb,
                    "idade_veiculo": idade_veiculo,
                    "anos_predicao": anos_diff,
                    "preco_base": precos[i],
                    "variacao_total_pct": variacao_total,
                    "classe": classificar(variacao_total),
                })

    return pd.DataFrame(amostras)


def treinar():
    if not os.path.exists(CSV_PATH):
        print(f"Arquivo não encontrado: {CSV_PATH}")
        print("Execute primeiro: python scripts/coletar_dados.py")
        return

    df = pd.read_csv(CSV_PATH)
    print(f"Registros carregados: {len(df)}")

    amostras = gerar_amostras(df)
    if len(amostras) < 50:
        print(f"Amostras insuficientes ({len(amostras)}). Colete mais dados.")
        return

    print(f"Amostras de treinamento geradas: {len(amostras)}")
    print("\nDistribuição de classes:")
    print(amostras["classe"].value_counts())

    # Encoding
    le_marca = LabelEncoder()
    le_modelo = LabelEncoder()
    le_classe = LabelEncoder()

    amostras["marca_enc"] = le_marca.fit_transform(amostras["marca_code"].astype(str))
    amostras["modelo_enc"] = le_modelo.fit_transform(amostras["modelo_code"].astype(str))
    amostras["classe_enc"] = le_classe.fit_transform(amostras["classe"])

    FEATURES = ["marca_enc", "modelo_enc", "combustivel_code",
                 "idade_veiculo", "anos_predicao", "preco_base"]

    X = amostras[FEATURES].values
    y_cls = amostras["classe_enc"].values
    y_reg = amostras["variacao_total_pct"].values

    # Classificador — prediz a classe de variação + probabilidades
    clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_cls = cross_val_score(clf, X, y_cls, cv=cv, scoring="accuracy")
    print(f"\nClassificador — Acurácia CV: {scores_cls.mean():.2%} ± {scores_cls.std():.2%}")
    clf.fit(X, y_cls)

    # Regressor — prediz variação % contínua para o preço final
    reg = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    scores_reg = cross_val_score(reg, X, y_reg, cv=5, scoring="r2")
    print(f"Regressor     — R² CV: {scores_reg.mean():.3f} ± {scores_reg.std():.3f}")
    reg.fit(X, y_reg)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, os.path.join(MODEL_DIR, "car_model.pkl"))
    joblib.dump(reg, os.path.join(MODEL_DIR, "car_regressor.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "car_features.pkl"))
    joblib.dump(le_classe.classes_.tolist(), os.path.join(MODEL_DIR, "car_classes.pkl"))
    joblib.dump(
        {"marca": le_marca, "modelo": le_modelo, "classe": le_classe},
        os.path.join(MODEL_DIR, "car_encoders.pkl"),
    )

    print("\nModelos salvos em modelos/")
    print("  car_model.pkl      — RandomForestClassifier")
    print("  car_regressor.pkl  — RandomForestRegressor")
    print("  car_features.pkl   — lista de features")
    print("  car_classes.pkl    — nomes das classes")
    print("  car_encoders.pkl   — LabelEncoders")


if __name__ == "__main__":
    treinar()
