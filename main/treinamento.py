import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def gerar_dados_sinteticos_carros():
    np.random.seed(42)

    modelos_por_marca = {
        'Fiat':       ['Uno', 'Palio', 'Argo', 'Strada', 'Toro'],
        'Volkswagen': ['Gol', 'Polo', 'T-Cross', 'Virtus', 'Saveiro'],
        'Chevrolet':  ['Onix', 'Tracker', 'S10', 'Spin', 'Cruze'],
        'Toyota':     ['Corolla', 'Hilux', 'Yaris', 'RAV4', 'SW4'],
        'Honda':      ['Civic', 'HR-V', 'City', 'Fit', 'CR-V'],
    }

    classes_alvo = [
        "Forte desvalorização (> -20%)",
        "Desvalorização moderada (-10 a -20%)",
        "Estável (±10%)",
        "Valorização moderada (+10 a +20%)",
        "Forte valorização (> +20%)",
    ]

    registros = []
    for marca, lista_modelos in modelos_por_marca.items():
        for modelo in lista_modelos:
            for ano_veiculo in range(2010, 2025):
                for ano_predicao in range(2025, 2030):
                    idade = ano_predicao - ano_veiculo

                    # Pesos mais equilibrados para o modelo aprender todas as classes
                    if idade <= 2:
                        pesos = [0.05, 0.10, 0.25, 0.35, 0.25]
                    elif idade <= 5:
                        pesos = [0.10, 0.25, 0.30, 0.25, 0.10]
                    elif idade <= 10:
                        pesos = [0.25, 0.30, 0.25, 0.15, 0.05]
                    else:
                        pesos = [0.35, 0.30, 0.20, 0.10, 0.05]

                    # Gera 4 amostras por combinação para aumentar o dataset
                    for _ in range(4):
                        classe = np.random.choice(classes_alvo, p=pesos)
                        registros.append({
                            'marca': marca,
                            'modelo': modelo,
                            'ano_veiculo': ano_veiculo,
                            'ano_predicao': ano_predicao,
                            'classe_valorizacao': classe,
                        })

    return pd.DataFrame(registros)


def treinar_modelo():
    print("--- Iniciando Treinamento do Modelo de Carros ---")

    df = gerar_dados_sinteticos_carros()
    print(f"Dataset gerado: {len(df)} registros | {df['marca'].nunique()} marcas | {df['modelo'].nunique()} modelos")
    print("\nDistribuição das classes:")
    print(df['classe_valorizacao'].value_counts())

    features = ['marca', 'modelo', 'ano_veiculo', 'ano_predicao']
    target = 'classe_valorizacao'

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTreino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")

    numerical_features = ['ano_veiculo', 'ano_predicao']
    categorical_features = ['marca', 'modelo']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ])

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            random_state=42,
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=3,
            class_weight='balanced',  # compensa automaticamente classes raras
        )),
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)

    print(f"\nAcurácia nos 20% de teste: {acuracia:.2%}")
    print("\nRelatório por classe:")
    print(classification_report(y_test, y_pred, zero_division=0))

    os.makedirs('modelos', exist_ok=True)
    joblib.dump(model, 'modelos/car_model.pkl')
    joblib.dump(features, 'modelos/car_features.pkl')
    joblib.dump(model.classes_, 'modelos/car_classes.pkl')

    print("\nModelo salvo com sucesso em 'modelos/'")


if __name__ == '__main__':
    treinar_modelo()