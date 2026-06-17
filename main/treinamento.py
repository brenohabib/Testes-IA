# main/treinamento.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def gerar_dados_sinteticos_carros():
    """Gera um dataset fictício de carros para treinar o modelo."""
    np.random.seed(42)
    tamanho = 1000
    
    marcas = ['Fiat', 'Volkswagen', 'Chevrolet', 'Toyota', 'Honda']
    modelos = ['Hatch Clássico', 'Sedan Premium', 'SUV Compacto', 'Picape']
    
    df = pd.DataFrame({
        'marca': np.random.choice(marcas, tamanho),
        'modelo': np.random.choice(modelos, tamanho),
        'ano_veiculo': np.random.randint(2010, 2025, tamanho),
        'ano_predicao': np.random.randint(2025, 2030, tamanho)
    })
    
    classes_alvo = [
        "Forte desvalorização (> -20%)",
        "Desvalorização moderada (-10 a -20%)",
        "Estável (±10%)",
        "Valorização moderada (+10 a +20%)",
        "Forte valorização (> +20%)"
    ]
    df['classe_valorizacao'] = np.random.choice(classes_alvo, tamanho)
    
    return df

def treinar_modelo():
    print("--- Iniciando Treinamento do Modelo de Carros ---")
    
    df = gerar_dados_sinteticos_carros()

    # 1. Definir Features e Target conforme a especificação da API
    features = ['marca', 'modelo', 'ano_veiculo', 'ano_predicao']
    target = 'classe_valorizacao'
    
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 2. Pipeline de Pré-processamento e Modelo
    numerical_features = ['ano_veiculo', 'ano_predicao']
    categorical_features = ['marca', 'modelo']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

    # Utilizando RandomForest para lidar melhor com a complexidade de anos e categorias
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=100))
    ])

    # 3. Treinamento
    model.fit(X_train, y_train)

    # 4. Salvar Modelos
    os.makedirs('modelos', exist_ok=True)
    joblib.dump(model, 'modelos/car_model.pkl')
    joblib.dump(features, 'modelos/car_features.pkl')
    joblib.dump(model.classes_, 'modelos/car_classes.pkl')
    
    print("Modelo treinado e salvo com sucesso na pasta 'modelos/'")

if __name__ == '__main__':
    treinar_modelo()