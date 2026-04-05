"""
Testes automatizados para validação do modelo de Machine Learning.
Garante que o modelo atenda aos requisitos mínimos de desempenho,
impedindo a implantação de modelos com qualidade inferior.
"""

import joblib
import pandas as pd
import numpy as np
import os
import pytest
from sklearn.metrics import accuracy_score, f1_score

# Caminhos dos artefatos
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Thresholds mínimos de desempenho
# (definidos com base nos resultados obtidos no notebook)
THRESHOLD_ACURACIA = 0.90
THRESHOLD_F1_MACRO = 0.85


@pytest.fixture
def modelo():
    """Carrega o modelo treinado."""
    return joblib.load(os.path.join(MODEL_DIR, 'melhor_modelo.pkl'))


@pytest.fixture
def feature_encoder():
    """Carrega o encoder das features."""
    return joblib.load(os.path.join(MODEL_DIR, 'feature_encoder.pkl'))


@pytest.fixture
def class_inverse():
    """Carrega o mapeamento inverso de classes."""
    return joblib.load(os.path.join(MODEL_DIR, 'class_inverse.pkl'))


@pytest.fixture
def dataset():
    """Carrega o dataset original para validação."""
    colunas = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
    return pd.read_csv(url, header=None, names=colunas)


# =====================================================================
# Testes de carregamento dos artefatos
# =====================================================================

def test_modelo_carregado(modelo):
    """Verifica se o modelo foi carregado corretamente."""
    assert modelo is not None, "Falha ao carregar o modelo"


def test_feature_encoder_carregado(feature_encoder):
    """Verifica se o encoder de features foi carregado corretamente."""
    assert feature_encoder is not None, "Falha ao carregar o feature encoder"


def test_class_inverse_carregado(class_inverse):
    """Verifica se o mapeamento de classes foi carregado corretamente."""
    assert class_inverse is not None, "Falha ao carregar o mapeamento de classes"
    assert len(class_inverse) == 4, "Mapeamento deve conter 4 classes"


# =====================================================================
# Testes de desempenho do modelo
# =====================================================================

def test_acuracia_minima(modelo, feature_encoder, dataset):
    """Verifica se a acurácia do modelo está acima do threshold mínimo."""
    X = dataset.drop('class', axis=1)
    y_real = dataset['class']

    class_mapping = {'unacc': 0, 'acc': 1, 'good': 2, 'vgood': 3}
    y_real_encoded = y_real.map(class_mapping).values

    X_encoded = pd.DataFrame(
        feature_encoder.transform(X),
        columns=X.columns
    )
    y_pred = modelo.predict(X_encoded)

    acuracia = accuracy_score(y_real_encoded, y_pred)

    assert acuracia >= THRESHOLD_ACURACIA, (
        f"Acurácia ({acuracia:.4f}) abaixo do threshold mínimo ({THRESHOLD_ACURACIA})"
    )


def test_f1_macro_minimo(modelo, feature_encoder, dataset):
    """Verifica se o F1-score macro está acima do threshold mínimo."""
    X = dataset.drop('class', axis=1)
    y_real = dataset['class']

    class_mapping = {'unacc': 0, 'acc': 1, 'good': 2, 'vgood': 3}
    y_real_encoded = y_real.map(class_mapping).values

    X_encoded = pd.DataFrame(
        feature_encoder.transform(X),
        columns=X.columns
    )
    y_pred = modelo.predict(X_encoded)

    f1 = f1_score(y_real_encoded, y_pred, average='macro')

    assert f1 >= THRESHOLD_F1_MACRO, (
        f"F1 macro ({f1:.4f}) abaixo do threshold mínimo ({THRESHOLD_F1_MACRO})"
    )


# =====================================================================
# Testes de predição individual
# =====================================================================

def test_predicao_carro_ruim(modelo, feature_encoder, class_inverse):
    """Um carro caro, manutenção cara, 2 lugares e segurança baixa deve ser inaceitável."""
    carro = pd.DataFrame([{
        'buying': 'vhigh', 'maint': 'vhigh', 'doors': '2',
        'persons': '2', 'lug_boot': 'small', 'safety': 'low'
    }])

    carro_encoded = pd.DataFrame(
        feature_encoder.transform(carro),
        columns=carro.columns
    )
    predicao = class_inverse[modelo.predict(carro_encoded)[0]]

    assert predicao == 'unacc', (
        f"Carro com características ruins deveria ser 'unacc', mas foi '{predicao}'"
    )


def test_predicao_carro_bom(modelo, feature_encoder, class_inverse):
    """Um carro barato, manutenção barata, 4+ lugares e segurança alta deve ser bem avaliado."""
    carro = pd.DataFrame([{
        'buying': 'low', 'maint': 'low', 'doors': '4',
        'persons': '4', 'lug_boot': 'big', 'safety': 'high'
    }])

    carro_encoded = pd.DataFrame(
        feature_encoder.transform(carro),
        columns=carro.columns
    )
    predicao = class_inverse[modelo.predict(carro_encoded)[0]]

    assert predicao in ('good', 'vgood'), (
        f"Carro com boas características deveria ser 'good' ou 'vgood', mas foi '{predicao}'"
    )


def test_formato_saida(modelo, feature_encoder, class_inverse):
    """Verifica se a saída da predição é uma classe válida."""
    carro = pd.DataFrame([{
        'buying': 'med', 'maint': 'med', 'doors': '3',
        'persons': '4', 'lug_boot': 'med', 'safety': 'med'
    }])

    carro_encoded = pd.DataFrame(
        feature_encoder.transform(carro),
        columns=carro.columns
    )
    predicao = class_inverse[modelo.predict(carro_encoded)[0]]

    classes_validas = {'unacc', 'acc', 'good', 'vgood'}
    assert predicao in classes_validas, (
        f"Classe '{predicao}' não é válida. Esperado: {classes_validas}"
    )
