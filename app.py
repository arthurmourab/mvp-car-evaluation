"""
Aplicação Full Stack para classificação de carros.
Utiliza um modelo de Machine Learning (SVM) treinado com o dataset
Car Evaluation do UCI Machine Learning Repository.
"""

from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

# Inicialização da aplicação Flask
app = Flask(__name__)

# Caminhos dos artefatos do modelo
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Carga dos artefatos do modelo (executado uma vez ao iniciar a aplicação)
modelo = joblib.load(os.path.join(MODEL_DIR, 'melhor_modelo.pkl'))
feature_encoder = joblib.load(os.path.join(MODEL_DIR, 'feature_encoder.pkl'))
class_inverse = joblib.load(os.path.join(MODEL_DIR, 'class_inverse.pkl'))

# Opções válidas para cada atributo do formulário
OPCOES = {
    'buying':   ['low', 'med', 'high', 'vhigh'],
    'maint':    ['low', 'med', 'high', 'vhigh'],
    'doors':    ['2', '3', '4', '5more'],
    'persons':  ['2', '4', 'more'],
    'lug_boot': ['small', 'med', 'big'],
    'safety':   ['low', 'med', 'high'],
}

# Labels em português para exibição no formulário
LABELS_OPCOES = {
    'buying':   {'low': 'Baixo', 'med': 'Médio', 'high': 'Alto', 'vhigh': 'Muito Alto'},
    'maint':    {'low': 'Baixo', 'med': 'Médio', 'high': 'Alto', 'vhigh': 'Muito Alto'},
    'doors':    {'2': '2 portas', '3': '3 portas', '4': '4 portas', '5more': '5 ou mais'},
    'persons':  {'2': '2 pessoas', '4': '4 pessoas', 'more': '5 ou mais'},
    'lug_boot': {'small': 'Pequeno', 'med': 'Médio', 'big': 'Grande'},
    'safety':   {'low': 'Baixo', 'med': 'Médio', 'high': 'Alto'},
}

# Labels amigáveis para exibição dos resultados
LABELS_CLASSE = {
    'unacc': 'Inaceitável',
    'acc':   'Aceitável',
    'good':  'Bom',
    'vgood': 'Muito Bom',
}


@app.route('/', methods=['GET'])
def index():
    """Exibe o formulário de entrada de dados."""
    return render_template('index.html', opcoes=OPCOES, labels_opcoes=LABELS_OPCOES)


@app.route('/predict', methods=['POST'])
def predict():
    """Recebe os dados do formulário, faz a predição e exibe o resultado."""

    # Coleta dos dados do formulário
    dados = {
        'buying':   request.form['buying'],
        'maint':    request.form['maint'],
        'doors':    request.form['doors'],
        'persons':  request.form['persons'],
        'lug_boot': request.form['lug_boot'],
        'safety':   request.form['safety'],
    }

    # Criação do DataFrame com os dados de entrada
    df_entrada = pd.DataFrame([dados])

    # Codificação e predição
    entrada_encoded = pd.DataFrame(
        feature_encoder.transform(df_entrada),
        columns=df_entrada.columns
    )
    predicao_num = modelo.predict(entrada_encoded)
    predicao_classe = class_inverse[predicao_num[0]]
    predicao_label = LABELS_CLASSE[predicao_classe]

    return render_template(
        'index.html',
        opcoes=OPCOES,
        labels_opcoes=LABELS_OPCOES,
        resultado=predicao_label,
        classe=predicao_classe,
        dados=dados
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)
