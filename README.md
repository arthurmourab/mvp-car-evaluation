# MVP — Avaliação de Carros com Machine Learning

## Descrição

Este projeto implementa um modelo de Machine Learning para classificar carros
em quatro categorias de avaliação: **Inaceitável**, **Aceitável**, **Bom** e
**Muito Bom**, com base em seis atributos (preço de compra, custo de manutenção,
número de portas, capacidade de passageiros, tamanho do porta-malas e segurança).

O modelo foi treinado com o dataset
[Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation)
do UCI Machine Learning Repository, utilizando quatro algoritmos de classificação
(KNN, Árvore de Decisão, Naive Bayes e SVM). O melhor modelo (SVM) foi integrado
a uma aplicação web full stack desenvolvida com Flask.

## Estrutura do Projeto
```
├── models/                  # Artefatos do modelo treinado
│   ├── melhor_modelo.pkl
│   ├── feature_encoder.pkl
│   └── class_inverse.pkl
├── static/
│   └── style.css            # Estilos da aplicação
├── templates/
│   └── index.html           # Front-end da aplicação
├── app.py                   # Back-end Flask
├── test_model.py            # Testes automatizados (PyTest)
├── requirements.txt         # Dependências do projeto
├── relatorio_machine_learning.ipynb  # Notebook com o processo de ML
└── README.md
```

## Como Executar

### 1. Clonar o repositório
```bash
git clone https://github.com/arthurmourab/mvp-car-evaluation.git
cd mvp-car-evaluation
```

### 2. Criar e ativar o ambiente virtual
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3. Instalar as dependências
```bash
pip install -r requirements.txt
```

### 4. Executar a aplicação
```bash
python app.py
```

Acesse no navegador: http://localhost:5000

### 5. Executar os testes
```bash
pytest test_model.py -v
```

## Notebook no Google Colab
[Link para Google Colab](https://colab.research.google.com/drive/1RDnesCyP_UBcghUrmJEgNX4kpQm2PbqL?usp=sharing)

## Vídeo de Demonstração

[Link para o vídeo](https://drive.google.com/file/d/1EpGKtqV6zFxJYEvgopFuTEUTAwWynaTS/view?usp=sharing)
