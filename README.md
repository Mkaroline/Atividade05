# Projeto 5: Sistemas Inteligentes - Classificação de Intrusão NSL-KDD

## Identificação
*   **Disciplina:** PAM0466 – SISTEMAS INTELIGENTES
*   **Docente:** Pedro Thiago Valério de Souza
*   **Discentes:** 
    *   Maria Karoline
    *   Moises Guilherme

## Descrição do Projeto
Este projeto consiste no desenvolvimento e treinamento de uma rede neural do tipo **Multilayer Perceptron (MLP)** utilizando a biblioteca **PyTorch**. O objetivo principal é a classificação de conexões de rede como "normais" ou "ataques" (classificação binária), utilizando o dataset **NSL-KDD**.

O trabalho abrange desde o pré-processamento de dados (One-Hot Encoding, Normalização Z-score e Binarização de Rótulos) até a análise crítica de métricas de desempenho como Acurácia, Precisão, Recall e F1-Score.

## Estrutura do Repositório
*   `projeto05.ipynb`: Notebook Jupyter contendo a implementação completa, gráficos e respostas detalhadas às questões do projeto.
*   `projeto05.py`: Script Python com a implementação do modelo.
*   `relatorio.md`: Relatório técnico com a análise dos resultados.
*   `KDDTrain+.txt` / `KDDTest+.txt`: Arquivos do dataset NSL-KDD.
*   `loss_curves.png`: Gráfico das curvas de perda durante o treinamento.
*   `confusion_matrix.png`: Matriz de confusão da avaliação final.

## Requisitos
Para executar este projeto, é necessário ter instalado:
*   Python 3.x
*   PyTorch
*   Pandas
*   NumPy
*   Scikit-learn
*   Matplotlib
*   Seaborn

Você pode instalar as dependências rodando:
```bash
pip install pandas numpy torch scikit-learn matplotlib seaborn
```

## Como Executar
1.  Certifique-se de que os arquivos `.txt` do dataset estão na mesma pasta que os scripts.
2.  Abra o arquivo `projeto05.ipynb` em um ambiente Jupyter ou VS Code.
3.  Execute as células em ordem para reproduzir o treinamento e a avaliação.
