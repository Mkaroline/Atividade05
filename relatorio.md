# Relatório do 5º Projeto - Sistemas Inteligentes

## 1. Introdução
Este projeto consistiu na construção e treinamento de uma rede neural do tipo Multilayer Perceptron (MLP) utilizando PyTorch para a classificação de conexões de rede como "normais" ou "ataques" (classificação binária), baseando-se no dataset NSL-KDD.

## 2. Metodologia
- **Preparação de Dados**:
    - Carregamento dos conjuntos de treino e teste.
    - Atribuição de nomes às colunas e descarte da coluna `difficulty_level`.
    - Codificação One-Hot para atributos categóricos (`protocol_type`, `service`, `flag`).
    - Binarização do rótulo (Normal = 0, Ataque = 1).
    - Normalização Z-score dos atributos numéricos utilizando as estatísticas do conjunto de treino.
- **Arquitetura da MLP**:
    - Camada de entrada condizente com o número de atributos (após One-Hot encoding).
    - Duas camadas ocultas com 128 e 64 neurônios, respectivamente, utilizando ativação ReLU.
    - Camada de saída com 1 neurônio e sem função de ativação (integrada ao `BCEWithLogitsLoss`).
- **Treinamento**:
    - Otimizador: Adam.
    - Função de Perda: BCEWithLogitsLoss.
    - Épocas: 50.
    - Divisão de Validação: 20% do conjunto de treino (sem embaralhamento após divisão).
    - Tamanho do lote (batch size): 256.

## 3. Resultados Obtidos
Após 50 épocas de treinamento, o modelo apresentou os seguintes resultados no conjunto de teste (`KDDTest+.txt`):

- **Acurácia**: 0.7876
- **Precisão**: 0.9271
- **Recall**: 0.6804
- **F1-Score**: 0.7848

As curvas de perda e a matriz de confusão foram geradas e salvas nos arquivos `loss_curves.png` e `confusion_matrix.png`.

## 4. Análise e Conclusões

### 4.1. Falso Negativo vs. Falso Positivo
**Qual tipo de erro é mais crítico: um falso negativo (ataque classificado como normal) ou um falso positivo (conexão normal classificada como ataque)?**

Em um sistema de detecção de intrusão (IDS) em produção, o **falso negativo (FN)** é significativamente mais crítico. Um falso negativo significa que uma tentativa de invasão ou ataque foi ignorada pelo sistema e tratada como tráfego legítimo, permitindo que a ameaça comprometa a infraestrutura. Por outro lado, um falso positivo (FP) gera apenas um alarme falso, o que pode causar inconveniência operacional (sobrecarga de analistas de segurança), mas não expõe o sistema a riscos diretos de segurança.

### 4.2. Impacto na Definição do Limiar de Decisão
**Como essa escolha afeta a definição do limiar de decisão?**

Dado que o falso negativo é mais crítico, o limiar de decisão (threshold) deve ser ajustado para priorizar o **Recall** em detrimento da Precisão. Para reduzir os falsos negativos, deve-se **diminuir** o limiar de decisão (por exemplo, de 0,5 para 0,3). Isso torna o modelo mais sensível, classificando conexões como "ataque" com uma confiança menor, o que garante que mais ataques sejam capturados, mesmo ao custo de aumentar o número de falsos positivos.

### 4.3. Adequação da Rede Adaline
**Conclusão sobre a adequação da rede Adaline para este problema:**

A rede Adaline (Adaptive Linear Neuron) **não é adequada** para este problema. Como destacado na introdução do projeto, as características dos ataques DoS e do tráfego legítimo frequentemente se sobrepõem no espaço de atributos de forma não-linear, o que significa que não existe um hiperplano (uma linha reta em 2D) capaz de separá-los adequadamente. Por ser um classificador puramente linear, a Adaline seria incapaz de capturar as complexas relações e padrões não-lineares presentes no dataset NSL-KDD, resultando em um desempenho de classificação pobre em comparação com a MLP, que utiliza camadas ocultas e funções de ativação não-lineares para mapear tais fronteiras de decisão complexas.
