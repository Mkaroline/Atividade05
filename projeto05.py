import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Preparação dos dados
col_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "attack_type", "difficulty_level"
]

print("Carregando dados...")
train_df = pd.read_csv("Atividade05/KDDTrain+.txt", header=None, names=col_names)
test_df = pd.read_csv("Atividade05/KDDTest+.txt", header=None, names=col_names)

# Descartar a última coluna (difficulty_level)
train_df.drop('difficulty_level', axis=1, inplace=True)
test_df.drop('difficulty_level', axis=1, inplace=True)

# Binarizar o rótulo: normal -> 0; qualquer ataque -> 1
train_df['label'] = train_df['attack_type'].apply(lambda x: 0 if x == 'normal' else 1)
test_df['label'] = test_df['attack_type'].apply(lambda x: 0 if x == 'normal' else 1)

# Descartar attack_type original
train_df.drop('attack_type', axis=1, inplace=True)
test_df.drop('attack_type', axis=1, inplace=True)

# Identificar colunas categóricas e numéricas
cat_cols = ["protocol_type", "service", "flag"]
num_cols = [col for col in train_df.columns if col not in cat_cols + ['label']]

# One-hot encoding e Normalização (Z-score)
# Nota: O enunciado pede Z-score usando apenas estatísticas do conjunto de treino.
scaler = StandardScaler()
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Aplicar One-Hot Encoding
train_cat = ohe.fit_transform(train_df[cat_cols])
test_cat = ohe.transform(test_df[cat_cols])

# Aplicar Normalização
train_num = scaler.fit_transform(train_df[num_cols])
test_num = scaler.transform(test_df[num_cols])

# Concatenar atributos
X_train = np.hstack([train_num, train_cat])
y_train = train_df['label'].values
X_test = np.hstack([test_num, test_cat])
y_test = test_df['label'].values

print(f"Formato dos dados de treino: {X_train.shape}")
print(f"Formato dos dados de teste: {X_test.shape}")

# 2. Implementação da MLP em PyTorch
class MLP(nn.Module):
    def __init__(self, input_size):
        super(MLP, self).__init__()
        # Exemplo de topologia: 2 camadas ocultas (128, 64)
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1) # Sem ativação final (BCEWithLogitsLoss)
        )

    def forward(self, x):
        return self.layers(x)

# Hiperparâmetros
batch_size = 256
learning_rate = 0.001
epochs = 50

# Divisão de validação (20% sem embaralhamento)
split_idx = int(len(X_train) * 0.8)
X_val = X_train[split_idx:]
y_val = y_train[split_idx:]
X_train_final = X_train[:split_idx]
y_train_final = y_train[:split_idx]

# Converter para Tensores
train_dataset = TensorDataset(torch.tensor(X_train_final, dtype=torch.float32), 
                              torch.tensor(y_train_final, dtype=torch.float32).unsqueeze(1))
val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), 
                             torch.tensor(y_test, dtype=torch.float32).unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Instanciar modelo, perda e otimizador
model = MLP(X_train.shape[1])
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 3. Treinamento e monitoramento
train_losses = []
val_losses = []

print("Iniciando treinamento...")
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Validação
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item()
    
    avg_val_loss = running_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    
    if (epoch + 1) % 5 == 0:
        print(f"Época [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

# Plotar curvas de perda
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Curvas de Perda (Loss Curves)')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.savefig('Atividade05/loss_curves.png')
print("Curvas de perda salvas em 'Atividade05/loss_curves.png'")

# 4. Avaliação final
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        # Aplicar sigmoide e limiar de 0,5
        preds = torch.sigmoid(outputs) >= 0.5
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())

all_preds = np.array(all_preds).astype(int)
all_labels = np.array(all_labels).astype(int)

# Métricas
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)
rec = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)
cm = confusion_matrix(all_labels, all_preds)

print("\n--- Resultados da Avaliação Final ---")
print(f"Acurácia: {acc:.4f}")
print(f"Precisão: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1-Score: {f1:.4f}")

# Matriz de Confusão
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Ataque'], yticklabels=['Normal', 'Ataque'])
plt.xlabel('Predito')
plt.ylabel('Real')
plt.title('Matriz de Confusão')
plt.savefig('Atividade05/confusion_matrix.png')
print("Matriz de confusão salva em 'Atividade05/confusion_matrix.png'")
