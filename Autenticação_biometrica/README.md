# 🧑‍💻 Sistema Biométrico Modular – V3

## 📌 Visão Geral
Este sistema realiza **autenticação facial** com **perfis de permissão** e **armazenamento 100% em JSON**, sem necessidade de banco de dados SQL.  
Ele foi projetado para ambientes de controle de acesso, coleta de dados ambientais e gestão de permissões por nível de usuário.

- Reconhecimento facial via **LBPH** (com `opencv-contrib-python`) ou **KNN simples** (fallback).
- Cadastro de usuários com amostras de face.
- Consulta e registro de dados ambientais com controle de permissões.
- Painel de parâmetros configurável pelo usuário.
- Módulos separados para organização do código.

---

## 🧭 Estrutura de Pastas
```
autenticador/
│
├─ data_store.py        # CRUD de usuários, dados ambientais e configurações
├─ features.py          # Engine de reconhecimento facial (LBPH / KNN)
├─ frontend.py          # Interface gráfica (CustomTkinter)
├─ main.py              # Arquivo principal (executa o app)
│
└─ data/
   ├─ usuarios.json
   ├─ ambiente.json
   ├─ settings.json
   ├─ audit.jsonl
   └─ faces/           # Amostras de rosto dos usuários
```

---

## ⚙️ Instalação
1. Instale o Python 3.12 (ou superior).  
2. No terminal:
```bash
pip install opencv-python pillow customtkinter numpy
```

3. Para ativar a engine **LBPH** (mais precisa):
```bash
pip uninstall -y opencv-python
pip install opencv-contrib-python==4.9.0.80
```

4. Rode:
```bash
python main.py
```

---

## 👤 Permissões por Nível
| Nível | Nome         | Permissões principais                                                                 |
|-------|--------------|----------------------------------------------------------------------------------------|
| 1     | Funcionário  | - Ver e adicionar **somente os próprios dados** ambientais                             |
| 2     | Supervisor   | - Ver todos os dados<br>- Ver quem cadastrou cada registro<br>- Excluir registros       |
| 3     | Administrador| - Tudo acima<br>- Gerenciar usuários (CRUD, remover acesso)                             |

---

## 🧰 Parâmetros configuráveis
Na lateral direita da interface, você pode alterar:
- `LOGIN_FRAMES` → Nº de frames usados para autenticação (robustez vs. velocidade).  
- `MIN_VOTES` → Votos mínimos para validar login.  
- `SESSION_MINUTES` → Tempo de sessão antes de expirar.

Clique no botão **“?”** ao lado de cada campo para ver a explicação.

---

## 🪪 Dados Ambientais (Exemplo de Estrutura)
```json
{
  "id": 1,
  "nome_propriedade": "Fazenda São José",
  "proprietario": "João Silva",
  "municipio": "Ribeirão Preto",
  "estado": "SP",
  "area_hectares": 150.5,
  "nivel_informacao": 1,
  "agrotoxicos_proibidos": "Nenhum",
  "impacto_ambiental": "Baixo",
  "data_inspecao": "2024-01-15",
  "status": "Ativa",
  "criado_por_id": 1,
  "criado_por_nome": "Administrador"
}
```

---

## 🧠 Funcionalidades Principais
- 📸 **Cadastro biométrico** — coleta de amostras e treinamento do modelo.  
- 🔐 **Login facial** — autenticação por reconhecimento da face.  
- 📝 **Consulta e cadastro de dados** — com controle de acesso baseado em nível.  
- 👤 **CRUD de usuários (N3)** — editar e remover usuários.  
- 🧭 **Logs de auditoria** — todas as ações registradas em `audit.jsonl`.

---

## 🧭 Dicas Extras
- Para testar, use boa iluminação e mantenha a câmera estável.  
- Para melhorar a precisão: capture **20+ amostras** por usuário.  
- Você pode apagar manualmente as pastas em `data/faces/` para limpar rostos.

---

## 🧾 Licença
Este projeto foi desenvolvido para fins acadêmicos e pode ser adaptado para uso interno ou extensão profissional.
