import os, json, uuid, shutil, datetime
from typing import Any, Dict, List

DATA_DIR      = "data"
FACES_DIR     = os.path.join(DATA_DIR, "faces")
USERS_JSON    = os.path.join(DATA_DIR, "usuarios.json")
SETTINGS_JSON = os.path.join(DATA_DIR, "settings.json")
AMBIENTE_JSON = os.path.join(DATA_DIR, "ambiente.json")
AUDIT_JSONL   = os.path.join(DATA_DIR, "audit.jsonl")

DEFAULT_SETTINGS = {
    "SAMPLES_PER_USER": 20,
    "LOGIN_FRAMES": 15,
    "MIN_FACE_W": 90,
    "MIN_FACE_H": 90,
    "MIN_VOTES": 8,
    "SESSION_MINUTES": 10,
    "KNN_THRESHOLD": 1800.0
}

EXEMPLOS_AMB = [
    {"id": 1, "nome_propriedade": "Fazenda São José", "proprietario": "João Silva", "municipio":"Ribeirão Preto","estado":"SP","area_hectares":150.5,"nivel_informacao":1,"agrotoxicos_proibidos":"Nenhum","impacto_ambiental":"Baixo","data_inspecao":"2024-01-15","status":"Ativa", "criado_por_id": 0, "criado_por_nome": "seed"},
    {"id": 2, "nome_propriedade": "Sítio Verde",       "proprietario": "Maria Santos", "municipio":"Campinas","estado":"SP","area_hectares":75.2, "nivel_informacao":2,"agrotoxicos_proibidos":"Paraquat","impacto_ambiental":"Médio","data_inspecao":"2024-02-20","status":"Ativa", "criado_por_id": 0, "criado_por_nome": "seed"},
    {"id": 3, "nome_propriedade": "Fazenda Grande",    "proprietario": "Pedro Costa",  "municipio":"Sorocaba","estado":"SP","area_hectares":300.0,"nivel_informacao":3,"agrotoxicos_proibidos":"DDT, Paraquat","impacto_ambiental":"Alto","data_inspecao":"2024-03-10","status":"Suspensa", "criado_por_id": 0, "criado_por_nome": "seed"}
]

# -------------------- util --------------------

def _safe_backup(path: str, error_suffix: str = ".bak") -> None:
    """Faz backup do arquivo corrompido sem sobrescrever backups existentes."""
    try:
        if os.path.isfile(path):
            base, ext = os.path.splitext(path)
            cand = f"{base}{ext}{error_suffix}"
            i = 1
            out = cand
            while os.path.exists(out):
                out = f"{cand}.{i}"
                i += 1
            shutil.copy2(path, out)
    except Exception:
        # Não derruba o app por falha de backup
        pass

# -------------------- IO JSON --------------------

def load_json(path: str, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        # Arquivo existe mas está corrompido: backup e retorna default
        _safe_backup(path)
        return default
    except FileNotFoundError:
        return default
    except Exception:
        # Qualquer outro erro inesperado: não derrubar o app
        return default

def dump_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)  # write atomic

# -------------------- bootstrap --------------------

def ensure_dirs() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FACES_DIR, exist_ok=True)
    if not os.path.exists(USERS_JSON):
        dump_json(USERS_JSON, {"usuarios": []})
    if not os.path.exists(SETTINGS_JSON):
        dump_json(SETTINGS_JSON, DEFAULT_SETTINGS)
    if not os.path.exists(AMBIENTE_JSON):
        dump_json(AMBIENTE_JSON, {"propriedades": EXEMPLOS_AMB})
    if not os.path.exists(AUDIT_JSONL):
        open(AUDIT_JSONL, "w", encoding="utf-8").close()

# -------------------- usuários --------------------

def users_list() -> List[Dict[str, Any]]:
    return load_json(USERS_JSON, {"usuarios": []}).get("usuarios", [])

def users_save(users: List[Dict[str, Any]]) -> None:
    dump_json(USERS_JSON, {"usuarios": users})

def users_next_id() -> int:
    u = users_list()
    return (max([x.get("id", 0) for x in u], default=0) + 1)

# -------------------- settings --------------------

def settings_get() -> Dict[str, Any]:
    s = load_json(SETTINGS_JSON, DEFAULT_SETTINGS)
    # Garante todas as chaves e PERSISTE se faltou algo
    changed = False
    for k, v in DEFAULT_SETTINGS.items():
        if k not in s:
            s[k] = v
            changed = True
    if changed:
        dump_json(SETTINGS_JSON, s)
    return s

def settings_set(key: str, value: Any) -> None:
    s = settings_get()
    s[key] = value
    dump_json(SETTINGS_JSON, s)

# -------------------- ambiente (JSON) --------------------

def _amb_all() -> List[Dict[str, Any]]:
    return load_json(AMBIENTE_JSON, {"propriedades": []}).get("propriedades", [])

def _amb_save(lst: List[Dict[str, Any]]) -> None:
    dump_json(AMBIENTE_JSON, {"propriedades": lst})

def ambiente_next_id() -> int:
    lst = _amb_all()
    return (max([x.get("id", 0) for x in lst], default=0) + 1)

def ambiente_list_all() -> List[Dict[str, Any]]:
    return _amb_all()

def ambiente_query_visible(max_level: int, user_level: int, current_user_id: int) -> List[Dict[str, Any]]:
    """
    Nível 1: vê apenas registros criados por ele.
    Níveis 2 e 3: veem todos com nivel_informacao <= max_level (chamado com 3 no frontend).
    """
    lst = _amb_all()
    if user_level == 1:
        return [r for r in lst if r.get("criado_por_id") == current_user_id]
    return [r for r in lst if r.get("nivel_informacao", 1) <= max_level]

def _sanitize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitização mínima para evitar lixo no arquivo (não bloqueia campos ausentes)."""
    out = dict(record)
    # Coerções leves
    try:
        out["area_hectares"] = float(out.get("area_hectares", 0.0))
    except Exception:
        out["area_hectares"] = 0.0
    try:
        out["nivel_informacao"] = int(out.get("nivel_informacao", 1))
    except Exception:
        out["nivel_informacao"] = 1
    # Strings básicas
    for k in ["nome_propriedade","proprietario","municipio","estado","agrotoxicos_proibidos","impacto_ambiental","status","data_inspecao"]:
        if k in out and out[k] is None:
            out[k] = ""
    return out

def ambiente_add(record: Dict[str, Any], current_user_id: int, current_user_name: str) -> int:
    lst = _amb_all()
    rid = ambiente_next_id()
    rec = _sanitize_record(record)
    rec["id"] = rid
    rec["criado_por_id"] = current_user_id
    rec["criado_por_nome"] = current_user_name
    lst.append(rec)
    _amb_save(lst)
    return rid

def ambiente_delete(record_id: int) -> int:
    lst = _amb_all()
    new = [r for r in lst if int(r.get("id", -1)) != int(record_id)]
    _amb_save(new)
    return len(lst) - len(new)

# -------------------- faces (arquivos) --------------------

def pending_dir(token: str) -> str:
    return os.path.join(FACES_DIR, f"_pending_{token}")

def move_pending_to_user(token: str, user_id: int) -> int:
    src = pending_dir(token)
    if not os.path.isdir(src):
        return 0
    dest = os.path.join(FACES_DIR, str(user_id))
    os.makedirs(dest, exist_ok=True)
    n = 0
    for f in os.listdir(src):
        src_fp = os.path.join(src, f)
        if not os.path.isfile(src_fp):
            continue  # ignora subpastas
        ext = os.path.splitext(f)[1].lower()
        new_name = f"{uuid.uuid4().hex}{ext if ext else '.jpg'}"
        shutil.move(src_fp, os.path.join(dest, new_name))
        n += 1
    shutil.rmtree(src, ignore_errors=True)
    return n

# -------------------- auditoria --------------------

def audit(user: str, action: str, detail: str = "") -> None:
    try:
        with open(AUDIT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "user": user or "-",
                "action": action,
                "detail": detail
            }, ensure_ascii=False) + "\n")
    except Exception:
        # Não interrompe fluxo do app por erro de IO
        pass
