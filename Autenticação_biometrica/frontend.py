import customtkinter as ctk
import tkinter as tk
import tkinter.simpledialog as sd
from tkinter import messagebox
from customtkinter import CTkImage
from PIL import Image

import cv2, os, threading, time, uuid, shutil, datetime, numpy as np

from data_store import (
    ensure_dirs, settings_get, settings_set, users_list, users_save, users_next_id,
    pending_dir, move_pending_to_user, ambiente_query_visible, ambiente_add,
    ambiente_delete, audit
)
from features import crop_primary_face_bgr, LBPHEngine, SimpleKNNEngine


class App:
    def __init__(self):
        ensure_dirs()
        self.s = settings_get()
        self.root = ctk.CTk()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.root.title("Sistema de Reconhecimento Facial para Controle Ambiental")
        self.root.geometry("1120x780")

        self.cap = None
        self.capturing = False
        self.current_user = None
        self.current_level = 0
        self.current_user_id = None
        self._token = None

        self.lbph = LBPHEngine()
        self.engine = self.lbph if self.lbph.is_ready() else SimpleKNNEngine(threshold=self.s["KNN_THRESHOLD"])
        self.labels_map = {}

        self._build_ui()

    # ================= UI =================
    def _build_ui(self):
        main = ctk.CTkFrame(self.root)
        main.pack(fill="both", expand=True, padx=16, pady=16)

        top = ctk.CTkFrame(main)
        top.pack(fill="x")
        ctk.CTkLabel(
            top,
            text="Sistema de Reconhecimento Facial para Controle Ambiental",
            font=ctk.CTkFont(size=22, weight="bold")
        ).pack(side="left", padx=8, pady=8)

        self.status = ctk.CTkLabel(top, text="Pronto")
        self.status.pack(side="right", padx=8)

        body = ctk.CTkFrame(main)
        body.pack(fill="both", expand=True, pady=8)

        left = ctk.CTkFrame(body)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right = ctk.CTkFrame(body)
        right.pack(side="left", fill="y", padx=(8, 0))

        # Painel da câmera
        self.lbl_cam = ctk.CTkLabel(left, text="Câmera parada", height=420)
        self.lbl_cam.pack(fill="both", expand=True, padx=8, pady=8)

        row = ctk.CTkFrame(left)
        row.pack(fill="x", padx=8, pady=(0, 8))
        self.btn_start = ctk.CTkButton(row, text="Iniciar Câmera", command=self.start_cam)
        self.btn_start.pack(side="left", padx=4)
        self.btn_stop = ctk.CTkButton(row, text="Parar", command=self.stop_cam, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        self.btn_reg = ctk.CTkButton(row, text="Registrar", command=self.register, state="disabled")
        self.btn_reg.pack(side="left", padx=4)
        self.btn_log = ctk.CTkButton(row, text="Login", command=self.login, state="disabled")
        self.btn_log.pack(side="left", padx=4)
        self.btn_cons = ctk.CTkButton(row, text="Consulta / Dados", command=self.consulta, state="disabled")
        self.btn_cons.pack(side="left", padx=4)
        self.btn_out = ctk.CTkButton(row, text="Logout", command=self.logout, state="disabled")
        self.btn_out.pack(side="left", padx=4)

        # Painel de parâmetros
        box = ctk.CTkFrame(right)
        box.pack(fill="y", padx=8, pady=8)
        ctk.CTkLabel(box, text="Parâmetros").pack(pady=(8, 4))

        self._param_row(box, "LOGIN_FRAMES", "Quantidade de frames analisados durante o login.", 5, 60)
        self._param_row(box, "MIN_VOTES", "Número mínimo de votos para aprovar o login.", 1, 60)
        self._param_row(box, "SESSION_MINUTES", "Tempo de sessão logada antes de expirar automaticamente.", 1, 240)

        self.btn_crud = ctk.CTkButton(right, text="CRUD Usuários (N3)", command=self.crud, state="disabled")
        self.btn_crud.pack(padx=8, pady=(16, 8), fill="x")

        self.log = ctk.CTkTextbox(main, height=160)
        self.log.pack(fill="both", padx=8, pady=8)
        self._log(f"App pronto. Engine: {'LBPH' if isinstance(self.engine, LBPHEngine) else 'KNN simples'}")

    def _param_row(self, parent, key, help_text, minv, maxv):
        row = ctk.CTkFrame(parent)
        row.pack(fill="x", pady=6)
        ctk.CTkLabel(row, text=key).pack(side="left")
        ent = ctk.CTkEntry(row, width=80)
        ent.insert(0, str(self.s[key]))
        ent.pack(side="left", padx=6)

        def save():
            try:
                v = int(ent.get())
                if v < minv or v > maxv:
                    raise ValueError
                settings_set(key, v)
                self.s[key] = v
                messagebox.showinfo("Parâmetros", f"{key} atualizado para {v}.")
            except Exception:
                messagebox.showerror("Parâmetros", f"Valor inválido para {key}. Intervalo: {minv}-{maxv}.")
        ctk.CTkButton(row, text="Salvar", width=60, command=save).pack(side="left", padx=4)
        ctk.CTkButton(row, text="?", width=30, command=lambda: messagebox.showinfo(key, help_text)).pack(side="left", padx=4)

    # ================= Câmera =================
    def start_cam(self):
        if self.capturing:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Erro", "Não foi possível abrir a câmera.")
            return
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_reg.configure(state="normal")
        self.btn_log.configure(state="normal")
        self.capturing = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop_cam(self):
        self.capturing = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.btn_reg.configure(state="disabled")
        self.btn_log.configure(state="disabled")
        self.lbl_cam.configure(text="Câmera parada", image=None)

    def _loop(self):
        while self.capturing and self.cap:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                continue
            show = cv2.resize(frame, (480, 360))
            face = crop_primary_face_bgr(show, (max(30, self.s.get("MIN_FACE_W", 60)//2), max(30, self.s.get("MIN_FACE_H", 60)//2)))
            if face is not None:
                cv2.rectangle(show, (0, 0), (show.shape[1]-1, show.shape[0]-1), (0, 255, 0), 2)
            rgb = cv2.cvtColor(show, cv2.COLOR_BGR2RGB)
            imgtk = CTkImage(Image.fromarray(rgb), size=(480, 360))
            self.lbl_cam.configure(image=imgtk, text="")
            self.lbl_cam.image = imgtk
            time.sleep(0.01)

    # ================= Registro / Treino =================
    def register(self):
        if not self.capturing:
            messagebox.showwarning("Aviso", "Inicie a câmera antes de registrar.")
            return

        users = users_list()

        reg_win = tk.Toplevel(self.root)
        reg_win.title("Cadastro de Usuário")
        reg_win.geometry("400x300")
        reg_win.resizable(False, False)

        tk.Label(reg_win, text="Nome completo:").pack(pady=5)
        entry_nome = tk.Entry(reg_win, width=40)
        entry_nome.pack()
        tk.Label(reg_win, text="Email:").pack(pady=5)
        entry_email = tk.Entry(reg_win, width=40)
        entry_email.pack()
        tk.Label(reg_win, text="Cargo:").pack(pady=5)
        entry_cargo = tk.Entry(reg_win, width=40)
        entry_cargo.pack()
        tk.Label(reg_win, text="Nível (1 a 3):").pack(pady=5)
        entry_nivel = tk.Entry(reg_win, width=5)
        entry_nivel.pack()

        def confirmar():
            nome = entry_nome.get().strip()
            email = entry_email.get().strip()
            cargo = entry_cargo.get().strip() or "-"
            try:
                nivel = int(entry_nivel.get().strip())
                if nivel not in [1, 2, 3]:
                    raise ValueError
            except:
                nivel = 1

            if not nome or not email:
                messagebox.showerror("Erro", "Nome e email são obrigatórios.")
                return

            if any(u["email"].lower() == email.lower() for u in users):
                messagebox.showerror("Erro", "Email já cadastrado.")
                return

            uid = users_next_id()
            users.append({
                "id": uid,
                "nome": nome,
                "email": email,
                "cargo": cargo,
                "nivel_acesso": nivel,
                "data_registro": str(datetime.datetime.now())
            })
            users_save(users)

            token = str(uuid.uuid4())
            pdir = pending_dir(token)
            os.makedirs(pdir, exist_ok=True)
            saved = 0
            n = self.s['SAMPLES_PER_USER']

            while saved < n:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    continue
                face = crop_primary_face_bgr(frame, (self.s['MIN_FACE_W'], self.s['MIN_FACE_H']))
                if face is None:
                    continue
                cv2.imwrite(os.path.join(pdir, f"img_{saved:04d}.jpg"), face)
                saved += 1

            moved = move_pending_to_user(token, uid)
            messagebox.showinfo("Cadastro", f"Usuário {nome} cadastrado com sucesso.\nAmostras: {moved}")
            reg_win.destroy()
            self._train_model()

        tk.Button(reg_win, text="Cadastrar", command=confirmar, bg="#4CAF50", fg="white").pack(pady=15)
        tk.Button(reg_win, text="Cancelar", command=reg_win.destroy).pack()

    def _train_model(self):
        images, labels, labels_map = [], [], {}
        users = users_list()
        next_label = 0
        for u in users:
            udir = os.path.join("data", "faces", str(u["id"]))
            if not os.path.isdir(udir):
                continue
            files = [os.path.join(udir, f) for f in os.listdir(udir) if f.lower().endswith('.jpg')]
            if not files:
                continue
            labels_map[str(next_label)] = u["id"]
            for fp in files:
                img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                images.append(img)
                labels.append(next_label)
            next_label += 1
        if not images:
            self._log("Sem imagens para treinar")
            return
        try:
            self.engine.train(images, labels)
            self.labels_map = labels_map
            self._log(f"Modelo treinado ({len(images)} imagens, {len(set(labels))} usuários).")
        except RuntimeError as e:
            messagebox.showerror("Engine", str(e))

    # ================= Login =================
    def login(self):
        if not self.capturing:
            messagebox.showwarning("Aviso", "Inicie a câmera antes do login.")
            return
        if not self.labels_map:
            messagebox.showwarning("Aviso", "Treine ou cadastre um usuário primeiro.")
            return

        votes, confs, frames_ok = {}, {}, 0
        for _ in range(int(self.s['LOGIN_FRAMES'])):
            ok, frame = self.cap.read()
            if not ok or frame is None:
                continue
            face = crop_primary_face_bgr(frame, (self.s['MIN_FACE_W'], self.s['MIN_FACE_H']))
            if face is None:
                continue
            res = self.engine.predict(face)
            frames_ok += 1
            votes[res.label] = votes.get(res.label, 0) + 1
            confs.setdefault(res.label, []).append(res.confidence)

        if frames_ok == 0 or not votes:
            messagebox.showwarning("Login", "Nenhuma face estável detectada.")
            audit("Sistema", "LOGIN_FAIL", "Sem frames válidos")
            return

        best = max(votes.items(), key=lambda kv: kv[1])[0]
        user_id = self.labels_map.get(str(best))
        avg_conf = float(np.mean(confs[best]))

        if isinstance(self.engine, SimpleKNNEngine):
            accept = votes[best] >= int(self.s['MIN_VOTES']) and avg_conf <= float(self.s['KNN_THRESHOLD'])
        else:
            accept = votes[best] >= int(self.s['MIN_VOTES']) and avg_conf <= 75.0

        if not accept or user_id is None:
            messagebox.showwarning("Login", "Usuário não reconhecido.")
            audit("Sistema", "LOGIN_FAIL", f"votes={votes}")
            return

        u = next((x for x in users_list() if x["id"] == user_id), None)
        if not u:
            messagebox.showerror("Erro", "Usuário não encontrado no banco de dados.")
            return

        self.current_user = u["nome"]
        self.current_level = int(u["nivel_acesso"])
        self.current_user_id = int(u["id"])
        self.status.configure(text=f"Logado: {self.current_user} (N{self.current_level})")
        self.btn_cons.configure(state="normal")
        self.btn_out.configure(state="normal")
        self.btn_log.configure(state="disabled")
        self.btn_reg.configure(state="disabled")
        if self.current_level >= 3:
            self.btn_crud.configure(state="normal")
        audit(self.current_user, "LOGIN_OK", f"uid={user_id}")
        self.root.after(60_000, self._check_session)

    def _check_session(self):
        if not self.current_user:
            return

    # ================= Consulta / Dados com Permissões =================
    def consulta(self):
        if not self.current_user: messagebox.showwarning("Consulta","Faça login"); return
        win = ctk.CTkToplevel(self.root); win.title("Consulta e Dados"); win.geometry("980x640")

        # Filtros/Nível info (mantemos coerente, mas L1 vê só os próprios registros, independentemente do nível info)
        top = ctk.CTkFrame(win); top.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(top, text=f"Usuário: {self.current_user} (N{self.current_level})").pack(side="left")
        info = ctk.CTkLabel(top, text="Permissões: N1 ver/adicionar próprios | N2 ver todos + deletar | N3 tudo + remover usuários")
        info.pack(side="right")

        mid = ctk.CTkFrame(win); mid.pack(fill="both", expand=True, padx=8, pady=8)
        left = ctk.CTkFrame(mid); left.pack(side="left", fill="both", expand=True, padx=(0,8))
        right= ctk.CTkFrame(mid); right.pack(side="left", fill="y", padx=(8,0))

        # Lista/visão
        self.out = ctk.CTkTextbox(left); self.out.pack(fill="both", expand=True, padx=8, pady=8)

        # Botões de ação de listagem e exclusão
        act = ctk.CTkFrame(left); act.pack(fill="x", padx=8, pady=(0,8))
        ctk.CTkButton(act, text="Atualizar", command=self._refresh_data_view).pack(side="left", padx=4)
        self.btn_del = ctk.CTkButton(act, text="Excluir por ID", command=self._delete_record, state=("normal" if self.current_level>=2 else "disabled"))
        self.btn_del.pack(side="left", padx=4)
        self.ent_del = ctk.CTkEntry(act, width=100); self.ent_del.pack(side="left", padx=4)
        # ajuda ?
        def help_delete():
            messagebox.showinfo("Excluir por ID", "Nível 2 e 3 podem excluir registros. Informe o ID do registro e clique em 'Excluir por ID'.")
        ctk.CTkButton(act, text="?", width=30, command=help_delete).pack(side="left", padx=4)

        # Formulário de adição (N1+)
        ctk.CTkLabel(right, text="Adicionar registro (N1+)").pack(pady=(8,4))
        self.ed_nome = ctk.CTkEntry(right, placeholder_text="nome_propriedade"); self.ed_nome.pack(fill="x", padx=8, pady=2)
        self.ed_prop = ctk.CTkEntry(right, placeholder_text="proprietario"); self.ed_prop.pack(fill="x", padx=8, pady=2)
        self.ed_mun  = ctk.CTkEntry(right, placeholder_text="municipio"); self.ed_mun.pack(fill="x", padx=8, pady=2)
        self.ed_est  = ctk.CTkEntry(right, placeholder_text="estado (UF)"); self.ed_est.pack(fill="x", padx=8, pady=2)
        self.ed_area = ctk.CTkEntry(right, placeholder_text="area_hectares (número)"); self.ed_area.pack(fill="x", padx=8, pady=2)
        self.cb_nivel = ctk.CTkComboBox(right, values=["1","2","3"]); self.cb_nivel.set("1"); self.cb_nivel.pack(fill="x", padx=8, pady=2)
        self.ed_agro = ctk.CTkEntry(right, placeholder_text="agrotoxicos_proibidos"); self.ed_agro.pack(fill="x", padx=8, pady=2)
        self.ed_imp  = ctk.CTkEntry(right, placeholder_text="impacto_ambiental"); self.ed_imp.pack(fill="x", padx=8, pady=2)
        self.ed_data = ctk.CTkEntry(right, placeholder_text="data_inspecao (YYYY-MM-DD)"); self.ed_data.pack(fill="x", padx=8, pady=2)
        self.ed_stat = ctk.CTkEntry(right, placeholder_text="status"); self.ed_stat.pack(fill="x", padx=8, pady=2)
        def help_add():
            messagebox.showinfo("Adicionar", "Preencha os campos conforme o exemplo e clique em 'Adicionar'. Nível 1 adiciona e vê apenas seus registros; Nível 2/3 veem todos.")
        ctk.CTkButton(right, text="?", width=30, command=help_add).pack(padx=8, pady=(2,6))
        self.btn_add = ctk.CTkButton(right, text="Adicionar", command=self._add_record, state=("normal" if self.current_level>=1 else "disabled"))
        self.btn_add.pack(fill="x", padx=8, pady=(2,8))

        self._refresh_data_view()

    def _refresh_data_view(self):
        rows = ambiente_query_visible(max_level=3, user_level=self.current_level, current_user_id=self.current_user_id or -1)
        self.out.delete("1.0","end")
        self.out.insert("end", f"{len(rows)} registro(s)\n\n")
        for r in rows:
            self.out.insert("end", f"ID: {r.get('id')}\n")
            self.out.insert("end", f"nome_propriedade: {r.get('nome_propriedade')}\n")
            self.out.insert("end", f"proprietario: {r.get('proprietario')}\n")
            self.out.insert("end", f"municipio/estado: {r.get('municipio')}/{r.get('estado')}\n")
            self.out.insert("end", f"area_hectares: {r.get('area_hectares')}\n")
            self.out.insert("end", f"nivel_informacao: {r.get('nivel_informacao')}\n")
            self.out.insert("end", f"agrotoxicos_proibidos: {r.get('agrotoxicos_proibidos')}\n")
            self.out.insert("end", f"impacto_ambiental: {r.get('impacto_ambiental')}\n")
            self.out.insert("end", f"data_inspecao: {r.get('data_inspecao')}\n")
            self.out.insert("end", f"status: {r.get('status')}\n")
            # N2 e N3 veem quem criou

            if self.current_level >= 2:
                self.out.insert("end", f"criado_por: {r.get('criado_por_nome')} (id={r.get('criado_por_id')})\n")
            self.out.insert("end", "-"*50 + "\n")

    def _parse_area(self, txt):
        try:
            return float(txt.replace(",", "."))
        except Exception:
            return None

    def _add_record(self):
        if self.current_level < 1: 
            messagebox.showwarning("Permissão", "Apenas nível 1 ou superior pode adicionar."); 
            return
        nome = self.ed_nome.get().strip()
        prop = self.ed_prop.get().strip()
        mun  = self.ed_mun.get().strip()
        est  = self.ed_est.get().strip().upper()
        area = self._parse_area(self.ed_area.get().strip())
        nv   = int(self.cb_nivel.get())
        agro = self.ed_agro.get().strip()
        imp  = self.ed_imp.get().strip()
        data = self.ed_data.get().strip() or str(datetime.datetime.now().date())
        stat = self.ed_stat.get().strip() or "Ativa"
        if not (nome and prop and mun and est and area is not None):
            messagebox.showerror("Dados", "Preencha nome, proprietario, municipio, estado e area_hectares (número).")
            return
        rec = {
            "nome_propriedade": nome,
            "proprietario": prop,
            "municipio": mun,
            "estado": est,
            "area_hectares": area,
            "nivel_informacao": nv,
            "agrotoxicos_proibidos": agro,
            "impacto_ambiental": imp,
            "data_inspecao": data,
            "status": stat
        }
        rid = ambiente_add(rec, self.current_user_id or -1, self.current_user or "desconhecido")
        messagebox.showinfo("Adicionar", f"Registro incluído com ID {rid}.")
        self._refresh_data_view()

    def _delete_record(self):
        if self.current_level < 2:
            messagebox.showwarning("Permissão", "Apenas nível 2 ou superior pode excluir."); return
        rid = self.ent_del.get().strip()
        if not rid.isdigit():
            messagebox.showerror("Excluir", "Informe um ID numérico."); return
        removed = ambiente_delete(int(rid))
        if removed:
            messagebox.showinfo("Excluir", f"Registro {rid} removido.")
        else:
            messagebox.showwarning("Excluir", f"Registro {rid} não encontrado.")
        self._refresh_data_view()

    # ================= CRUD Usuários (N3) =================
    def crud(self):
        if self.current_level<3: return
        win = ctk.CTkToplevel(self.root); win.title("CRUD Usuários (N3)"); win.geometry("920x560")
        lb = tk.Listbox(win, height=20); lb.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        frm = ctk.CTkFrame(win); frm.pack(side="left", fill="y", padx=8, pady=8)
        nome = ctk.CTkEntry(frm); email = ctk.CTkEntry(frm); cargo = ctk.CTkEntry(frm)
        nivel = ctk.CTkComboBox(frm, values=["1","2","3"])
        for w,t in [(nome,"Nome"),(email,"Email"),(cargo,"Cargo")]:
            ctk.CTkLabel(frm, text=t).pack(anchor="w"); w.pack(fill="x", pady=2)
        ctk.CTkLabel(frm, text="Nível").pack(anchor="w"); nivel.pack(fill="x", pady=2)

        def reload():
            lb.delete(0,tk.END); self._cache = users_list()
            for u in self._cache: lb.insert(tk.END, f"{u['id']:03d} | {u['nome']} | {u['email']} | N{u['nivel_acesso']}")
        def sel(_):
            if not lb.curselection(): return
            u = self._cache[lb.curselection()[0]]
            nome.delete(0,tk.END); nome.insert(0,u['nome'])
            email.delete(0,tk.END); email.insert(0,u['email'])
            cargo.delete(0,tk.END); cargo.insert(0,u['cargo'])
            nivel.set(str(u['nivel_acesso']))
        def save():
            if not lb.curselection(): return
            u = self._cache[lb.curselection()[0]]; arr = users_list()
            if any(x['id']!=u['id'] and x['email'].lower()==email.get().strip().lower() for x in arr):
                messagebox.showerror("Erro","Email já em uso"); return
            for x in arr:
                if x['id']==u['id']:
                    x['nome']=nome.get().strip(); x['email']=email.get().strip(); x['cargo']=cargo.get().strip(); x['nivel_acesso']=int(nivel.get()); break
            users_save(arr); reload()
        def delete():
            if not lb.curselection(): return
            u = self._cache[lb.curselection()[0]]; arr = [x for x in users_list() if x['id']!=u['id']]
            users_save(arr)
            udir=os.path.join("data","faces",str(u['id']))
            if os.path.isdir(udir): shutil.rmtree(udir, ignore_errors=True)
            reload()
        lb.bind('<<ListboxSelect>>', sel)
        ctk.CTkButton(frm, text="Salvar", command=save).pack(fill="x", pady=6)
        ctk.CTkButton(frm, text="Excluir (remover acesso)", command=delete).pack(fill="x")
        reload()

    # ================= Sessão / Logout =================
    def logout(self):
        self.current_user=None; self.current_level=0; self.current_user_id=None
        self.status.configure(text="Pronto"); self.btn_cons.configure(state="disabled"); self.btn_out.configure(state="disabled")
        self.btn_log.configure(state="normal"); self.btn_reg.configure(state="normal"); self.btn_crud.configure(state="disabled")

    def _log(self, msg):
        # Lazy import to avoid global dependency at top
        self.log.insert("end", msg+"\n"); self.log.see("end")

    def run(self):
        self.root.mainloop();
        if self.cap: self.cap.release(); cv2.destroyAllWindows()
