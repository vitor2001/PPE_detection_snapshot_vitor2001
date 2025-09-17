Snapshot demo

Como testar localmente (assumindo ambiente com Python e venv):

1. Crie e ative virtualenv (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate
```

2. Instale dependências mínimas:

```powershell
pip install --upgrade pip
pip install flask ultralytics opencv-python numpy
```

3. Rode a aplicação:

```powershell
python app.py
```

4. Abra no navegador:

http://127.0.0.1:5000/snapshot

5. Permita a câmera e clique em "Tirar foto & Analisar". A resposta JSON aparecerá e as boxes serão desenhadas sobre o vídeo.

Problemas comuns:
- Erro ao importar numpy/cv2: veja o README principal — normalmente é necessário reinstalar numpy com `pip install --no-cache-dir numpy` ou recriar o venv.
- Se o servidor der erro 500 em `/api/infer`, veja saída do terminal para rastrear exceções.
