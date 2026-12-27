"""Generates notebooks/colab_llm_rank.ipynb with src/llm/llm_rank.py embedded via %%writefile.

Re-run after every edit of llm_rank.py so the notebook stays in sync:
  python src/llm/make_rank_notebook.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src", "llm", "llm_rank.py")
OUT = os.path.join(ROOT, "notebooks", "colab_llm_rank.ipynb")

INTRO = """# P29 / E5: LLMRank tarzı sıralama (cold kullanıcılar)

**Ayrı notebook:** vLLM, Colab'daki paket sürümlerini değiştiriyor. ColdRec notebook'uyla aynı oturumda çalıştırma.

- Her kullanıcıya 20 aday film verilir (1 gerçek test filmi + 19 hiç izlemediği film). LLM 20'sini sıralar (Hou vd. 2023, LLMRank).
- Geçmiş uzunluğu `k`: 0 (sadece demografi, katı cold-start), 3, 10. Ek koşullar: `k=10` başlıksız (`--mask_titles`, ezber kontrolü) ve `k=10` 3 farklı aday sırasıyla (`--n_perm 3`, Borda; pozisyon yanlılığına karşı).
- Model: `Qwen2.5-7B-Instruct-AWQ`, vLLM, T4, temperature 0. Bellek hatası olursa `MODEL`'i `Qwen/Qwen2.5-3B-Instruct` yap.
- Çıktılar Drive'a yazılır: `results/llm_rank/*.jsonl`. Kesilirse hücreyi tekrar çalıştır, biten kullanıcılar atlanır.

**Önce Drive'a yükle** (`MyDrive/ceng463_p29/` altına):
- `data/processed/movies.csv` → `processed/movies.csv` (LLM profil notebook'u için zaten yüklendiyse tekrar gerekmez)
- `data/llm_rank/candidates_s0_uniform.jsonl` → `llm_rank/candidates_s0_uniform.jsonl`
- (isteğe bağlı) `data/llm_rank/candidates_s0_pop.jsonl` → `llm_rank/candidates_s0_pop.jsonl`

**Süre tahmini:** 300 kullanıcı × ~600-900 prompt token + ~250 çıktı token. T4'te vLLM toplu üretimle bir koşu ≈ 3-6 dk, `--n_perm 3` ≈ 10-15 dk. Model ilk indirme + yükleme ≈ 3-5 dk (bir kez). Toplam ≈ 30-45 dk."""

INSTALL_MD = """## 0. Kurulum: **Çalışma zamanı → Tümünü çalıştır** ile başla
- İlk çalıştırmada bu hücre vLLM'i kurar ve **oturumu kendisi yeniden başlatır** ("oturum çöktü" uyarısı normaldir). Sonra **Tümünü çalıştır**'a bir kez daha bas; ikinci seferde kurulum atlanır ve her şey sırayla çalışır.
- pip'in yazdığı `dependency resolver ... incompatible` satırları zararsızdır (Colab'in kendi paketleriyle ilgili); bu hücre onları gizler, sadece gerçek hata olursa gösterir.
- Model yüklendikten sonra hiçbir hücre modeli ikinci kez yüklemez; bir hücre hata verirse sadece o hücreyi tekrar çalıştır."""

INSTALL = """# vLLM + nvidia-cutlass-dsl (vLLM 0.34 kernel warmup'ta `cutlass` import ediyor). Yeni kurulumdan sonra
# Python yeniden başlamalı, yoksa model süreci paketi göremez: bu hücre bunu otomatik yapar.
import importlib.util, subprocess, sys, os
missing = [m for m in ('vllm', 'cutlass') if importlib.util.find_spec(m) is None]
if missing:
    print('kuruluyor:', missing, '(2-4 dk)')
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'vllm', 'nvidia-cutlass-dsl'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit('pip kurulumu başarısız: yukarıdaki pip çıktısına bakın')
    print('kurulum tamam -> oturum yeniden başlatılıyor. Bitince Çalışma zamanı -> Tümünü çalıştır.')
    os.kill(os.getpid(), 9)
else:
    print('vllm ve cutlass kurulu, devam.')"""

SETUP = """# Drive, klasörler, girdi dosyaları ve GPU kontrolü (her oturumda, tekrar çalıştırmak güvenli)
import os, shutil, subprocess, sys
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/ceng463_p29'
P = '/content/p29'
os.makedirs(f'{P}/data/processed', exist_ok=True); os.makedirs(f'{P}/data/llm_rank', exist_ok=True)
OUT = f'{DRIVE_DIR}/results/llm_rank'; os.makedirs(OUT, exist_ok=True)
shutil.copy(f'{DRIVE_DIR}/processed/movies.csv', f'{P}/data/processed/movies.csv')
for f in ['candidates_s0_uniform.jsonl', 'candidates_s0_pop.jsonl']:
    if os.path.exists(f'{DRIVE_DIR}/llm_rank/{f}'):
        shutil.copy(f'{DRIVE_DIR}/llm_rank/{f}', f'{P}/data/llm_rank/{f}')
CANDS = f'{P}/data/llm_rank/candidates_s0_uniform.jsonl'
CANDS_POP = f'{P}/data/llm_rank/candidates_s0_pop.jsonl'
MOVIES = f'{P}/data/processed/movies.csv'
assert os.path.exists(CANDS), f'{DRIVE_DIR}/llm_rank/candidates_s0_uniform.jsonl Drive\\'da yok'
print('girdiler:', os.listdir(f'{P}/data/llm_rank'), '| önceki çıktılar:', os.listdir(OUT))

gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip()
r = subprocess.run([sys.executable, '-c', 'import torch, vllm, cutlass; print(torch.__version__, vllm.__version__, torch.cuda.is_available())'],
                   capture_output=True, text=True)
print('GPU:', gpu or 'YOK'); print('torch, vllm, cuda:', r.stdout.strip() or r.stderr[-500:])
assert gpu, 'GPU yok: Çalışma zamanı -> Çalışma zamanı türünü değiştir -> T4 GPU, sonra Tümünü çalıştır'
assert r.stdout.strip().endswith('True'), 'torch/vllm/cutlass hazır değil: Çalışma zamanı -> Oturumu yeniden başlat, sonra Tümünü çalıştır'"""

LOAD_MD = "## 1. Modeli bir kez yükle (bütün koşular aynı modeli kullanır)"

LOAD = """MODEL = 'Qwen/Qwen2.5-7B-Instruct-AWQ'   # bellek hatası olursa: 'Qwen/Qwen2.5-3B-Instruct'
TAG = 'qwen7b' if '7B' in MODEL else 'qwen3b'
import sys, importlib
if P not in sys.path: sys.path.insert(0, P)
import llm_rank
# Model yalnızca bir kez yüklenir: bu hücre tekrar çalıştırılırsa yüklü model kullanılır (ikinci kopya GPU'ya sığmaz)
if globals().get('backend') is None or globals().get('BACKEND_MODEL') != MODEL:
    if globals().get('backend') is not None:
        raise SystemExit('Başka bir model zaten yüklü: Çalışma zamanı -> Oturumu yeniden başlat, sonra Tümünü çalıştır')
    backend = llm_rank.make_backend('vllm', MODEL); BACKEND_MODEL = MODEL
    print('model yüklendi:', MODEL)
else:
    print('model zaten yüklü, tekrar yüklenmedi:', MODEL)"""

SMOKE_MD = "## 2. Önce 5 kullanıcıyla dene: ham çıktıyı gözle kontrol et (`n_parsed` 20 olmalı)"

SMOKE = """import os, json, pandas as pd
for k in [0, 10]:
    p = f'{P}/smoke_k{k}.jsonl'
    if os.path.exists(p): os.remove(p)
    llm_rank.main(['--cands', CANDS, '--movies', MOVIES, '--k', str(k), '--out', p, '--limit', '5'], backend=backend)
    rows = [json.loads(l) for l in open(p)]
    print(f'k={k} n_parsed:', [r['n_parsed'] for r in rows])
    print(rows[0]['raw'][:600], '\\n')
# Prompt örneği:
rec = json.loads(open(CANDS).readline())
mv = {int(r.item): {'title': r.title, 'year': int(r.year), 'genres': r.genres}
      for r in pd.read_csv(MOVIES).itertuples()}
print(llm_rank.user_prompt(rec, rec['cands'], 3, mv, False))"""

RUNS_MD = """## 3. Asıl koşular (300 kullanıcı), çıktılar doğrudan Drive'a
Her koşu devam ettirilebilir: kesilirse bu hücreyi tekrar çalıştır."""

RUNS = """import time
RUNS = [  # (dosya adı, ek argümanlar)
    (f'{TAG}_k0',        ['--k', '0']),
    (f'{TAG}_k3',        ['--k', '3']),
    (f'{TAG}_k10',       ['--k', '10']),
    (f'{TAG}_k10_mask',  ['--k', '10', '--mask_titles']),
    (f'{TAG}_k10_perm3', ['--k', '10', '--n_perm', '3']),
]
for name, extra in RUNS:
    t = time.time()
    llm_rank.main(['--cands', CANDS, '--movies', MOVIES, '--out', f'{OUT}/{name}.jsonl'] + extra, backend=backend)
    print(f'{name}: {time.time() - t:.0f}s\\n')"""

POP_MD = "### (İsteğe bağlı) Popüler negatiflerle daha zor aday seti, k=10"

POP = """import os
if os.path.exists(CANDS_POP):
    llm_rank.main(['--cands', CANDS_POP, '--movies', MOVIES, '--k', '10',
                   '--out', f'{OUT}/{TAG}_k10_popneg.jsonl'], backend=backend)"""

CHECK_MD = """## 4. Hızlı kontrol (asıl değerlendirme Mac'te `eval_candidates.py` ile)
Rastgele sıralama: HR@10 ≈ 0.50, NDCG@10 ≈ 0.23."""

CHECK = """import os, glob, json, numpy as np
pos = {}
for f in glob.glob(f'{P}/data/llm_rank/candidates_s0_*.jsonl'):
    for l in open(f): r = json.loads(l); pos[(os.path.basename(f), r['user'])] = r['pos']
for p in sorted(glob.glob(f'{OUT}/*.jsonl')):
    cf = 'candidates_s0_pop.jsonl' if 'popneg' in p else 'candidates_s0_uniform.jsonl'
    rows = [json.loads(l) for l in open(p)]
    rk = [r['ranking'].index(pos[(cf, r['user'])]) for r in rows]
    hr = np.mean([x < 10 for x in rk]); nd = np.mean([1 / np.log2(x + 2) if x < 10 else 0 for x in rk])
    npar = np.array([r['n_parsed'] for r in rows])
    print(f'{os.path.basename(p):28s} n={len(rows):3d} HR@10={hr:.3f} NDCG@10={nd:.3f} '
          f'n_parsed={npar.mean():.2f} full={100 * np.mean(npar == 20):.0f}%')"""

END_MD = """## 5. Sonra (Mac'te)
Drive'daki `results/llm_rank/*.jsonl` dosyalarını `results/llm_rank/` içine indir ve çalıştır:
```
.venv/bin/python src/eval/eval_candidates.py --cands data/llm_rank/candidates_s0_uniform.jsonl \\
    --llm results/llm_rank/qwen7b_k0.jsonl results/llm_rank/qwen7b_k3.jsonl results/llm_rank/qwen7b_k10.jsonl \\
          results/llm_rank/qwen7b_k10_mask.jsonl results/llm_rank/qwen7b_k10_perm3.jsonl
```
(`qwen7b_k10_popneg.jsonl` için `--cands data/llm_rank/candidates_s0_pop.jsonl` ile ayrı çalıştır.)"""





def cell(kind, src):
    lines = src.splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def main():
    code = open(SRC).read()
    cells = [cell("markdown", INTRO), cell("markdown", INSTALL_MD), cell("code", INSTALL), cell("code", SETUP),
             cell("code", "%%writefile /content/p29/llm_rank.py\n" + code),
             cell("markdown", LOAD_MD), cell("code", LOAD),
             cell("markdown", SMOKE_MD), cell("code", SMOKE),
             cell("markdown", RUNS_MD), cell("code", RUNS),
             cell("markdown", POP_MD), cell("code", POP),
             cell("markdown", CHECK_MD), cell("code", CHECK),
             cell("markdown", END_MD)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                       "accelerator": "GPU", "colab": {"provenance": []}},
          "nbformat": 4, "nbformat_minor": 0}
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
