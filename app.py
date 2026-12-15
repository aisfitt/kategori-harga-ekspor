from flask import Flask, render_template, request
import pickle
import json
import os
import numpy as np
import warnings

warnings.filterwarnings('ignore', message='X does not have valid feature names')

app = Flask(__name__)

# Semua file dibaca dari folder app.py
BASE = os.path.dirname(os.path.abspath(__file__))

def muat_json(nama):
    try:
        with open(os.path.join(BASE, nama), encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

# Muat isi pickle: model, daftar kolom, daftar fitur, dan pilihan dropdown
data = pickle.load(open(os.path.join(BASE, 'model_sawit.pkl'), 'rb'))
model = data['model']
kolom = data['kolom']
fitur = data['fitur']
pilihan = data['pilihan']

# Data tambahan: pelabuhan yang pernah dipakai tiap provinsi dan rata-rata harga per kategori
pelabuhan_provinsi = muat_json('pelabuhan_provinsi.json') or {}
harga_kategori = muat_json('harga_kategori.json')

# Hitung pengaruh tiap fitur terhadap model (jumlah feature importance kolom dummy-nya)
pengaruh = []
for f in fitur:
    total = sum(model.feature_importances_[i] for i, k in enumerate(kolom) if k.startswith(f + '_'))
    pengaruh.append((f.replace('_', ' ').title(), round(float(total) * 100, 1)))
pengaruh.sort(key=lambda x: x[1], reverse=True)
maks = pengaruh[0][1]

def buat_vektor(terpilih):
    # 1 pada kolom yang dipilih, 0 pada kolom lainnya
    x = np.zeros((1, len(kolom)))
    for f in fitur:
        nama_kolom = f + '_' + terpilih[f]
        if nama_kolom in kolom:
            x[0, kolom.index(nama_kolom)] = 1
    return x

def cari_alternatif(terpilih, result):
    # Coba pelabuhan lain yang pernah dipakai provinsi asal yang sama, ambil yang diprediksi High
    if result == 'High':
        return None
    hasil = []
    for p in pelabuhan_provinsi.get(terpilih['provinsi_asal'], []):
        if p == terpilih['pelabuhan_ekspor']:
            continue
        coba = dict(terpilih)
        coba['pelabuhan_ekspor'] = p
        if model.predict(buat_vektor(coba))[0] == 'High':
            hasil.append(p)
    return hasil

@app.route('/', methods=['GET'])
def index():
    # Tampilkan form saja
    return render_template('form.html', pilihan=pilihan)

@app.route('/predict', methods=['POST'])
def predict():
    terpilih = {f: request.form.get(f) for f in fitur}
    x = buat_vektor(terpilih)

    # Masukkan ke model
    result = model.predict(x)[0]

    # Kembalikan ke template
    return render_template('form.html', pilihan=pilihan, terpilih=terpilih,
                           result=result,
                           pengaruh=pengaruh, maks=maks,
                           harga_kategori=harga_kategori,
                           alternatif=cari_alternatif(terpilih, result))

if __name__ == '__main__':
    app.run(debug=True)