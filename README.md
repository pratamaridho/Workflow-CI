# Workflow-CI: Pelatihan Model GDP dengan MLflow dan GitHub Actions

Pipeline CI untuk melatih model prediksi GDP negara ASEAN. Setiap push ke `main` menjalankan pelatihan sebagai MLflow Project, mencatat hasilnya ke MLflow tracking server (DagsHub), lalu membangun dan mengunggah Docker image model ke Docker Hub.

Data masukan berasal dari [Eksperimen_SML_Muhammad-Ridho-Pratama](https://github.com/pratamaridho/Eksperimen_SML_Muhammad-Ridho-Pratama).

## Isi

| Path | Fungsi |
| --- | --- |
| `.github/workflows/main.yml` | Workflow: latih, login Docker Hub, build, dan push image |
| `MLProject/MLProject` | Definisi MLflow Project (entry point `python modelling.py`) |
| `MLProject/modelling.py` | Pelatihan RandomForestRegressor dengan GridSearchCV dan pencatatan ke MLflow |
| `MLProject/conda.yaml` | Lingkungan Python yang dipakai MLflow |
| `MLProject/data_gdp_asean_clean.csv` | Dataset terolah (45 baris, 9 negara, 2021 sampai 2025) |
| `MLProject/model.pkl` | Salinan model hasil pelatihan |

## Model

- Fitur: `Country_Code`, `Year`, `GDP_Prev_Year`. Target: `GDP_Scaled`.
- RandomForestRegressor, grid `n_estimators` 50 dan 100, `max_depth` 5 dan 10, validasi silang 3 lipatan.
- Split latih dan uji 80/20 acak (seed 42).
- Metrik yang dicatat: MAE dan R². Plot aktual vs prediksi disimpan sebagai artefak.

## Alur CI

```
push ke main
  -> mlflow run (latih, catat metrik dan model ke DagsHub)
  -> docker login
  -> mlflow models build-docker dari run terbaru
  -> docker push <DOCKER_USERNAME>/gdp-predictor:latest
```

## Secrets GitHub yang dibutuhkan

| Secret | Kegunaan |
| --- | --- |
| `MLFLOW_TRACKING_URI` | Alamat MLflow tracking server (DagsHub) |
| `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN` | Autentikasi ke DagsHub |
| `DOCKER_USERNAME`, `DOCKER_PASSWORD` | Autentikasi ke Docker Hub |

## Menjalankan lokal

```bash
pip install mlflow pandas scikit-learn matplotlib seaborn
cd MLProject
mlflow run . --env-manager=local
```

## Keterbatasan

- Data kecil (45 baris), sehingga metrik uji tidak stabil dan tidak boleh dibaca sebagai kemampuan prediksi GDP yang andal.
- Data belum memuat Filipina akibat salah eja di repositori Eksperimen_SML (lihat catatan di sana).
- Fitur lag dan split acak membuat model bisa melihat tahun yang lebih baru dari data uji; untuk deret waktu, bagi data berdasarkan waktu.
