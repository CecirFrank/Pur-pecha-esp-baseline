# Pur-pecha-esp-baseline

Baseline de modelos Transformers para traducción purépecha ↔ español con varios datasets y scripts reproducibles para entrenamiento y evaluación.

---

## Baseline para traducción automática purépecha ↔ español

Este repositorio contiene código y notebooks para reproducir un baseline de traducción automática entre **purépecha (pu)** y **español (es)** usando modelos Transformer: **MarianMT**, **mBART-50**, y **M2M100**.

## Estructura del repositorio
purpecha-es-baseline/
├── notebooks/
│ └── baseline_transformers_clean.ipynb # Notebook base (limpio)
├── src/
│ ├── preprocess.py
│ ├── train_marianmt.py
│ ├── train_mbart50.py
│ ├── train_m2m100.py
│ ├── evaluate.py
│ └── inference.py
├── data/
│ ├── raw/
│ └── processed/
├── results/
├── requirements.txt
├── .gitignore
└── README.md

markdown
Copiar código

## Datos

Este baseline asume que trabajas con un `DatasetDict` de Hugging Face con esta estructura:

DatasetDict({
train: Dataset({
features: ['translation'],
num_rows: ...
})
test: Dataset({
features: ['translation'],
num_rows: ...
})
})

arduino
Copiar código

Y cada ejemplo tiene esta forma:

```python
{
  "pu": "texto en purépecha",   # idioma fuente (source)
  "es": "texto en español"      # idioma meta (target)
}
Puedes cargar tus datos con:

python
Copiar código
from datasets import load_from_disk
data = load_from_disk("ruta/del/dataset")
Cómo usar este repositorio
Instala dependencias:

bash
Copiar código
pip install -r requirements.txt
Preprocesa los datos usando los scripts en src/.

Ejecuta uno de los scripts de entrenamiento:

bash
Copiar código
python src/train_mbart50.py
python src/train_marianmt.py
python src/train_m2m100.py
Usa src/evaluate.py para evaluar y src/inference.py para generar traducciones.

Notebook
El notebook limpio con el flujo principal está en:

bash
Copiar código
notebooks/baseline_transformers_clean.ipynb