
# Ejemplo rápido de uso (local)

# 1) Preparar entorno
pip install -r requirements.txt

# 2) Cargar dataset (ejemplo en Python)
from datasets import load_from_disk
ds = load_from_disk('/ruta/a/tu/datasetdict')

# 3) Entrenar mBART (ejemplo)
python src/train_mbart50.py --dataset_path /ruta/a/tu/datasetdict --output_dir ./models/mbart50_pu_es

# 4) Evaluar modelo
python src/evaluate.py --model_name ./models/mbart50_pu_es --dataset_path /ruta/a/tu/datasetdict

# Nota: ajusta batch sizes para tu GPU / CPU.
