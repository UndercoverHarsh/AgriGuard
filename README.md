# AgriGuard
**AI-Based Plant Disease Detection and Fertilizer Recommendation System**

## Important
The trained model is **not included yet**. Run `notebooks/train_model_colab.ipynb` in Google Colab. The notebook downloads PlantVillage via TensorFlow Datasets, trains MobileNetV2, evaluates it on a held-out PlantVillage split, and exports:
- `models/plant_disease_mobilenetv2.keras`
- `models/class_names.json`

Only report the accuracy actually measured by your run. The fertilizer module is transparent rule-based example logic, not a trained ML model.

## Train
1. Open Google Colab.
2. Choose **File → Upload notebook** and upload `notebooks/train_model_colab.ipynb`.
3. In **Runtime → Change runtime type**, select GPU if available.
4. Run all cells from top to bottom.
5. Download both exported files and place them in this repository's `models/` folder.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub + Streamlit Community Cloud
Push the repository to GitHub, including the trained model files (or use Git LFS/model artifact hosting if the model exceeds GitHub's file limit). In Streamlit Community Cloud, deploy the repository and set main file to `app.py`.

## Research limitations
PlantVillage images are largely controlled-condition images. In-dataset test metrics do not establish real-world field accuracy. For stronger claims, evaluate on an independent field-image dataset.
