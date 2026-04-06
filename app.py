import os
import cv2
import numpy as np
import io
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shutil 

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from processing.pipeline import run_pipeline, df_to_histogram, df_to_lineplot, df_to_violin

app = Flask(__name__)

# ---------------- Config ----------------
UPLOAD_FOLDER = "uploads"
RESULTS_FOLDER = os.path.join("static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif"}

# ---------------- Helpers ----------------
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

def load_dataset_csv(dataset_name):
    csv_path = os.path.join(RESULTS_FOLDER, dataset_name, "results.csv")
    if not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)

# ---------------- Routes ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Ambil list file gambar DAN mask
        image_files = request.files.getlist("images")
        mask_files = request.files.getlist("masks") # <--- BARU: Ambil masks
        dataset_name = request.form.get("dataset_name", "").strip()

        if dataset_name and image_files:
            dataset_name = secure_filename(dataset_name)
            base_path = os.path.join(UPLOAD_FOLDER, dataset_name)
            
            # Buat sub-folder agar rapi
            images_path = os.path.join(base_path, "images")
            masks_path = os.path.join(base_path, "masks")
            
            os.makedirs(images_path, exist_ok=True)
            os.makedirs(masks_path, exist_ok=True)

            # 1. Simpan Gambar
            for file in image_files:
                if file and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    file.save(os.path.join(images_path, filename))

            # 2. Simpan Masks (Jika ada)
            if mask_files:
                for file in mask_files:
                    if file and allowed_file(file.filename):
                        filename = secure_filename(file.filename)
                        file.save(os.path.join(masks_path, filename))

    datasets = []
    if os.path.exists(UPLOAD_FOLDER):
        for d in os.listdir(UPLOAD_FOLDER):
            dpath = os.path.join(UPLOAD_FOLDER, d)
            if os.path.isdir(dpath):
                # Cek di dalam folder 'images' jika ada, jika tidak cek root (untuk support dataset lama)
                img_sub = os.path.join(dpath, "images")
                target_dir = img_sub if os.path.exists(img_sub) else dpath
                
                count = len([f for f in os.listdir(target_dir) if allowed_file(f)])
                datasets.append({"name": d, "count": count})

    return render_template("index.html", datasets=datasets)


@app.route("/run_process", methods=["POST"])
def run_process():
    try:
        data = request.get_json()
        dataset_name = data.get("dataset_name")
        if not dataset_name:
            return jsonify({"status": "error", "message": "No dataset name"}), 400

        dataset_base = os.path.join(app.config["UPLOAD_FOLDER"], dataset_name)
        if not os.path.isdir(dataset_base):
            return jsonify({"status": "error", "message": "Dataset not found"}), 404

        # --- LOGIKA DETEKSI PATH ---
        # 1. Tentukan Direktori Gambar
        if os.path.exists(os.path.join(dataset_base, "images")):
            image_dir = os.path.join(dataset_base, "images")
        else:
            image_dir = dataset_base # Fallback untuk upload lama

        # 2. Tentukan Direktori Mask
        mask_dir = os.path.join(dataset_base, "masks")
        # Jika folder tidak ada atau kosong, set jadi None
        if not os.path.exists(mask_dir) or not os.listdir(mask_dir):
            mask_dir = None

        output_dir = os.path.join(RESULTS_FOLDER, dataset_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # --- JALANKAN PIPELINE ---
        run_pipeline(
            image_dir=image_dir,
            mask_dir=mask_dir, # Sekarang mask_path dikirim secara eksplisit
            output_dir=output_dir,
        )

        return jsonify({"status": "done"})

    except Exception as e:
        print(f"Error Pipeline: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

# ... (Sisa kode di bawah ini SAMA PERSIS dengan sebelumnya, copy-paste saja)
@app.route("/results/<dataset_name>")
def results(dataset_name):
    # Absolute path for checking file existence
    result_base_path = os.path.join(RESULTS_FOLDER, dataset_name)
    csv_path = os.path.join(result_base_path, "results.csv")

    if not os.path.exists(csv_path):
        return render_template("index.html", error="Results not found. Please run process first.")

    try:
        df = pd.read_csv(csv_path)
        images = df["Image"].tolist()
    except Exception as e:
        return f"Error reading results CSV: {e}", 500

    selected_image = request.args.get("image")
    if not selected_image or selected_image not in images:
        selected_image = images[0]

    # Get Scores safely
    try:
        row = df[df["Image"] == selected_image].iloc[0]
        image_scores = {
            "Pixel Accuracy": round(row.get("Pixel Accuracy", 0), 4),
            "Dice Score": round(row.get("Dice Score", 0), 4),
            "IoU": round(row.get("IoU", 0), 4),
        }
    except:
        image_scores = {"Pixel Accuracy": 0, "Dice Score": 0, "IoU": 0}

    # --- SETUP IMAGE PATHS FOR WEB ---
    # Folder 'ground_truth' akan otomatis dibuat pipeline jika mask tersedia
    variant_folders = ["original", "prediction", "ground_truth", "overlay"]
    variants = {}
    
    for v in variant_folders:
        # Create relative path for HTML (Must use forward slash /)
        rel_path = f"results/{dataset_name}/images/{v}/{selected_image}"
        
        # Check if file exists physically
        abs_path = os.path.join(RESULTS_FOLDER, dataset_name, "images", v, selected_image)
        
        if os.path.exists(abs_path):
            variants[v] = rel_path
        else:
            variants[v] = None

    return render_template(
        "results.html",
        dataset_name=dataset_name,
        images=images,
        selected_image=selected_image,
        image_scores=image_scores,
        variants=variants
    )

# ... (Copy route overview, chart, results_list sama seperti file asli Anda)
@app.route("/overview", methods=["GET"])
def overview():
    dataset_name = request.args.get("dataset")
    chart_type = request.args.get("chart", "histogram")
    selected_metric = request.args.get("metric", "IoU") # Default metric

    if not dataset_name:
        return "Dataset not specified", 400

    csv_path = os.path.join(RESULTS_FOLDER, dataset_name, "results.csv")
    if not os.path.exists(csv_path):
        return f"Results CSV not found for dataset '{dataset_name}'", 404

    df_dataset = pd.read_csv(csv_path)
    if df_dataset.empty:
        return "Dataset results are empty", 404

    # Calculate Overall Averages
    per_image_metrics = {
        "Pixel Accuracy": round(df_dataset["Pixel Accuracy"].mean(), 3),
        "Dice Score": round(df_dataset["Dice Score"].mean(), 3),
        "IoU": round(df_dataset["IoU"].mean(), 3),
    }

    # Generate Chart
    if chart_type == "histogram":
        chart_data = df_to_histogram(df_dataset, selected_metric)
    elif chart_type == "line":
        chart_data = df_to_lineplot(df_dataset, selected_metric)
    elif chart_type == "violin":
        chart_data = df_to_violin(df_dataset, selected_metric)
    else:
        chart_data = ""

    return render_template(
        "overview.html",
        overall_metrics=per_image_metrics,
        selected_image={"Image": "Average"}, # Placeholder
        images=df_dataset["Image"].tolist(),
        chart_type=chart_type,
        chart_data=chart_data,
        dataset_name=dataset_name,
        selected_metrics=selected_metric
    )

@app.route("/chart/<dataset_name>/<metric>")
def chart(dataset_name, metric):
    df_dataset = load_dataset_csv(dataset_name)
    if df_dataset is None or df_dataset.empty:
        return f"No results found for dataset '{dataset_name}'", 404

    chart_type = request.args.get("type", "histogram")
    if chart_type == "histogram":
        chart_base64 = df_to_histogram(df_dataset, metric)
    elif chart_type == "line":
        chart_base64 = df_to_lineplot(df_dataset, metric)
    elif chart_type == "violin":
        chart_base64 = df_to_violin(df_dataset, metric)
    else:
        return "Invalid chart type", 400

    return f'<img src="data:image/png;base64,{chart_base64}/>'

@app.route("/results_list")
def results_list():
    datasets = []
    if os.path.exists(RESULTS_FOLDER):
        for d in os.listdir(RESULTS_FOLDER):
            dpath = os.path.join(RESULTS_FOLDER, d)
            if os.path.isdir(dpath):
                img_folder = os.path.join(dpath, "images", "original")
                count = 0
                if os.path.exists(img_folder):
                    count = len([f for f in os.listdir(img_folder) if allowed_file(f)])
                datasets.append({"name": d, "count": count})
    return render_template("resultslist.html", datasets=datasets)

if __name__ == "__main__":
    app.run(debug=True)