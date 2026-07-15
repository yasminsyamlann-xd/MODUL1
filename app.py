import torch
from torchvision import transforms
from PIL import Image
import io
import sys
import os
import time

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.resnet_manual import MiniResNet

# ============================================================
# Konfigurasi
# ============================================================
MODEL_PATH = "resnet_buah.pth"

# Karena model resnet_buah.pth kamu dilatih untuk 3 kelas
CLASS_NAMES = ["apel", "durian", "pisang"]

CLASS_EMOJI = {
    "apel": "🍎",
    "durian": "🟢",
    "pisang": "🍌"
}

NUM_CLASSES = len(CLASS_NAMES)

# ============================================================
# Load Model
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MiniResNet(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("====================================")
print(f"✅ Model loaded dari {MODEL_PATH}")
print(f"✅ Device       : {device}")
print(f"✅ Kelas        : {CLASS_NAMES}")
print("====================================")

# ============================================================
# Transformasi Gambar
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(title="Website Deteksi Buah")


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Deteksi Buah AI</title>

        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            body {
                min-height: 100vh;
                font-family: 'Segoe UI', Arial, sans-serif;
                background: linear-gradient(135deg, #dfffe2, #fff7d6);
                display: flex;
                justify-content: center;
                align-items: center;
                padding: 24px;
            }

            .card {
                width: 100%;
                max-width: 520px;
                background: white;
                border-radius: 24px;
                padding: 34px;
                box-shadow: 0 18px 45px rgba(0, 0, 0, 0.12);
            }

            .header {
                text-align: center;
                margin-bottom: 26px;
            }

            .header h1 {
                font-size: 30px;
                color: #14532d;
                margin-bottom: 8px;
            }

            .header p {
                color: #64748b;
                font-size: 14px;
            }

            .badge-row {
                display: flex;
                justify-content: center;
                gap: 10px;
                flex-wrap: wrap;
                margin-bottom: 24px;
            }

            .badge {
                background: #f0fdf4;
                border: 1px solid #bbf7d0;
                color: #166534;
                padding: 8px 14px;
                border-radius: 999px;
                font-size: 14px;
                font-weight: 700;
            }

            .upload-area {
                border: 2px dashed #86efac;
                background: #f0fdf4;
                border-radius: 18px;
                padding: 34px 20px;
                text-align: center;
                cursor: pointer;
                position: relative;
                transition: 0.2s;
                margin-bottom: 18px;
            }

            .upload-area:hover,
            .upload-area.drag-over {
                background: #dcfce7;
                border-color: #16a34a;
                transform: translateY(-2px);
            }

            .upload-area input {
                position: absolute;
                inset: 0;
                opacity: 0;
                width: 100%;
                height: 100%;
                cursor: pointer;
            }

            .upload-icon {
                font-size: 46px;
                margin-bottom: 10px;
            }

            .upload-area p {
                color: #475569;
                font-size: 14px;
                margin: 4px 0;
            }

            .upload-area strong {
                color: #15803d;
            }

            #previewBox {
                display: none;
                text-align: center;
                margin-bottom: 18px;
            }

            #preview {
                width: 210px;
                height: 210px;
                object-fit: cover;
                border-radius: 18px;
                border: 4px solid #f0fdf4;
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.14);
            }

            #fileName {
                margin-top: 8px;
                color: #64748b;
                font-size: 13px;
                word-break: break-all;
            }

            .button-row {
                display: grid;
                grid-template-columns: 1fr 110px;
                gap: 10px;
                margin-bottom: 18px;
            }

            button {
                border: none;
                border-radius: 14px;
                padding: 14px;
                font-size: 15px;
                font-weight: 800;
                cursor: pointer;
                transition: 0.2s;
            }

            #btn {
                background: linear-gradient(135deg, #22c55e, #15803d);
                color: white;
            }

            #btn:hover {
                transform: translateY(-2px);
            }

            #btn:disabled {
                background: #94a3b8;
                cursor: not-allowed;
                transform: none;
            }

            #resetBtn {
                background: #f1f5f9;
                color: #334155;
            }

            #result {
                display: none;
            }

            .loading {
                text-align: center;
                padding: 18px;
                color: #64748b;
                background: #f8fafc;
                border-radius: 16px;
            }

            .spinner {
                display: inline-block;
                width: 18px;
                height: 18px;
                border: 3px solid #dcfce7;
                border-top-color: #16a34a;
                border-radius: 50%;
                animation: spin 0.8s linear infinite;
                margin-right: 8px;
                vertical-align: middle;
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            .result-card {
                background: linear-gradient(135deg, #f0fdf4, #ffffff);
                border: 1px solid #bbf7d0;
                border-radius: 18px;
                padding: 24px;
                text-align: center;
            }

            .result-emoji {
                font-size: 64px;
                margin-bottom: 8px;
            }

            .result-label {
                font-size: 30px;
                font-weight: 900;
                color: #15803d;
                text-transform: capitalize;
                margin-bottom: 14px;
            }

            .stats {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 12px;
            }

            .stat {
                background: white;
                border-radius: 14px;
                padding: 14px;
                border: 1px solid #e2e8f0;
            }

            .stat-value {
                font-size: 19px;
                font-weight: 900;
                color: #0f172a;
            }

            .stat-label {
                font-size: 12px;
                color: #64748b;
                margin-top: 4px;
            }

            .error {
                background: #fef2f2;
                color: #dc2626;
                border: 1px solid #fecaca;
                padding: 16px;
                border-radius: 14px;
                text-align: center;
                font-weight: 700;
            }
        </style>
    </head>

    <body>
        <div class="card">
            <div class="header">
                <h1>🍎 Deteksi Buah AI</h1>
                <p>Upload foto buah, lalu AI akan menebak jenis buahnya.</p>
            </div>

            <div class="badge-row">
                <span class="badge">🍎 Apel</span>
                <span class="badge">🟢 Durian</span>
                <span class="badge">🍌 Pisang</span>
            </div>

            <div class="upload-area" id="uploadArea">
                <input type="file" id="fileInput" accept="image/*" onchange="handleFile(this)">
                <div class="upload-icon">📁</div>
                <p><strong>Klik untuk upload gambar</strong></p>
                <p>JPG, JPEG, atau PNG</p>
            </div>

            <div id="previewBox">
                <img id="preview" src="" alt="Preview">
                <p id="fileName"></p>
            </div>

            <div class="button-row">
                <button id="btn" onclick="predict()" disabled>
                    🔍 Deteksi Buah
                </button>
                <button id="resetBtn" onclick="resetForm()">
                    Reset
                </button>
            </div>

            <div id="result"></div>
        </div>

        <script>
            const emojis = {
                apel: "🍎",
                durian: "🟢",
                pisang: "🍌"
            };

            function handleFile(input) {
                if (!input.files || !input.files[0]) return;

                const file = input.files[0];
                const preview = document.getElementById("preview");

                preview.src = URL.createObjectURL(file);
                document.getElementById("fileName").textContent = file.name;
                document.getElementById("previewBox").style.display = "block";
                document.getElementById("uploadArea").style.display = "none";
                document.getElementById("btn").disabled = false;
                document.getElementById("result").style.display = "none";
            }

            async function predict() {
                const fileInput = document.getElementById("fileInput");
                const result = document.getElementById("result");
                const btn = document.getElementById("btn");

                if (!fileInput.files[0]) return;

                btn.disabled = true;
                result.style.display = "block";
                result.innerHTML = `
                    <div class="loading">
                        <span class="spinner"></span>
                        Sedang mendeteksi gambar...
                    </div>
                `;

                const formData = new FormData();
                formData.append("file", fileInput.files[0]);

                try {
                    const response = await fetch("/predict", {
                        method: "POST",
                        body: formData
                    });

                    const data = await response.json();

                    if (!response.ok) {
                        throw new Error("Gagal mendeteksi gambar");
                    }

                    const emoji = emojis[data.prediksi] || "🍽️";

                    result.innerHTML = `
                        <div class="result-card">
                            <div class="result-emoji">${emoji}</div>
                            <div class="result-label">${data.prediksi}</div>

                            <div class="stats">
                                <div class="stat">
                                    <div class="stat-value">${data.keyakinan}</div>
                                    <div class="stat-label">Keyakinan</div>
                                </div>

                                <div class="stat">
                                    <div class="stat-value">${data.latensi_ms} ms</div>
                                    <div class="stat-label">Waktu Deteksi</div>
                                </div>
                            </div>
                        </div>
                    `;
                } catch (error) {
                    result.innerHTML = `
                        <div class="error">
                            ❌ Gagal mendeteksi gambar
                        </div>
                    `;
                }

                btn.disabled = false;
            }

            function resetForm() {
                document.getElementById("fileInput").value = "";
                document.getElementById("previewBox").style.display = "none";
                document.getElementById("uploadArea").style.display = "block";
                document.getElementById("btn").disabled = true;
                document.getElementById("result").style.display = "none";
            }

            const area = document.getElementById("uploadArea");

            area.addEventListener("dragover", function(e) {
                e.preventDefault();
                area.classList.add("drag-over");
            });

            area.addEventListener("dragleave", function() {
                area.classList.remove("drag-over");
            });

            area.addEventListener("drop", function(e) {
                e.preventDefault();
                area.classList.remove("drag-over");

                const input = document.getElementById("fileInput");
                input.files = e.dataTransfer.files;
                handleFile(input);
            });
        </script>
    </body>
    </html>
    """


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return {
            "error": "File bukan gambar atau gambar tidak bisa dibaca."
        }

    tensor = transform(image).unsqueeze(0).to(device)

    start = time.time()

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred = probs.argmax(1).item()
        conf = probs.max().item()

    latensi = (time.time() - start) * 1000

    return {
        "prediksi": CLASS_NAMES[pred],
        "keyakinan": f"{conf * 100:.1f}%",
        "latensi_ms": f"{latensi:.1f}"
    }


# ============================================================
# Bisa juga dijalankan dengan: python app.py
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)