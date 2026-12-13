# ============================================================
# COW & MASTITIS DETECTION
# YOLOv8 + FLASK GRAPHICAL DASHBOARD
# ============================================================

from flask import Flask, render_template_string, request, redirect, url_for
from ultralytics import YOLO
from pathlib import Path
from werkzeug.utils import secure_filename
import cv2
import uuid
import os
import base64

# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r"runs/cow_mastitis/yolov8n_training/weights/best.pt"

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "static/results"

ALLOWED_IMAGE = {
    "jpg",
    "jpeg",
    "png",
    "bmp",
    "webp"
}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ============================================================
# LOAD YOLO MODEL
# ============================================================

if not Path(MODEL_PATH).exists():

    raise FileNotFoundError(
        "\nYOLO model not found!\n\n"
        "Expected model:\n"
        f"{MODEL_PATH}\n\n"
        "Train the model first and make sure best.pt exists."
    )

print("=" * 70)
print("COW & MASTITIS DETECTION DASHBOARD")
print("=" * 70)
print("Loading YOLOv8 model...")
print("Model:", MODEL_PATH)

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("=" * 70)


# ============================================================
# HTML
# ============================================================

HTML = """

<!DOCTYPE html>

<html>

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>Cow & Mastitis AI Dashboard</title>

<style>

*{
    box-sizing:border-box;
    margin:0;
    padding:0;
}

body{

    font-family:
    "Segoe UI",
    Arial,
    sans-serif;

    background:
    linear-gradient(
        135deg,
        #07111f,
        #0b1d33,
        #102a43
    );

    color:white;

    min-height:100vh;

}


/* =========================================================
   HEADER
   ========================================================= */

.header{

    height:90px;

    background:
    linear-gradient(
        90deg,
        #081a2e,
        #123b5d,
        #0b2742
    );

    display:flex;

    align-items:center;

    justify-content:space-between;

    padding:
    0 35px;

    border-bottom:
    2px solid #1e9be8;

    box-shadow:
    0 5px 20px rgba(0,0,0,0.5);

}

.logo{

    display:flex;

    align-items:center;

    gap:15px;

}

.logo-icon{

    width:55px;

    height:55px;

    border-radius:15px;

    background:
    linear-gradient(
        135deg,
        #00d4ff,
        #0077ff
    );

    display:flex;

    align-items:center;

    justify-content:center;

    font-size:30px;

    box-shadow:
    0 0 20px rgba(0,212,255,0.5);

}

.logo h1{

    font-size:24px;

    letter-spacing:1px;

}

.logo p{

    color:#8bbbd8;

    font-size:13px;

    margin-top:3px;

}

.status{

    display:flex;

    align-items:center;

    gap:10px;

    background:#0d2941;

    padding:10px 18px;

    border-radius:30px;

    border:1px solid #1e5577;

}

.status-dot{

    width:11px;

    height:11px;

    border-radius:50%;

    background:#00e676;

    box-shadow:
    0 0 12px #00e676;

}


/* =========================================================
   MAIN
   ========================================================= */

.container{

    width:94%;

    max-width:1450px;

    margin:auto;

    padding:30px 0;

}


/* =========================================================
   STAT CARDS
   ========================================================= */

.stats{

    display:grid;

    grid-template-columns:
    repeat(4,1fr);

    gap:20px;

    margin-bottom:25px;

}

.card{

    background:
    rgba(13,38,61,0.92);

    border:
    1px solid #1b5277;

    border-radius:18px;

    padding:22px;

    box-shadow:
    0 10px 30px rgba(0,0,0,0.25);

    transition:0.25s;

}

.card:hover{

    transform:
    translateY(-4px);

    border-color:#26b7ff;

}

.card-title{

    color:#8fb8d0;

    font-size:13px;

    text-transform:uppercase;

    letter-spacing:1px;

}

.card-value{

    font-size:34px;

    font-weight:bold;

    margin-top:8px;

}

.card-sub{

    font-size:12px;

    color:#7896aa;

    margin-top:5px;

}

.blue .card-value{
    color:#25c7ff;
}

.green .card-value{
    color:#00e676;
}

.red .card-value{
    color:#ff5252;
}

.orange .card-value{
    color:#ffb300;
}


/* =========================================================
   CONTROL PANEL
   ========================================================= */

.panel{

    background:
    rgba(10,32,52,0.95);

    border:
    1px solid #1a5578;

    border-radius:20px;

    padding:25px;

    margin-bottom:25px;

}

.panel-title{

    font-size:19px;

    font-weight:bold;

    margin-bottom:18px;

}

.upload-row{

    display:flex;

    gap:15px;

    align-items:center;

    flex-wrap:wrap;

}

input[type=file]{

    background:#071b2c;

    color:#b9d8e8;

    padding:12px;

    border-radius:10px;

    border:1px solid #285a78;

}

.btn{

    border:none;

    border-radius:10px;

    padding:13px 24px;

    font-size:14px;

    font-weight:bold;

    cursor:pointer;

    color:white;

    transition:0.2s;

}

.btn:hover{

    transform:translateY(-2px);

}

.btn-blue{

    background:
    linear-gradient(
        135deg,
        #0099ff,
        #0066dd
    );

}

.btn-green{

    background:
    linear-gradient(
        135deg,
        #00c853,
        #009624
    );

}

.btn-red{

    background:
    linear-gradient(
        135deg,
        #ff5252,
        #d50000
    );

}


/* =========================================================
   CONTENT
   ========================================================= */

.content{

    display:grid;

    grid-template-columns:
    1.5fr 1fr;

    gap:25px;

}


/* =========================================================
   IMAGE
   ========================================================= */

.image-panel{

    background:
    #071b2c;

    border:
    1px solid #1c5576;

    border-radius:18px;

    overflow:hidden;

}

.image-header{

    padding:18px 20px;

    background:
    linear-gradient(
        90deg,
        #0c2c47,
        #103a5c
    );

    font-weight:bold;

}

.image-area{

    min-height:500px;

    display:flex;

    justify-content:center;

    align-items:center;

    padding:20px;

}

.result-image{

    max-width:100%;

    max-height:650px;

    border-radius:12px;

    box-shadow:
    0 10px 35px rgba(0,0,0,0.5);

}

.placeholder{

    text-align:center;

    color:#58778c;

}

.placeholder-icon{

    font-size:70px;

    margin-bottom:15px;

}


/* =========================================================
   DETECTION PANEL
   ========================================================= */

.detection-panel{

    background:
    #071b2c;

    border:
    1px solid #1c5576;

    border-radius:18px;

    overflow:hidden;

}

.detection-header{

    padding:18px 20px;

    background:
    linear-gradient(
        90deg,
        #0c2c47,
        #103a5c
    );

    font-weight:bold;

}

.detections{

    padding:20px;

}

.detection{

    background:#0c263d;

    border-radius:12px;

    padding:15px;

    margin-bottom:12px;

    border-left:4px solid #00b7ff;

}

.detection-name{

    display:flex;

    justify-content:space-between;

    font-weight:bold;

}

.progress{

    height:8px;

    background:#132f46;

    border-radius:10px;

    margin-top:10px;

    overflow:hidden;

}

.progress-bar{

    height:100%;

    border-radius:10px;

    background:
    linear-gradient(
        90deg,
        #00c6ff,
        #0072ff
    );

}

.conf{

    color:#7fc7e8;

    font-size:12px;

}


/* =========================================================
   ALERT
   ========================================================= */

.alert{

    margin-bottom:20px;

    padding:16px 20px;

    border-radius:12px;

    font-weight:bold;

}

.alert-danger{

    background:
    rgba(255,50,50,0.12);

    border:
    1px solid #ff4444;

    color:#ff7777;

}

.alert-safe{

    background:
    rgba(0,230,118,0.10);

    border:
    1px solid #00c853;

    color:#45ef91;

}


/* =========================================================
   FOOTER
   ========================================================= */

.footer{

    text-align:center;

    padding:25px;

    color:#55788e;

    font-size:12px;

}


/* =========================================================
   RESPONSIVE
   ========================================================= */

@media(max-width:1000px){

    .stats{

        grid-template-columns:
        repeat(2,1fr);

    }

    .content{

        grid-template-columns:1fr;

    }

}

@media(max-width:600px){

    .header{

        padding:15px;

        height:auto;

    }

    .status{

        display:none;

    }

    .stats{

        grid-template-columns:1fr;

    }

}

</style>

</head>


<body>


<!-- =======================================================
     HEADER
     ======================================================= -->

<div class="header">

    <div class="logo">

        <div class="logo-icon">
            🐄
        </div>

        <div>

            <h1>
                Cow & Mastitis AI
            </h1>

            <p>
                YOLOv8 Intelligent Detection System
            </p>

        </div>

    </div>


    <div class="status">

        <div class="status-dot"></div>

        AI MODEL ONLINE

    </div>

</div>


<!-- =======================================================
     MAIN
     ======================================================= -->

<div class="container">


{% if result %}

<!-- =======================================================
     STATISTICS
     ======================================================= -->

<div class="stats">

    <div class="card blue">

        <div class="card-title">
            Total Detections
        </div>

        <div class="card-value">
            {{ total }}
        </div>

        <div class="card-sub">
            Objects detected
        </div>

    </div>


    <div class="card green">

        <div class="card-title">
            Healthy Udder
        </div>

        <div class="card-value">
            {{ healthy }}
        </div>

        <div class="card-sub">
            Healthy detections
        </div>

    </div>


    <div class="card red">

        <div class="card-title">
            Mastitis
        </div>

        <div class="card-value">
            {{ mastitis }}
        </div>

        <div class="card-sub">
            Infected udder
        </div>

    </div>


    <div class="card orange">

        <div class="card-title">
            Lumpy Infection
        </div>

        <div class="card-value">
            {{ lumpy }}
        </div>

        <div class="card-sub">
            Suspected cases
        </div>

    </div>

</div>


{% if mastitis > 0 or lumpy > 0 %}

<div class="alert alert-danger">

    ⚠ AI SCREENING ALERT:
    Potential abnormality detected.
    Veterinary confirmation is recommended.

</div>

{% else %}

<div class="alert alert-safe">

    ✓ No mastitis or lumpy-infection class detected
    in this prediction.

</div>

{% endif %}

{% endif %}


<!-- =======================================================
     UPLOAD
     ======================================================= -->

<div class="panel">

    <div class="panel-title">

        📷 Upload Image for AI Analysis

    </div>


    <form
        action="/predict"
        method="POST"
        enctype="multipart/form-data"
    >

        <div class="upload-row">

            <input
                type="file"
                name="image"
                accept="image/*"
                required
            >

            <button
                class="btn btn-blue"
                type="submit"
            >

                🔍 ANALYZE IMAGE

            </button>

        </div>

    </form>

</div>


<!-- =======================================================
     CONTENT
     ======================================================= -->

<div class="content">


<!-- IMAGE -->

<div class="image-panel">

    <div class="image-header">

        🖼️ AI Annotated Result

    </div>

    <div class="image-area">

    {% if result %}

        <img
            class="result-image"
            src="{{ result }}"
        >

    {% else %}

        <div class="placeholder">

            <div class="placeholder-icon">
                🐄
            </div>

            <h2>
                Waiting for Image
            </h2>

            <p>
                Upload a cow image to start AI detection
            </p>

        </div>

    {% endif %}

    </div>

</div>


<!-- DETECTIONS -->

<div class="detection-panel">

    <div class="detection-header">

        🎯 Detection Results

    </div>


    <div class="detections">


    {% if detections %}

        {% for d in detections %}

        <div class="detection">

            <div class="detection-name">

                <span>
                    {{ d.name }}
                </span>

                <span class="conf">
                    {{ d.conf }}%
                </span>

            </div>


            <div class="progress">

                <div
                    class="progress-bar"
                    style="width:{{ d.conf }}%"
                ></div>

            </div>

        </div>

        {% endfor %}

    {% else %}

        <div class="placeholder">

            <p>
                No detection results yet.
            </p>

        </div>

    {% endif %}

    </div>

</div>


</div>


<!-- =======================================================
     CLASS INFORMATION
     ======================================================= -->

<div class="panel" style="margin-top:25px;">

    <div class="panel-title">
        🐄 Supported Detection Classes
    </div>

    <div style="
        display:grid;
        grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
        gap:12px;
    ">

        <div class="detection">
            Cow drinking water
        </div>

        <div class="detection">
            Cow feeding
        </div>

        <div class="detection">
            Cow lying
        </div>

        <div class="detection">
            Cow standing
        </div>

        <div class="detection">
            Healthy udder
        </div>

        <div class="detection">
            Lumpy infected cow
        </div>

        <div class="detection">
            Mastitis infected udder
        </div>

    </div>

</div>


</div>


<div class="footer">

    YOLOv8 • Flask • Computer Vision • Cow Health Monitoring

    <br><br>

    AI results are screening outputs and should not replace
    veterinary diagnosis.

</div>


</body>

</html>

"""


# ============================================================
# HOME
# ============================================================

@app.route("/")
def index():

    return render_template_string(

        HTML,

        result=None,

        detections=[],

        total=0,

        healthy=0,

        mastitis=0,

        lumpy=0

    )


# ============================================================
# PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":

        return redirect(url_for("index"))

    extension = file.filename.rsplit(".", 1)[-1].lower()

    if extension not in ALLOWED_IMAGE:

        return "Unsupported image format."

    unique_name = (
        str(uuid.uuid4())
        + "."
        + extension
    )

    input_path = os.path.join(
        UPLOAD_FOLDER,
        secure_filename(unique_name)
    )

    file.save(input_path)

    # ========================================================
    # YOLO PREDICTION
    # ========================================================

    results = model.predict(

        source=input_path,

        conf=0.40,

        imgsz=640,

        save=False,

        verbose=False

    )

    result = results[0]

    # ========================================================
    # CREATE ANNOTATED IMAGE
    # ========================================================

    annotated = result.plot()

    output_name = (
        str(uuid.uuid4())
        + ".jpg"
    )

    output_path = os.path.join(
        RESULT_FOLDER,
        output_name
    )

    cv2.imwrite(
        output_path,
        annotated
    )

    result_url = (
        "/static/results/"
        + output_name
    )

    # ========================================================
    # DETECTION DATA
    # ========================================================

    detections = []

    healthy = 0
    mastitis = 0
    lumpy = 0

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(
                box.cls[0]
            )

            confidence = float(
                box.conf[0]
            ) * 100

            class_name = result.names[
                class_id
            ]

            detections.append({

                "name": class_name,

                "conf":
                    round(
                        confidence,
                        1
                    )

            })

            # =================================================
            # CLASS COUNTERS
            # =================================================

            if class_name == "Healthy_udder":

                healthy += 1

            elif class_name == "Mastitis_infected_udder":

                mastitis += 1

            elif class_name == "Lumpy_infected_cow":

                lumpy += 1

    # Sort highest confidence first

    detections.sort(
        key=lambda x: x["conf"],
        reverse=True
    )

    total = len(detections)

    # ========================================================
    # DISPLAY
    # ========================================================

    return render_template_string(

        HTML,

        result=result_url,

        detections=detections,

        total=total,

        healthy=healthy,

        mastitis=mastitis,

        lumpy=lumpy

    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print(" COW & MASTITIS YOLOv8 FLASK DASHBOARD")
    print("=" * 70)

    print()
    print("Open browser:")
    print()
    print("http://127.0.0.1:5000")
    print()

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )
