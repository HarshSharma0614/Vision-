"""
app.py - Flask Backend with Authentication & Per-User Isolation
"""

import os, csv, json, uuid, shutil, hashlib, logging, zipfile
from datetime import datetime
from functools import wraps
from flask import Flask, request, jsonify, send_from_directory, render_template, session
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()]
)
logger = logging.getLogger("app")

# ─── Flask App ────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.urandom(32)
CORS(app, supports_credentials=True)

# ─── Config ───────────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
USER_DATA_DIR     = os.path.join(BASE_DIR, "user_data")
USERS_CSV         = os.path.join(BASE_DIR, "users.csv")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

os.makedirs(USER_DATA_DIR, exist_ok=True)

ALLOWED_DS  = {'zip'}

# ─── CSV Helpers ──────────────────────────────────────────────────────────────
def _ensure_users_csv():
    if not os.path.exists(USERS_CSV):
        with open(USERS_CSV, 'w', newline='') as f:
            csv.writer(f).writerow(['user_id','username','email','password_hash','created_at','full_name'])

def _hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def _get_all_users():
    _ensure_users_csv()
    with open(USERS_CSV, newline='') as f:
        return list(csv.DictReader(f))

def _find_user(field, value):
    for u in _get_all_users():
        if u.get(field, '').lower() == value.lower():
            return u
    return None

def _save_user(user):
    _ensure_users_csv()
    users = _get_all_users()
    users.append(user)
    with open(USERS_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['user_id','username','email','password_hash','created_at','full_name'])
        w.writeheader(); w.writerows(users)

# ─── User Directory Helpers ───────────────────────────────────────────────────
def user_dir(uid):
    d = os.path.join(USER_DATA_DIR, uid)
    os.makedirs(d, exist_ok=True)
    return d

def user_datasets_dir(uid):
    d = os.path.join(user_dir(uid), "datasets")
    os.makedirs(d, exist_ok=True)
    return d

def user_models_dir(uid):
    d = os.path.join(user_dir(uid), "models")
    os.makedirs(d, exist_ok=True)
    return d

def user_predictions_dir(uid):
    d = os.path.join(user_dir(uid), "predictions")
    os.makedirs(d, exist_ok=True)
    return d

def user_outputs_dir(uid, dataset_name=None):
    base = os.path.join(user_dir(uid), "outputs")
    if dataset_name:
        base = os.path.join(base, dataset_name)
    os.makedirs(base, exist_ok=True)
    return base

def user_history_csv(uid):
    return os.path.join(user_dir(uid), "prediction_history.csv")

def user_datasets_csv(uid):
    return os.path.join(user_dir(uid), "datasets.csv")

def user_models_csv(uid):
    return os.path.join(user_dir(uid), "models.csv")

# ─── Auth Decorator ───────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({"error": "Not authenticated"}), 401
        return f(*args, **kwargs)
    return decorated

# ─── Dataset/Model CSV Helpers ────────────────────────────────────────────────
def _get_user_datasets(uid):
    csv_path = user_datasets_csv(uid)
    if not os.path.exists(csv_path): return []
    with open(csv_path, newline='') as f:
        return list(csv.DictReader(f))

def _save_dataset_record(uid, record):
    csv_path = user_datasets_csv(uid)
    rows = _get_user_datasets(uid)
    rows.append(record)
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset_id','name','path','classes','total_images','uploaded_at','status'])
        w.writeheader(); w.writerows(rows)

def _get_user_models(uid):
    csv_path = user_models_csv(uid)
    if not os.path.exists(csv_path): return []
    with open(csv_path, newline='') as f:
        return list(csv.DictReader(f))

def _save_model_record(uid, record):
    csv_path = user_models_csv(uid)
    rows = _get_user_models(uid)
    rows.append(record)
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model_id','name','dataset_name','model_type','accuracy','trained_at','path','epochs'])
        w.writeheader(); w.writerows(rows)

def _get_prediction_history(uid):
    csv_path = user_history_csv(uid)
    if not os.path.exists(csv_path): return []
    with open(csv_path, newline='') as f:
        return list(csv.DictReader(f))

def _save_prediction_record(uid, record):
    csv_path = user_history_csv(uid)
    rows = _get_prediction_history(uid)
    rows.append(record)
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['pred_id','image_filename','image_path','predicted_class','confidence','model_used','dataset_used','predicted_at'])
        w.writeheader(); w.writerows(rows)

# ─── Dataset Validation ───────────────────────────────────────────────────────
def validate_dataset_structure(dataset_path):
    issues = []
    warnings = []
    classes = {}

    if not os.path.isdir(dataset_path):
        return {"valid": False, "issues": ["Dataset path not found"], "warnings": [], "classes": {}}

    entries = os.listdir(dataset_path)
    subdirs = [e for e in entries if os.path.isdir(os.path.join(dataset_path, e))]
    loose_files = [e for e in entries if os.path.isfile(os.path.join(dataset_path, e))]

    if len(subdirs) == 0:
        issues.append("No class subfolders found. Images must be organized into subfolders (one per class).")
    if len(subdirs) == 1:
        issues.append("Only 1 class found. You need at least 2 classes for classification.")

    if loose_files:
        warnings.append(f"{len(loose_files)} file(s) found in dataset root (not in class folders). These will be ignored.")

    for cls_name in subdirs:
        cls_path = os.path.join(dataset_path, cls_name)
        imgs = [f for f in os.listdir(cls_path)
                if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp'))]
        non_imgs = [f for f in os.listdir(cls_path)
                    if not f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp'))
                    and os.path.isfile(os.path.join(cls_path, f))]
        classes[cls_name] = len(imgs)
        if len(imgs) == 0:
            issues.append(f"Class '{cls_name}' has no valid images (.jpg/.jpeg/.png/.bmp/.webp).")
        elif len(imgs) < 10:
            warnings.append(f"Class '{cls_name}' has only {len(imgs)} images. 20+ recommended.")
        if non_imgs:
            warnings.append(f"Class '{cls_name}': {len(non_imgs)} non-image files will be removed automatically.")

    counts = list(classes.values())
    if len(counts) >= 2:
        mn, mx = min(counts), max(counts)
        if mx > 0 and mn / mx < 0.5:
            warnings.append(f"Class imbalance (min:{mn} vs max:{mx}). Use augmentation to balance.")

    fix_steps = []
    if issues:
        fix_steps = [
            "Your zip should contain class folders at the top level: class_a/ → img1.jpg, img2.jpg ...",
            "Each folder name = class label (e.g. 'cats', 'dogs', 'rose', 'daisy').",
            "Supported image formats: .jpg .jpeg .png .bmp .webp",
            "Need at least 2 class folders with images in each.",
            "To re-zip: select all class folders → right-click → Compress → .zip"
        ]

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "classes": classes,
        "total_images": sum(counts),
        "num_classes": len(subdirs),
        "fix_steps": fix_steps
    }

def auto_fix_dataset(dataset_path):
    fixed = []
    entries = os.listdir(dataset_path)
    loose_imgs = [e for e in entries if os.path.isfile(os.path.join(dataset_path, e))
                  and e.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp'))]
    subdirs = [e for e in entries if os.path.isdir(os.path.join(dataset_path, e))]

    if loose_imgs and not subdirs:
        unk = os.path.join(dataset_path, "unknown_class")
        os.makedirs(unk, exist_ok=True)
        for img in loose_imgs:
            shutil.move(os.path.join(dataset_path, img), os.path.join(unk, img))
        fixed.append(f"Moved {len(loose_imgs)} loose images into 'unknown_class/' folder.")

    for cls_name in os.listdir(dataset_path):
        cls_path = os.path.join(dataset_path, cls_name)
        if not os.path.isdir(cls_path): continue
        non_imgs = [f for f in os.listdir(cls_path)
                    if not f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp'))
                    and os.path.isfile(os.path.join(cls_path, f))]
        for nf in non_imgs:
            os.remove(os.path.join(cls_path, nf))
        if non_imgs:
            fixed.append(f"Removed {len(non_imgs)} non-image file(s) from '{cls_name}/'.")
    return {"fixed": fixed}

# ─── HTML Pages ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("landing.html")


@app.route("/signin")
@app.route("/signin.html")
def signin_page():
    return render_template("signin.html")

@app.route("/signup")
def signup_page():
    return render_template("signup.html")

@app.route("/dashboard")
def dashboard():
    if 'user_id' not in session:
        from flask import redirect, url_for
        return redirect("/signin")
    return render_template("dashboard.html")

@app.route("/<page>.html")
def serve_page(page):
    allowed = {"data_analysis","preprocessing","augmentation","model_building",
               "training","evaluation","prediction","datasets","models","history"}
    if page not in allowed:
        return jsonify({"error": "Page not found"}), 404
    if 'user_id' not in session:
        from flask import redirect
        return redirect("/signin")
    return render_template(f"{page}.html")

@app.route("/shared.css")
def shared_css():
    return send_from_directory("templates", "shared.css", mimetype="text/css")

@app.route("/shared-bg.js")
def shared_bg():
    return send_from_directory("templates", "shared-bg.js", mimetype="application/javascript")

# ─── Auth API ─────────────────────────────────────────────────────────────────
@app.route("/api/auth/register", methods=["POST"])
def register():
    data = request.get_json()
    username  = (data.get("username") or "").strip()
    email     = (data.get("email") or "").strip().lower()
    password  = data.get("password") or ""
    full_name = (data.get("full_name") or "").strip()

    if not all([username, email, password]):
        return jsonify({"error": "Username, email and password are required"}), 400
    if len(username) < 3:
        return jsonify({"error": "Username must be at least 3 characters"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400
    if "@" not in email:
        return jsonify({"error": "Invalid email address"}), 400
    if _find_user("username", username):
        return jsonify({"error": "Username already taken"}), 409
    if _find_user("email", email):
        return jsonify({"error": "Email already registered"}), 409

    uid = str(uuid.uuid4())
    user = {
        "user_id": uid, "username": username, "email": email,
        "password_hash": _hash_pw(password),
        "created_at": datetime.now().isoformat(), "full_name": full_name
    }
    _save_user(user)
    user_dir(uid); user_datasets_dir(uid); user_models_dir(uid)
    user_predictions_dir(uid); user_outputs_dir(uid)

    session['user_id'] = uid
    session['username'] = username
    return jsonify({"success": True, "username": username, "user_id": uid})

@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json()
    identifier = (data.get("identifier") or "").strip()
    password   = data.get("password") or ""
    user = _find_user("username", identifier) or _find_user("email", identifier.lower())
    if not user or user["password_hash"] != _hash_pw(password):
        return jsonify({"error": "Invalid credentials"}), 401
    session['user_id'] = user['user_id']
    session['username'] = user['username']
    return jsonify({"success": True, "username": user['username'], "user_id": user['user_id']})

@app.route("/api/auth/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})

@app.route("/api/auth/me")
def me():
    if 'user_id' not in session:
        return jsonify({"authenticated": False}), 401
    user = _find_user("user_id", session['user_id'])
    if not user:
        return jsonify({"authenticated": False}), 401
    return jsonify({
        "authenticated": True,
        "user_id": user['user_id'],
        "username": user['username'],
        "email": user['email'],
        "full_name": user.get('full_name',''),
        "created_at": user.get('created_at','')
    })

# ─── Dataset API ──────────────────────────────────────────────────────────────
@app.route("/api/datasets/upload", methods=["POST"])
@login_required
def upload_dataset():
    uid = session['user_id']
    if "dataset" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["dataset"]
    ds_name = (request.form.get("dataset_name") or "").strip()
    if not ds_name:
        ds_name = secure_filename(file.filename.rsplit('.',1)[0])
    ds_name = secure_filename(ds_name) or "dataset_" + str(uuid.uuid4())[:8]

    ext = file.filename.rsplit('.',1)[-1].lower() if '.' in file.filename else ''
    if ext not in ALLOWED_DS:
        return jsonify({"error": "Only .zip files accepted"}), 400

    # Check for duplicate name
    existing = _get_user_datasets(uid)
    if any(d['name'] == ds_name for d in existing):
        return jsonify({"error": f"Dataset '{ds_name}' already exists. Choose a different name."}), 409

    ds_id = str(uuid.uuid4())[:8]
    ds_dir = os.path.join(user_datasets_dir(uid), ds_name)
    os.makedirs(ds_dir, exist_ok=True)

    zip_path = os.path.join(ds_dir, "upload.zip")
    file.save(zip_path)

    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(ds_dir)
        os.remove(zip_path)
    except zipfile.BadZipFile:
        shutil.rmtree(ds_dir, ignore_errors=True)
        return jsonify({"error": "Invalid or corrupted zip file"}), 400

    # Flatten single nested folder
    extracted = [e for e in os.listdir(ds_dir) if not e.startswith('.')]
    if len(extracted) == 1 and os.path.isdir(os.path.join(ds_dir, extracted[0])):
        inner = os.path.join(ds_dir, extracted[0])
        for item in os.listdir(inner):
            shutil.move(os.path.join(inner, item), os.path.join(ds_dir, item))
        try: os.rmdir(inner)
        except: pass

    fix_result = auto_fix_dataset(ds_dir)
    validation = validate_dataset_structure(ds_dir)

    try:
        classes_list = list(validation['classes'].keys())
    except:
        classes_list = []

    record = {
        "dataset_id": ds_id, "name": ds_name, "path": ds_dir,
        "classes": json.dumps(classes_list),
        "total_images": validation['total_images'],
        "uploaded_at": datetime.now().isoformat(),
        "status": "valid" if validation['valid'] else "issues"
    }
    _save_dataset_record(uid, record)

    return jsonify({
        "success": True, "dataset_id": ds_id, "name": ds_name,
        "validation": validation, "auto_fixes": fix_result['fixed']
    })

@app.route("/api/datasets/list", methods=["GET"])
@login_required
def list_datasets():
    uid = session['user_id']
    datasets = _get_user_datasets(uid)
    result = []
    for ds in datasets:
        try: classes = json.loads(ds['classes']) if ds['classes'] else []
        except: classes = []
        result.append({
            "dataset_id": ds['dataset_id'], "name": ds['name'],
            "classes": classes, "total_images": ds.get('total_images', 0),
            "uploaded_at": ds['uploaded_at'], "status": ds['status']
        })
    return jsonify({"datasets": result})

@app.route("/api/datasets/delete/<dataset_id>", methods=["DELETE"])
@login_required
def delete_dataset(dataset_id):
    uid = session['user_id']
    csv_path = user_datasets_csv(uid)
    rows = _get_user_datasets(uid)
    ds = next((d for d in rows if d['dataset_id'] == dataset_id), None)
    if not ds: return jsonify({"error": "Dataset not found"}), 404
    shutil.rmtree(ds['path'], ignore_errors=True)
    rows = [r for r in rows if r['dataset_id'] != dataset_id]
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset_id','name','path','classes','total_images','uploaded_at','status'])
        w.writeheader(); w.writerows(rows)
    return jsonify({"success": True})

# ─── Model API ────────────────────────────────────────────────────────────────
@app.route("/api/models/list", methods=["GET"])
@login_required
def list_models():
    uid = session['user_id']
    return jsonify({"models": _get_user_models(uid)})

@app.route("/api/models/delete/<model_id>", methods=["DELETE"])
@login_required
def delete_model(model_id):
    uid = session['user_id']
    csv_path = user_models_csv(uid)
    rows = _get_user_models(uid)
    mdl = next((m for m in rows if m['model_id'] == model_id), None)
    if not mdl: return jsonify({"error": "Model not found"}), 404
    if os.path.exists(mdl['path']): os.remove(mdl['path'])
    rows = [r for r in rows if r['model_id'] != model_id]
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model_id','name','dataset_name','model_type','accuracy','trained_at','path','epochs'])
        w.writeheader(); w.writerows(rows)
    return jsonify({"success": True})

# ─── ML Modules ───────────────────────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
@login_required
def analyze():
    try:
        from data_analysis import analyze_dataset
        uid = session['user_id']
        data = request.get_json()
        datasets = _get_user_datasets(uid)
        ds = next((d for d in datasets if d['name'] == data.get("dataset_name","")), None)
        if not ds: return jsonify({"error": "Dataset not found"}), 404
        return jsonify(analyze_dataset(ds['path']))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/preprocess", methods=["POST"])
@login_required
def preprocess():
    try:
        from preprocessing import run_preprocessing
        uid = session['user_id']
        data = request.get_json()
        ds_name = data.get("dataset_name","")
        datasets = _get_user_datasets(uid)
        ds = next((d for d in datasets if d['name'] == ds_name), None)
        if not ds: return jsonify({"error": "Dataset not found"}), 404
        out_path = os.path.join(user_outputs_dir(uid, ds_name), "preprocessed")
        return jsonify(run_preprocessing(input_path=ds['path'], output_path=out_path, img_size=data.get("img_size",224)))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/augment", methods=["POST"])
@login_required
def augment():
    try:
        from augmentation import run_augmentation
        uid = session['user_id']
        data = request.get_json()
        ds_name = data.get("dataset_name","")
        out_base = user_outputs_dir(uid, ds_name)
        return jsonify(run_augmentation(
            input_path=os.path.join(out_base, "preprocessed"),
            output_path=os.path.join(out_base, "augmented"),
            augment_factor=data.get("augment_factor",3)
        ))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/build_model", methods=["POST"])
@login_required
def build_model():
    try:
        from model_building import build_transfer_model
        data = request.get_json()
        return jsonify(build_transfer_model(
            model_type=data.get("model_type","MobileNetV2"),
            num_classes=data.get("num_classes",2),
            dropout_rate=data.get("dropout_rate",0.5)
        ))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/train", methods=["POST"])
@login_required
def train():
    try:
        from training import run_training
        uid = session['user_id']
        data = request.get_json()
        ds_name = data.get("dataset_name","")
        model_name = data.get("model_name", f"{ds_name}_model")
        out_base = user_outputs_dir(uid, ds_name)
        model_save_path = os.path.join(user_models_dir(uid), f"{secure_filename(model_name)}.h5")

        result = run_training(
            data_path=os.path.join(out_base, "augmented"),
            model_type=data.get("model_type","MobileNetV2"),
            epochs=data.get("epochs",20),
            batch_size=data.get("batch_size",16),
            learning_rate=data.get("learning_rate",0.001),
            model_save_path=model_save_path
        )

        model_id = str(uuid.uuid4())[:8]
        _save_model_record(uid, {
            "model_id": model_id, "name": model_name, "dataset_name": ds_name,
            "model_type": data.get("model_type","MobileNetV2"),
            "accuracy": result.get("best_val_accuracy", 0),
            "trained_at": datetime.now().isoformat(),
            "path": model_save_path, "epochs": data.get("epochs",20)
        })
        result["model_id"] = model_id
        result["status"] = "success"
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/evaluate", methods=["POST"])
@login_required
def evaluate():
    try:
        from evaluation import run_evaluation
        uid = session['user_id']
        data = request.get_json()
        models = _get_user_models(uid)
        mdl = next((m for m in models if m['model_id'] == data.get("model_id","")), None)
        if not mdl: return jsonify({"error": "Model not found"}), 404
        out_base = user_outputs_dir(uid, data.get("dataset_name",""))
        return jsonify(run_evaluation(
            data_path=os.path.join(out_base, "augmented"),
            model_path=mdl['path']
        ))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict", methods=["POST"])
@login_required
def predict():
    try:
        from prediction import predict_image
        uid = session['user_id']
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        models = _get_user_models(uid)
        mdl = next((m for m in models if m['model_id'] == request.form.get("model_id","")), None)
        if not mdl: return jsonify({"error": "Model not found"}), 404

        pred_id = str(uuid.uuid4())[:8]
        fname = f"{pred_id}_{secure_filename(file.filename)}"
        save_path = os.path.join(user_predictions_dir(uid), fname)
        file.save(save_path)

        result = predict_image(image_path=save_path, model_path=mdl['path'])

        _save_prediction_record(uid, {
            "pred_id": pred_id, "image_filename": file.filename,
            "image_path": fname,
            "predicted_class": result.get("class",""),
            "confidence": result.get("confidence", 0),
            "model_used": mdl['name'], "dataset_used": mdl['dataset_name'],
            "predicted_at": datetime.now().isoformat()
        })
        result["pred_id"] = pred_id
        result["image_url"] = f"/api/prediction_image/{uid}/{fname}"
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/prediction_image/<uid>/<fname>")
@login_required
def serve_prediction_image(uid, fname):
    if uid != session.get('user_id'):
        return jsonify({"error": "Forbidden"}), 403
    return send_from_directory(user_predictions_dir(uid), fname)

@app.route("/api/history")
@login_required
def get_history():
    uid = session['user_id']
    history = _get_prediction_history(uid)
    history = list(reversed(history))
    for h in history:
        h['image_url'] = f"/api/prediction_image/{uid}/{h['image_path']}"
    return jsonify({"history": history})

@app.route("/api/history/clear", methods=["DELETE"])
@login_required
def clear_history():
    uid = session['user_id']
    csv_path = user_history_csv(uid)
    if os.path.exists(csv_path): os.remove(csv_path)
    pred_dir = user_predictions_dir(uid)
    for f in os.listdir(pred_dir):
        fp = os.path.join(pred_dir, f)
        if os.path.isfile(fp): os.remove(fp)
    return jsonify({"success": True})

@app.route("/api/dashboard/stats")
@login_required
def dashboard_stats():
    uid = session['user_id']
    models = _get_user_models(uid)
    history = _get_prediction_history(uid)
    best_acc = 0
    for m in models:
        try:
            v = float(m.get('accuracy', 0))
            if v > best_acc: best_acc = v
        except: pass
    display_acc = round(best_acc * 100, 1) if best_acc <= 1 else round(best_acc, 1)
    return jsonify({
        "datasets": len(_get_user_datasets(uid)),
        "models": len(models),
        "predictions": len(history),
        "best_accuracy": display_acc
    })

@app.route("/api/health")
def health():
    return jsonify({"status": "running"})

if __name__ == "__main__":
    _ensure_users_csv()
    logger.info("Starting ML Studio on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
