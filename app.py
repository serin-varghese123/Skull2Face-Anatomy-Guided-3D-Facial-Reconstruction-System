import os
import json
import secrets
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.utils import secure_filename
from processing import SkullReconstructor

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
RESULTS_FOLDER = 'static/results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER

# Initialize Processor (Lazy load or global)
# Global initialization might take time, users should be aware
print("Initializing AI Models... this may take a moment.")
reconstructor = SkullReconstructor()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.json
        username = data.get('username')
        password = data.get('password')
        
        if username == 'admin' and password == 'admin123':
            session['user'] = username
            return jsonify({'success': True})
        return jsonify({'success': False, 'message': 'Invalid credentials'}), 401
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return jsonify({'success': True, 'filepath': filepath, 'filename': filename})
    return jsonify({'error': 'Invalid file type'}), 400

import threading
import time

# Global progress state
# In a real app, use Redis or a database with task IDs
generation_status = {
    "state": "idle", # idle, processing, completed, error
    "progress": 0,
    "message": "",
    "data": None
}

@app.route('/api/progress')
def get_progress():
    return jsonify(generation_status)

def run_generation_task(image_path, landmarks, custom_prompt=None, custom_depths=None, demographics=None):
    global generation_status
    try:
        generation_status["state"] = "processing"
        generation_status["progress"] = 0
        generation_status["message"] = "Starting..."

        # 1. Sample Tissue Depths
        if custom_depths and any(v is not None for v in custom_depths.values()):
            generation_status["message"] = "Using custom tissue depths..."
            # Fill missing with sampled or default
            sampled = reconstructor.sample_tissue_depths(seed=42, demographics=demographics, landmarks_2d=landmarks)
            depths = {}
            for k in sampled.keys():
                # Use custom if valid float, else sampled
                depths[k] = custom_depths.get(k) if custom_depths.get(k) is not None else sampled[k]
        else:
            generation_status["message"] = "Sampling tissue depths..."
            depths = reconstructor.sample_tissue_depths(seed=42, demographics=demographics, landmarks_2d=landmarks)
            
        generation_status["progress"] = 5
        generation_status["data"] = {'depths': depths} # Send intermediate data
        
        # 2. Build Prompt
        formatted_landmarks = {k: [v[0], v[1], 0] for k, v in landmarks.items()}
        
        if custom_prompt:
             prompt = custom_prompt
        else:
             prompt = reconstructor.build_prompt(depths, formatted_landmarks)
        
        # 3. Generate Face (This takes the most time)
        generation_status["message"] = "Generating face (Realistic Vision V6.0)..."
        
        filename = os.path.basename(image_path)
        base_name = os.path.splitext(filename)[0]
        generated_filename = f"{base_name}_face.png"
        generated_path = os.path.join(app.config['RESULTS_FOLDER'], generated_filename)
        
        def progress_callback(step, total_steps):
            # Map SD progress (0-100%) to overall progress (10-80%)
            sd_progress = step / total_steps
            overall = 10 + (sd_progress * 70)
            generation_status["progress"] = int(overall)
            
        reconstructor.generate_face(image_path, prompt, generated_path, progress_callback=progress_callback)
        generation_status["progress"] = 80
        
        # 4. 3D Reconstruction with ICP
        generation_status["message"] = "Reconstructing 3D face..."
        filename = os.path.basename(image_path)
        base_name = os.path.splitext(filename)[0]
        obj_filename = f"{base_name}_face.obj"
        obj_path = os.path.join(app.config['RESULTS_FOLDER'], obj_filename)
        
        try:
            # Reconstruct 3D face and align to skull landmarks
            final_obj_path, alignment_quality = reconstructor.reconstruct_3d_with_icp(
                generated_path, obj_path, landmarks, depths
            )
            model_url = f"/{obj_path}"
        except Exception as e:
            print(f"3D reconstruction failed: {e}")
            model_url = None
            alignment_quality = None
        
        # 5. Calculate ArcFace Cosine Similarity instead of alignment quality
        generation_status["message"] = "Calculating ArcFace similarity..."
        
        # Get the original skull image for comparison
        original_image_path = image_path
        
        try:
            # Calculate ArcFace similarity between original skull image and generated face
            arcface_similarity = reconstructor.calculate_arcface_similarity(
                original_image_path, generated_path
            )
        except Exception as e:
            print(f"ArcFace similarity calculation failed: {e}")
            arcface_similarity = {
                'similarity_score': 0.0,
                'classification': 'Unknown',
                'details': 'Similarity calculation failed',
                'cosine_similarity': 0.0,
                'method': 'error'
            }
        
        # 6. Analyze Age (simple estimation)
        generation_status["message"] = "Analyzing age..."
        estimated_age = reconstructor.analyze_age(generated_path)
        
        generation_status["progress"] = 100
        generation_status["message"] = "Complete!"
        
        generation_status["data"] = {
            'success': True,
            'depths': depths,
            'age': estimated_age,
            'generated_image_url': f"/{generated_path}",
            'model_url': model_url,
            'arcface_similarity': arcface_similarity,
            'alignment_quality': alignment_quality  # Keep for backward compatibility
        }
        generation_status["state"] = "completed"

    except Exception as e:
        print(f"Generation Error: {e}")
        generation_status["state"] = "error"
        generation_status["message"] = str(e)

@app.route('/api/generate', methods=['POST'])
def generate():
    global generation_status
    
    # Reset status
    generation_status = {
        "state": "idle",
        "progress": 0,
        "message": "Initializing...",
        "data": None
    }
    
    try:
        data = request.json
        image_path = data.get('image_path')
        landmarks = data.get('landmarks') 
        custom_prompt = data.get('custom_prompt')
        custom_depths = data.get('custom_depths')
        demographics = data.get('demographics')  # New parameter for VAE
        
        if not image_path or not landmarks:
            return jsonify({'error': 'Missing data'}), 400
            
        # Start background thread
        thread = threading.Thread(target=run_generation_task, args=(image_path, landmarks, custom_prompt, custom_depths, demographics))
        thread.start()
        
        return jsonify({'success': True, 'message': 'Task started'})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/refine', methods=['POST'])
def refine_mesh():
    try:
        data = request.json
        obj_rel_path = data.get('model_url', '').lstrip('/') # e.g., 'static/results/model.obj'
        obj_path = os.path.join(app.root_path, obj_rel_path)
        
        landmarks = data.get('landmarks')
        old_depths = data.get('old_depths')
        new_depths = data.get('new_depths')
        
        if not os.path.exists(obj_path):
            return jsonify({'success': False, 'error': 'Original mesh not found'}), 404
        
        # Create output path for refined mesh
        filename = f"refined_{int(time.time())}.obj"
        output_rel = os.path.join(app.config['RESULTS_FOLDER'], filename)
        output_path = os.path.join(app.root_path, output_rel)
        
        result_path = reconstructor.modify_mesh_depths(
            obj_path, output_path, landmarks, old_depths, new_depths
        )
        
        if result_path:
            return jsonify({
                'success': True, 
                'model_url': f"/{output_rel.replace(os.sep, '/')}"
            })
        else:
            return jsonify({'success': False, 'error': 'Refinement failed'}), 500

    except Exception as e:
        print(f"Refinement Exception: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False) 
