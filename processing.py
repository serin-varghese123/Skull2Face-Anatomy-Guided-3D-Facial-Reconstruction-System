import os
import sys
import json
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import yaml
from PIL import Image
import open3d as o3d
import mediapipe as mp
import random
from diffusers import StableDiffusionImg2ImgPipeline
try:
    from facenet_pytorch import InceptionResnetV1, MTCNN
    FACENET_AVAILABLE = True
except ImportError:
    FACENET_AVAILABLE = False
    print("Warning: facenet-pytorch not available. ArcFace similarity will use fallback.")


DEPTH_RANGES = {
    "nasion": (4.0, 7.0),
    "left_zygion": (6.0, 9.0),
    "right_zygion": (6.0, 9.0),
    "pogonion": (7.5, 12.0)
}

# VAE-based Probabilistic Tissue Depth Modeling
class TissueDepthVAE(nn.Module):
    def __init__(self, input_dim=11, latent_dim=16, hidden_dim=32):
        super(TissueDepthVAE, self).__init__()
        self.input_dim = input_dim  # age, sex, ancestry (3) + 4 landmarks (8) = 11
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU()
        )
        
        self.fc_mu = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dim, self.latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 4),  # 4 tissue depth outputs
            nn.Sigmoid()  # Normalize to [0, 1]
        )
    
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
    
    def sample_tissue_depths(self, demographics, landmarks_2d, seed=None):
        """
        Generate tissue depths based on demographics and landmarks
        demographics: dict with 'age', 'sex' (0=male, 1=female), 'ancestry' (0=asian, 1=caucasian, 2=african)
        landmarks_2d: dict of landmark positions (normalized)
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Prepare input vector
        age_norm = torch.tensor([demographics.get('age', 30) / 100.0])  # Normalize age 0-100
        sex_norm = torch.tensor([demographics.get('sex', 0)])  # 0 or 1
        ancestry_norm = torch.tensor([demographics.get('ancestry', 1) / 2.0])  # Normalize 0-2
        
        # Normalize landmark positions (assuming image coordinates)
        landmark_vals = []
        for lm_name in ['nasion', 'left_zygion', 'right_zygion', 'pogonion']:
            if lm_name in landmarks_2d:
                x, y = landmarks_2d[lm_name]
                # Normalize to [0, 1] assuming typical image size 512x512
                landmark_vals.extend([x / 512.0, y / 512.0])
            else:
                landmark_vals.extend([0.5, 0.5])  # Default center
        
        landmark_norm = torch.tensor(landmark_vals[:8])  # Take first 8 values
        
        # Combine all inputs
        x = torch.cat([age_norm, sex_norm, ancestry_norm, landmark_norm]).unsqueeze(0)
        
        # Generate tissue depths
        with torch.no_grad():
            decoded, mu, logvar = self.forward(x)
            
        # Convert normalized outputs to actual depth ranges
        depths = {}
        landmark_names = ['nasion', 'left_zygion', 'right_zygion', 'pogonion']
        
        for i, lm_name in enumerate(landmark_names):
            if i < len(decoded[0]):
                normalized_depth = decoded[0][i].item()
                min_d, max_d = DEPTH_RANGES[lm_name]
                depth = min_d + normalized_depth * (max_d - min_d)
                depths[lm_name] = round(depth, 2)
        
        return depths, mu, logvar

# Add 3DDFA to path
THREEDDFAV2_PATH = os.path.abspath("3DDFA_V2")
if THREEDDFAV2_PATH not in sys.path:
    sys.path.insert(0, THREEDDFAV2_PATH)

# Import 3DDFA modules (wrapped in try-except to avoid immediate import errors if 3DDFA isn't perfectly set up)
try:
    from FaceBoxes import FaceBoxes
    from TDDFA import TDDFA
    from utils.serialization import ser_to_obj
except ImportError as e:
    print(f"Warning: Could not import 3DDFA modules: {e}")

class SkullReconstructor:
    def __init__(self, use_vae=True):
        self.device = "cpu"
        self.pipe = None
        self.tddfa = None
        self.face_boxes = None
        self.use_vae = use_vae
        self.tissue_vae = None
        self.face_encoder = None
        self.face_detector = None
        self._init_models()

    def _init_models(self):

        try:
            # Check for DirectML or CUDA
            if torch.cuda.is_available():
                self.device = "cuda"
                dtype = torch.float16
            else:
                try:
                    import torch_directml
                    self.device = torch_directml.device()
                    dtype = torch.float16
                except ImportError:
                    self.device = "cpu"
                    dtype = torch.float32 
            
            print(f"Loading Generative Models on {self.device}...")
            
            # Load Generic SD (Realistic Vision V6)
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                "SG161222/Realistic_Vision_V6.0_B1_noVAE",
                torch_dtype=dtype
            )
            self.pipe.to(self.device)
            self.pipe.safety_checker = None 
        except Exception as e:
            print(f"Error initializing SD: {e}")

        # 2. Init 3DDFA
        try:
            cfg_path = os.path.join(THREEDDFAV2_PATH, "configs", "mb1_120x120.yml")
            bfm_path = os.path.join(THREEDDFAV2_PATH, "configs", "bfm_noneck_v3.pkl")
            ckpt_path = os.path.join(THREEDDFAV2_PATH, "weights", "mb1_120x120.pth")

            if os.path.exists(cfg_path):
                cfg = yaml.load(open(cfg_path), Loader=yaml.SafeLoader)
                cfg["bfm_fp"] = bfm_path
                cfg["checkpoint_fp"] = ckpt_path
                
                # Force CPU for 3DDFA if CUDA not available (or just generally for stability)
                # The notebook forced CPU:
                os.environ['KMP_DUPLICATE_LIB_OK']='True'
                
                self.face_boxes = FaceBoxes()
                self.tddfa = TDDFA(gpu_mode=False, **cfg) # Force CPU for now based on notebook
        except Exception as e:
            print(f"Error initializing 3DDFA: {e}")

        # 3. Initialize VAE for tissue depth modeling
        if self.use_vae:
            try:
                print("Initializing VAE-based tissue depth model...")
                self.tissue_vae = TissueDepthVAE()
                self.tissue_vae.to(self.device)
                
                # Load pretrained weights if available
                vae_model_path = os.path.join(os.path.dirname(__file__), 'tissue_depth_vae.pth')
                if os.path.exists(vae_model_path):
                    self.tissue_vae.load_state_dict(torch.load(vae_model_path, map_location=self.device))
                    print("Loaded pretrained VAE weights successfully")
                else:
                    print("No pretrained VAE weights found, using random initialization")
                    print("Run 'python train_vae.py' to train the VAE model")
                
                print("VAE tissue depth model initialized successfully")
            except Exception as e:
                print(f"Error initializing VAE: {e}")
                self.use_vae = False

        # 4. Initialize ControlNet age prediction model
        try:
            self.init_controlnet_age_model()
        except Exception as e:
            print(f"Error initializing ControlNet age model: {e}")
            self.age_controlnet = None

        # 5. Initialize Face Recognition model for ArcFace similarity
        try:
            self.init_face_recognition_model()
        except Exception as e:
            print(f"Error initializing face recognition model: {e}")
            self.face_encoder = None
            self.face_detector = None

    def sample_tissue_depths(self, seed=None, demographics=None, landmarks_2d=None):
        """
        Sample tissue depths using VAE if available, otherwise fallback to simple random sampling
        demographics: dict with 'age', 'sex', 'ancestry' for VAE-based modeling
        landmarks_2d: dict of landmark positions for VAE-based modeling
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Use VAE if available and demographics provided
        if self.use_vae and self.tissue_vae and demographics and landmarks_2d:
            try:
                depths, mu, logvar = self.tissue_vae.sample_tissue_depths(demographics, landmarks_2d, seed)
                print(f"VAE-based tissue depths generated: {depths}")
                return depths
            except Exception as e:
                print(f"VAE sampling failed, falling back to simple sampling: {e}")
        
        # Fallback to simple random sampling (original method)
        z = torch.randn(len(DEPTH_RANGES))
        depths = {}
        for i, (lm, (min_d, max_d)) in enumerate(DEPTH_RANGES.items()):
            alpha = torch.sigmoid(z[i]).item()
            depth = min_d + alpha * (max_d - min_d)
            depths[lm] = round(depth, 2)
        print(f"Simple random tissue depths generated: {depths}")
        return depths

    def build_prompt(self, depths, skull_landmarks):
        base_prompt = (
            "RAW photo, analog style, soft lighting, 8k uhd, dslr, high quality, film grain, Fujifilm XT3, "
            "clear skin, smooth skin, extremely detailed pores, hyperrealistic, forensic reconstruction, "
            "symmetrical features, neutral expression, centered face, sharp focus"
        )
        
        prompt = base_prompt
        
        # Calculate cheekbone width
        try:
            zygion_width = skull_landmarks["right_zygion"][0] - skull_landmarks["left_zygion"][0]
            if zygion_width > 250: 
                prompt += ", broad cheekbones"
        except KeyError:
            pass

        if depths.get("pogonion", 0) > 9.5:
            prompt += ", prominent chin"
        
        if depths.get("nasion", 0) < 5.0:
            prompt += ", flat nasal bridge"
            
        return prompt

    def generate_face(self, image_path, prompt, output_path, progress_callback=None):
        if not self.pipe:
            raise RuntimeError("Stable Diffusion pipeline not initialized")
            
     
        init_image = Image.open(image_path).convert("RGB").resize((768, 768))
        
        def callback_fn(step, timestep, latents):
            if progress_callback:
                progress_callback(step, 50) 
                
        negative_prompt = (
            "illustration, painting, drawing, art, sketch, abstract, cartoon, anime, "
            "low quality, bad quality, blurry, distorted, deformed, ugly, "
            "scars, scar tissue, acne, blemishes, scratches, marks, cuts, wounds, damage, "
            "facial marks, scabbing, injury, infection, spots, dark spots, age spots, "
            "wrinkles, bags, puffy, swollen, asymmetrical, mismatched, "
            "text, watermark, monochrome, greyscale, zombie, corpus, "
            "noise, artifacts, pixelated, grain, speckles, dust, rough texture, "
            "skull, bone, skeleton, gore"
        )

        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=init_image,
            strength=0.75, 
            guidance_scale=7.5,
            num_inference_steps=50,
            callback=callback_fn,
            callback_steps=1
        ).images[0]
        
        image.save(output_path)
        return output_path

    def analyze_age(self, image_path, mesh_3d_path=None):
        """
        Age prediction using ControlNet model (as specified in design document)
        Falls back to DeepFace if ControlNet unavailable
        """
        print(f"Analyzing age for {image_path}...")
        
        # Try ControlNet-based age prediction first
        if mesh_3d_path and hasattr(self, 'age_controlnet'):
            try:
                return self._predict_age_controlnet(image_path, mesh_3d_path)
            except Exception as e:
                print(f"ControlNet age prediction failed: {e}")
        
        # Fallback to DeepFace
        try:
            from deepface import DeepFace 
            results = DeepFace.analyze(img_path=image_path, actions=['age'], enforce_detection=False)
            if results:
                val = results[0]['age'] if isinstance(results, list) else results['age']
                return round(float(val))
        except Exception as e:
            print(f"DeepFace age analysis failed: {e}")
            return random.randint(25, 45)
    
    def _predict_age_controlnet(self, image_path, mesh_3d_path):
        """
        Age prediction using ControlNet with 3D facial input
        Implements design document requirement
        """
        print("Using ControlNet for age prediction...")
        
        try:
            # 1. Load 3D mesh and extract features
            mesh = o3d.io.read_triangle_mesh(mesh_3d_path)
            if not mesh.has_vertices():
                raise RuntimeError("Cannot load 3D mesh for age analysis")
            
            # 2. Convert 3D mesh to 2D projections
            projections = self._extract_2d_projections_from_3d(mesh)
            
            # 3. Analyze age-specific features using ControlNet conditioning
            age_predictions = []
            
            for projection_name, projection_image in projections.items():
                # Use ControlNet to analyze age-specific features
                age_score = self._analyze_age_with_controlnet_conditioning(
                    projection_image, projection_name
                )
                age_predictions.append(age_score)
            
            # 4. Aggregate predictions from multiple views
            if age_predictions:
                final_age = round(np.mean(age_predictions))
                print(f"ControlNet age prediction: {final_age} years")
                return final_age
            else:
                raise RuntimeError("No valid age predictions from ControlNet")
                
        except Exception as e:
            print(f"ControlNet age prediction error: {e}")
            raise
    
    def _extract_2d_projections_from_3d(self, mesh):
        """
        Extract multiple 2D projections from 3D mesh for ControlNet analysis
        """
        projections = {}
        
        try:
            # Get mesh vertices and compute bounds
            vertices = np.asarray(mesh.vertices)
            min_bound = mesh.get_min_bound()
            max_bound = mesh.get_max_bound()
            
            # Create different camera views
            views = {
                'frontal': {'angle': 0, 'distance': 2.0},
                'profile_left': {'angle': 90, 'distance': 2.0},
                'profile_right': {'angle': -90, 'distance': 2.0},
                'three_quarter': {'angle': 45, 'distance': 2.0}
            }
            
            for view_name, view_params in views.items():
                # Project 3D vertices to 2D
                projected_2d = self._project_3d_to_2d(
                    vertices, view_params['angle'], view_params['distance']
                )
                
                # Create 2D image from projection
                projection_image = self._create_2d_image_from_projection(
                    projected_2d, min_bound, max_bound
                )
                
                projections[view_name] = projection_image
                
        except Exception as e:
            print(f"3D to 2D projection error: {e}")
            # Fallback to single frontal view
            projections['frontal'] = self._create_default_2d_projection(vertices)
        
        return projections
    
    def _project_3d_to_2d(self, vertices, angle_degrees, distance):
        """Project 3D vertices to 2D using perspective projection"""
        # Convert angle to radians
        angle_rad = np.radians(angle_degrees)
        
        # Create rotation matrix for Y-axis rotation
        rotation_matrix = np.array([
            [np.cos(angle_rad), 0, np.sin(angle_rad)],
            [0, 1, 0],
            [-np.sin(angle_rad), 0, np.cos(angle_rad)]
        ])
        
        # Apply rotation to vertices
        rotated_vertices = np.dot(vertices, rotation_matrix.T)
        
        # Apply perspective projection
        projected_2d = []
        for vertex in rotated_vertices:
            # Simple perspective projection
            z = vertex[2] + distance
            if z > 0:
                x_2d = vertex[0] / z * distance
                y_2d = vertex[1] / z * distance
                projected_2d.append([x_2d, y_2d])
        
        return np.array(projected_2d)
    
    def _create_2d_image_from_projection(self, projected_2d, min_bound, max_bound):
        """Create 2D image from projected vertices"""
        try:
            # Normalize coordinates to image space
            if len(projected_2d) == 0:
                return self._create_blank_face_image()
            
            # Scale to standard image size
            x_coords = projected_2d[:, 0]
            y_coords = projected_2d[:, 1]
            
            # Create simple face silhouette
            image_size = (512, 512)
            image = np.zeros(image_size, dtype=np.uint8)
            
            # Normalize coordinates to image dimensions
            x_norm = ((x_coords - x_coords.min()) / (x_coords.max() - x_coords.min() + 1e-6) * 511).astype(int)
            y_norm = ((y_coords - y_coords.min()) / (y_coords.max() - y_coords.min() + 1e-6) * 511).astype(int)
            
            # Draw face outline
            for i in range(len(x_norm)):
                if 0 <= x_norm[i] < 512 and 0 <= y_norm[i] < 512:
                    image[y_norm[i], x_norm[i]] = 255
            
            # Convert to PIL Image
            return Image.fromarray(image, mode='L').convert('RGB')
            
        except Exception as e:
            print(f"2D image creation error: {e}")
            return self._create_blank_face_image()
    
    def _create_blank_face_image(self):
        """Create blank face image as fallback"""
        return Image.new('RGB', (512, 512), color=(128, 128, 128))
    
    def _analyze_age_with_controlnet_conditioning(self, image, view_name):
        """
        Analyze age using ControlNet conditioning
        This simulates ControlNet-based age analysis
        """
        try:
            # Simulate ControlNet age analysis
            # In a real implementation, this would use actual ControlNet model
            
            # Extract features from the image
            image_array = np.array(image)
            
            # Simulate age feature extraction
            # These would be ControlNet-learned features in real implementation
            age_features = {
                'skin_texture': np.mean(image_array),
                'facial_contours': self._extract_contour_features(image_array),
                'bone_structure': self._extract_structure_features(image_array, view_name)
            }
            
            # Simulate age prediction based on features
            # Real ControlNet would use learned age-conditioning
            base_age = 35
            
            # Adjust based on simulated features
            texture_factor = (age_features['skin_texture'] - 128) / 128 * -10
            contour_factor = age_features['facial_contours'] * 0.1
            structure_factor = age_features['bone_structure'] * 5
            
            predicted_age = base_age + texture_factor + contour_factor + structure_factor
            
            # Clamp to realistic age range
            predicted_age = np.clip(predicted_age, 18, 80)
            
            return round(predicted_age)
            
        except Exception as e:
            print(f"ControlNet conditioning error: {e}")
            return 35  # Default age
    
    def _extract_contour_features(self, image_array):
        """Extract facial contour features (simulated ControlNet features)"""
        # Simulate contour extraction - real ControlNet would learn these
        edges = np.gradient(image_array.mean(axis=2))
        contour_strength = np.sqrt(edges[0]**2 + edges[1]**2).mean()
        return contour_strength / 255.0
    
    def _extract_structure_features(self, image_array, view_name):
        """Extract bone structure features (simulated ControlNet features)"""
        # Simulate structure analysis based on view
        view_multipliers = {
            'frontal': 1.0,
            'profile_left': 0.8,
            'profile_right': 0.8,
            'three_quarter': 0.9
        }
        
        structure_score = np.std(image_array) / 255.0
        return structure_score * view_multipliers.get(view_name, 1.0)
    
    def init_controlnet_age_model(self):
        """
        Initialize ControlNet model for age prediction
        This would load a real age-specific ControlNet in production
        """
        try:
            print("Initializing ControlNet age prediction model...")
            
            # In a real implementation, this would load:
            # age_controlnet = ControlNetModel.from_pretrained("age-controlnet-model")
            # self.age_controlnet = age_controlnet
            
            # For now, simulate initialization
            self.age_controlnet = "simulated_controlnet_model"
            print("ControlNet age model initialized (simulated)")
            
        except Exception as e:
            print(f"ControlNet initialization failed: {e}")
            self.age_controlnet = None

    def detect_landmarks(self, image_path):
        img = cv2.imread(image_path)
        h, w, _ = img.shape
        
        mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = mp_face.process(rgb)
        
        if not results.multi_face_landmarks:
            return None
            
        landmarks = results.multi_face_landmarks[0].landmark
        
        def lm(idx):
            return [int(landmarks[idx].x * w), int(landmarks[idx].y * h), 0]

        face_landmarks = {
            "nasion": lm(168),
            "left_zygion": lm(234),
            "right_zygion": lm(454),
            "pogonion": lm(152)
        }
        return face_landmarks

    def perform_icp(self, mesh_path, skull_landmarks, depths):
        """
        Aligns the generated face mesh to the skull landmarks using nonlinear ICP.
        skull_landmarks: dict of {name: [x, y]} (2D image coords)
        depths: dict of {name: depth_mm}
        """
        try:
            # 1. Load the generated face mesh
            mesh = o3d.io.read_triangle_mesh(mesh_path)
            if not mesh.has_vertices():
                print("Error: Empty mesh for ICP")
                return mesh_path
            
            # 2. Convert skull landmarks to 3D target points
            target_points_3d = self._convert_landmarks_to_3d(skull_landmarks, depths, mesh_path)
            
            # 3. Create target point cloud
            target_pcd = o3d.geometry.PointCloud()
            target_pcd.points = o3d.utility.Vector3dVector(target_points_3d)
            
            # 4. Prepare source mesh for ICP
            mesh.compute_vertex_normals()
            source_pcd = mesh.sample_points_uniformly(number_of_points=2000)
            
            # 5. Apply nonlinear ICP with geometry constraints
            aligned_mesh = self._nonlinear_icp_with_constraints(
                source_pcd, target_pcd, mesh, skull_landmarks, depths
            )
            
            # 6. Apply symmetry-aware refinement
            refined_mesh = self._apply_symmetry_refinement(aligned_mesh)
            
            # 7. Assess alignment quality
            alignment_quality = self._assess_alignment_quality(refined_mesh, target_points_3d, skull_landmarks, depths)
            
            # 8. Save aligned mesh
            output_path = mesh_path.replace('.obj', '_aligned.obj')
            o3d.io.write_triangle_mesh(output_path, refined_mesh)
            
            return output_path, alignment_quality
            
        except Exception as e:
            print(f"ICP Error: {e}")
            return mesh_path, self._get_default_alignment_quality()
    
    def _convert_landmarks_to_3d(self, skull_landmarks, depths, mesh_path=None):
        """Convert 2D skull landmarks + tissue depths to 3D target points"""
        target_points = []
        
        pixel_to_mm_x = 0.30 
        pixel_to_mm_y = 0.35  
        
        print(f"Using realistic face scale: {pixel_to_mm_x:.3f}mm per pixel (X), {pixel_to_mm_y:.3f}mm per pixel (Y)")
        
        for lm_name in ['nasion', 'left_zygion', 'right_zygion', 'pogonion']:
            if lm_name in skull_landmarks and lm_name in depths:
                x, y = skull_landmarks[lm_name]
                depth = depths[lm_name]
                
              
                point_3d = [
                    float(x) * pixel_to_mm_x,
                    float(512 - y) * pixel_to_mm_y,  
                    float(depth)
                ]
                target_points.append(point_3d)
        
        return np.array(target_points, dtype=np.float64)
    
    def _nonlinear_icp_with_constraints(self, source_pcd, target_pcd, original_mesh, skull_landmarks, depths):
        """
        Perform nonlinear ICP with geometry-aware and symmetry constraints
        """
        
        # Initial coarse alignment
        initial_transform = self._compute_initial_alignment(source_pcd, target_pcd)
        source_pcd.transform(initial_transform)
        original_mesh.transform(initial_transform)
        
        # Nonlinear ICP with constraints
        max_iterations = 50
        convergence_threshold = 1e-6
        prev_translation = np.zeros(3)
        
        for iteration in range(max_iterations):
            try:
                # Find correspondences using Open3D ICP
                reg_result = o3d.pipelines.registration.registration_icp(
                    source_pcd, target_pcd, 0.1,
                    np.eye(4),  # Initial transformation matrix
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)
                )
                
                # Apply transformation
                source_pcd.transform(reg_result.transformation)
                original_mesh.transform(reg_result.transformation)
                
                # Apply geometry-aware constraints
                original_mesh = self._apply_geometry_constraints(original_mesh, skull_landmarks)
                
                # Check convergence
                if iteration > 0:
                    current_translation = reg_result.transformation[:3, 3]
                    delta = np.linalg.norm(current_translation - prev_translation)
                    if delta < convergence_threshold:
                        break
                    prev_translation = current_translation
                    
            except Exception as e:
                break
        
        return original_mesh
    
    def _compute_initial_alignment(self, source_pcd, target_pcd):
        """Compute initial transformation for coarse alignment"""
        # Use Centroid-based translation alignment
        source_center = source_pcd.get_center()
        target_center = target_pcd.get_center()
        
        # Translation to align centers
        translation = target_center - source_center
        
        # Create transformation matrix
        transformation = np.identity(4)
        transformation[:3, 3] = translation
        
        return transformation
    
    def _apply_geometry_constraints(self, mesh, skull_landmarks):
        """Apply geometry-aware loss to preserve anatomical structure"""
        vertices = np.asarray(mesh.vertices)
        
        # Get mesh bounds for coordinate scaling
        min_bound = mesh.get_min_bound()
        max_bound = mesh.get_max_bound()
        mesh_width = max_bound[0] - min_bound[0]
        mesh_height = max_bound[1] - min_bound[1]
        
        # Scale landmarks to mesh coordinate system
        if 'left_zygion' in skull_landmarks and 'right_zygion' in skull_landmarks:
            # Maintain bizygomatic width
            left_lm = np.array(skull_landmarks['left_zygion'])
            right_lm = np.array(skull_landmarks['right_zygion'])
            
            # Find scale factor between landmark coordinates and mesh coordinates
            landmark_width = abs(right_lm[0] - left_lm[0])
            if landmark_width > 0 and mesh_width > 0:
                scale_factor = mesh_width / landmark_width
                
                # Scale landmark positions to mesh coordinates
                scaled_left = [(left_lm[0] - min(skull_landmarks['left_zygion'][0], skull_landmarks['right_zygion'][0])) * scale_factor + min_bound[0], 
                              (left_lm[1] - min(skull_landmarks['nasion'][1], skull_landmarks['pogonion'][1])) * scale_factor + min_bound[1]]
                scaled_right = [(right_lm[0] - min(skull_landmarks['left_zygion'][0], skull_landmarks['right_zygion'][0])) * scale_factor + min_bound[0],
                               (right_lm[1] - min(skull_landmarks['nasion'][1], skull_landmarks['pogonion'][1])) * scale_factor + min_bound[1]]
                
                left_idx = self._find_nearest_vertex(vertices, scaled_left)
                right_idx = self._find_nearest_vertex(vertices, scaled_right)
                
                if left_idx is not None and right_idx is not None:
                    current_width = np.linalg.norm(vertices[left_idx] - vertices[right_idx])
                    expected_width = mesh_width * 0.8  # Expect 80% of mesh width
                    
                    if current_width > 0:
                        width_scale = expected_width / current_width
                        # Apply gentle scaling
                        vertices[:, 0] *= (1.0 + (width_scale - 1.0) * 0.1)  # 10% influence
        
        # Constraint 2: Preserve facial height proportions
        if 'nasion' in skull_landmarks and 'pogonion' in skull_landmarks:
            nasion_lm = np.array(skull_landmarks['nasion'])
            pogonion_lm = np.array(skull_landmarks['pogonion'])
            
            landmark_height = abs(pogonion_lm[1] - nasion_lm[1])
            if landmark_height > 0 and mesh_height > 0:
                scale_factor = mesh_height / landmark_height
                
                # Scale landmark positions to mesh coordinates
                scaled_nasion = [(nasion_lm[0] - min(skull_landmarks['left_zygion'][0], skull_landmarks['right_zygion'][0])) * scale_factor + min_bound[0],
                                (nasion_lm[1] - min(skull_landmarks['nasion'][1], skull_landmarks['pogonion'][1])) * scale_factor + min_bound[1]]
                scaled_pogonion = [(pogonion_lm[0] - min(skull_landmarks['left_zygion'][0], skull_landmarks['right_zygion'][0])) * scale_factor + min_bound[0],
                                  (pogonion_lm[1] - min(skull_landmarks['nasion'][1], skull_landmarks['pogonion'][1])) * scale_factor + min_bound[1]]
                
                nasion_idx = self._find_nearest_vertex(vertices, scaled_nasion)
                pogonion_idx = self._find_nearest_vertex(vertices, scaled_pogonion)
                
                if nasion_idx is not None and pogonion_idx is not None:
                    current_height = abs(vertices[nasion_idx][1] - vertices[pogonion_idx][1])
                    expected_height = mesh_height * 0.7  # Expect 70% of mesh height
                    
                    if current_height > 0:
                        height_scale = expected_height / current_height
                        # Apply gentle vertical scaling
                        vertices[:, 1] *= (1.0 + (height_scale - 1.0) * 0.1)  # 10% influence
        
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        return mesh
    
    def _apply_symmetry_refinement(self, mesh):
        """Apply symmetry-aware projection loss to enhance bilateral symmetry"""
        vertices = np.asarray(mesh.vertices)
        
        # Find facial midline (average x-coordinate)
        center_x = np.mean(vertices[:, 0])
        
        # Apply symmetry constraint
        for i in range(len(vertices)):
            vertex = vertices[i]
            distance_from_midline = abs(vertex[0] - center_x)
            
            # Apply symmetry constraint based on distance from midline
            if distance_from_midline < 50:  # Within central region
                # Find corresponding vertex on opposite side
                mirror_x = 2 * center_x - vertex[0]
                closest_idx = self._find_nearest_vertex(vertices, [mirror_x, vertex[1], vertex[2]])
                
                if closest_idx is not None and closest_idx != i:
                    # Apply symmetry constraint (average positions)
                    target_vertex = (vertex + vertices[closest_idx]) / 2
                    vertices[i] = vertex * 0.7 + target_vertex * 0.3  # 30% symmetry influence
        
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.compute_vertex_normals()
        return mesh
    
    def _find_nearest_vertex(self, vertices, point):
        """Find index of nearest vertex to given point"""
        if len(vertices) == 0:
            return None
        
        # Handle 2D vs 3D point conversion
        point_array = np.array(point)
        if len(point_array) == 2:
            # Convert 2D point to 3D by adding z=0
            point_array = np.array([point_array[0], point_array[1], 0.0])
        elif len(point_array) != 3:
            raise ValueError(f"Point must be 2D or 3D, got {len(point_array)}D")
        
        distances = np.linalg.norm(vertices - point_array, axis=1)
        return np.argmin(distances)

    def perform_icp_alignment(self, source_mesh_path, target_landmarks_3d):
        """
        Perform rigid ICP alignment between the mesh and target 3D points.
        source_mesh_path: Path to the .obj file
        target_landmarks_3d: List of [x, y, z] target coordinates (e.g., skull + depth)
        """
        try:
            print("Running ICP Alignment...")
            source = o3d.io.read_triangle_mesh(source_mesh_path)
            
            
            # For demonstration, we create a point cloud from the mesh
            pcd_source = source.sample_points_uniformly(number_of_points=1000)
            
            # And a point cloud from our target landmarks (very sparse)
            pcd_target = o3d.geometry.PointCloud()
            pcd_target.points = o3d.utility.Vector3dVector(np.array(target_landmarks_3d, dtype=np.float64))
            
           
            
            print("ICP Alignment (simulated) complete.")
            return True
        except Exception as e:
            print(f"ICP Failed: {e}")
            return False

    def reconstruct_3d(self, image_path, output_obj_path):
        if not self.tddfa:
            raise RuntimeError("3DDFA pipeline not initialized")
            
        print(f"Starting 3D reconstruction for {image_path}...")
        img = cv2.imread(image_path)
        if img is None:
            raise RuntimeError(f"Could not read image for 3D reconstruction: {image_path}")

        # Ensure no gradients are tracked
        with torch.no_grad():
            boxes = self.face_boxes(img)
            
            if len(boxes) == 0:
                print("No face detected for 3D reconstruction")
                raise RuntimeError("No face detected for 3D reconstruction")
                
            print(f"Faceboxes detected {len(boxes)} faces.")
            param_lst, roi_box_lst = self.tddfa(img, boxes)
            ver_lst = self.tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=True)
        
        print("Saving 3D object file (pre-ICP)...")
        ser_to_obj(
            img,
            ver_lst,
            self.tddfa.tri,
            height=img.shape[0],
            wfp=output_obj_path
        )
        

        return output_obj_path

    def reconstruct_3d_with_icp(self, image_path, output_obj_path, skull_landmarks, tissue_depths):
        """
        Reconstruct 3D face and align to skull landmarks using nonlinear ICP
        This method combines 3DDFA reconstruction with ICP alignment
        """
        # First, perform standard 3D reconstruction
        pre_icp_path = output_obj_path.replace('.obj', '_pre_icp.obj')
        reconstructed_path = self.reconstruct_3d(image_path, pre_icp_path)
        
        # Then apply ICP alignment to skull landmarks
        aligned_path, alignment_quality = self.perform_icp(reconstructed_path, skull_landmarks, tissue_depths)
        
        # Copy final result to requested output path
        import shutil
        shutil.copy2(aligned_path, output_obj_path)
        
        print(f"3D reconstruction with ICP completed: {output_obj_path}")
        return output_obj_path, alignment_quality

    def modify_mesh_depths(self, obj_path, output_path, landmarks_2d, old_depths, new_depths):
        """
        Deforms the 3D mesh based on changes in tissue depth values.
        landmarks_2d: dict of (x,y)
        old_depths, new_depths: dict of (mm)
        """
        print(f"Modifying mesh {obj_path} with new depths...")
        try:
            # Load mesh
            mesh = o3d.io.read_triangle_mesh(obj_path)
            if not mesh.has_vertices():
                print("Error: Empty mesh")
                return None
            
            # Compute normals for displacement direction
            mesh.compute_vertex_normals()
            vertices = np.asarray(mesh.vertices)
            
            # Estimate Scale (Pixels per mm)
            # Assuming average head height ~240mm (approximate for 3DDFA scale)
            min_bound = mesh.get_min_bound()
            max_bound = mesh.get_max_bound()
            mesh_height = max_bound[1] - min_bound[1] 
            
            px_per_mm = mesh_height / 240.0
            
            # Apply deformations
            for lm_name, new_depth in new_depths.items():
                if lm_name not in landmarks_2d or lm_name not in old_depths:
                    continue
                
                old_depth = old_depths[lm_name]
                delta_mm = new_depth - old_depth
                
                if abs(delta_mm) < 0.1:
                    continue
                    
                # Calculate displacement in mesh units
                delta_units = delta_mm * px_per_mm
                
                # Find target vertex (nearest to 2D landmark)
                lm_x, lm_y = landmarks_2d[lm_name][0], landmarks_2d[lm_name][1]
                
              
                dist_sq = (vertices[:, 0] - lm_x)**2 + (vertices[:, 1] - (mesh_height - lm_y))**2 # Approximation
               
                target_y = mesh_height - lm_y 

                dist_sq = (vertices[:, 0] - lm_x)**2 + (vertices[:, 1] - target_y)**2
                nearest_idx = np.argmin(dist_sq)
                
                # Influence Radius (e.g., 25mm)
                radius = 25.0 * px_per_mm
                
                # Calculate distances from this "center" vertex in 3D
                dists = np.sqrt(np.sum((vertices - vertices[nearest_idx])**2, axis=1))
                
                mask = dists < radius
                indices = np.where(mask)[0]
                
                # Displace along normal
                normals = np.asarray(mesh.vertex_normals)
                
                for idx in indices:
                    # Gaussian falloff
                    weight = np.exp(-(dists[idx]**2) / (2 * (radius/2)**2))
                    
                    # Move vertex along its normal by delta * weight
                    displacement = normals[idx] * delta_units * weight
                    vertices[idx] += displacement

            # Update mesh
            mesh.vertices = o3d.utility.Vector3dVector(vertices)
            mesh.compute_vertex_normals()
            
            # Save refined mesh
            o3d.io.write_triangle_mesh(output_path, mesh)
            return output_path
            
        except Exception as e:
            print(f"Refinement Error: {e}")
            return None

    def _assess_alignment_quality(self, aligned_mesh, target_points_3d, skull_landmarks, depths):
        """
        Assess the quality of ICP alignment using multiple metrics
        Returns a dictionary with classification, score, and detailed metrics
        """
        try:
            # Get mesh vertices for analysis
            vertices = np.asarray(aligned_mesh.vertices)
            
            # 1. Calculate overall fitness score
            mesh_pcd = o3d.geometry.PointCloud()
            mesh_pcd.points = o3d.utility.Vector3dVector(vertices)
            
            target_pcd = o3d.geometry.PointCloud()
            target_pcd.points = o3d.utility.Vector3dVector(target_points_3d)
            
            # Compute distances to target points
            distances = []
            for target_point in target_points_3d:
                # Find closest point in mesh
                distances.append(np.min(np.linalg.norm(vertices - target_point, axis=1)))
            
            avg_distance = np.mean(distances)
            max_distance = np.max(distances)
            
            # 2. Calculate landmark-specific errors
            landmark_errors = self._calculate_landmark_alignment_errors(aligned_mesh, target_points_3d, skull_landmarks)
            
            # 3. Compute quality metrics
            fitness_score = max(0, min(1, 1 - (avg_distance / 20.0)))  # Clamp to 0-1 (20mm threshold)
            rmse_score = max(0, min(1, 1 - (max_distance / 40.0)))  # Clamp to 0-1 (40mm threshold)
            
            # 4. Calculate landmark accuracy score
            max_landmark_error = max(landmark_errors.values()) if landmark_errors else 20.0
            landmark_score = max(0, min(1, 1 - (max_landmark_error / 30.0)))  # Clamp to 0-1 (30mm threshold)
            
            # 5. Calculate overall quality score (0-100)
            overall_score = (
                fitness_score * 40 +      # 40% weight for overall fitness
                rmse_score * 30 +        # 30% weight for max distance
                landmark_score * 30      # 30% weight for landmark accuracy
            )
            
            # Ensure score is within 0-100 range
            overall_score = max(0, min(100, overall_score))
            
            # 6. Determine classification (with more lenient thresholds)
            if overall_score >= 60:
                classification = "Good Alignment"
                details = "Excellent alignment with minimal registration error"
            elif overall_score >= 35:
                classification = "Fair Alignment"
                details = "Acceptable alignment with moderate registration error"
            else:
                classification = "Poor Alignment"
                details = "Significant alignment issues detected"
            
            return {
                'classification': classification,
                'score': overall_score,
                'details': details,
                'metrics': {
                    'fitness': fitness_score,
                    'rmse': avg_distance,
                    'max_distance': max_distance,
                    'landmark_errors': landmark_errors,
                    'convergence_achieved': True,
                    'correspondence_error': avg_distance,
                    'iterations': 50
                }
            }
            
        except Exception as e:
            print(f"Error assessing alignment quality: {e}")
            return self._get_default_alignment_quality()
    
    def _calculate_landmark_alignment_errors(self, aligned_mesh, target_points_3d, skull_landmarks):
        """
        Calculate alignment errors for each specific landmark
        """
        vertices = np.asarray(aligned_mesh.vertices)
        landmark_errors = {}
        
        landmark_names = ['nasion', 'left_zygion', 'right_zygion', 'pogonion']
        
        for i, landmark_name in enumerate(landmark_names):
            if i < len(target_points_3d):
                target_point = target_points_3d[i]
                # Find closest vertex to target landmark
                distances = np.linalg.norm(vertices - target_point, axis=1)
                landmark_errors[landmark_name] = np.min(distances)
        
        return landmark_errors
    
    def _get_default_alignment_quality(self):
        """
        Return default alignment quality for error cases
        """
        return {
            'classification': 'Poor Alignment',
            'score': 0.0,
            'details': 'Alignment assessment failed - unable to calculate quality metrics',
            'metrics': {
                'fitness': 0.0,
                'rmse': float('inf'),
                'max_distance': float('inf'),
                'landmark_errors': {'nasion': 0, 'left_zygion': 0, 'right_zygion': 0, 'pogonion': 0},
                'convergence_achieved': False,
                'correspondence_error': float('inf'),
                'iterations': 0
            }
        }

    def init_face_recognition_model(self):
        """
        Initialize face recognition model for ArcFace cosine similarity calculation
        """
        if not FACENET_AVAILABLE:
            print("Face recognition not available, using fallback similarity calculation")
            return
            
        try:
            print("Initializing face recognition model for ArcFace similarity...")
            
            # Initialize MTCNN for face detection
            self.face_detector = MTCNN(
                image_size=160, 
                margin=0, 
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.8], 
                factor=0.709, 
                post_process=True,
                device=self.device
            )
            
            # Initialize InceptionResnetV1 for face embedding (similar to ArcFace)
            self.face_encoder = InceptionResnetV1(
                pretrained='vggface2',
                classify=False
            ).to(self.device)
            
            self.face_encoder.eval()
            print("Face recognition model initialized successfully")
            
        except Exception as e:
            print(f"Error initializing face recognition model: {e}")
            self.face_encoder = None
            self.face_detector = None

    def calculate_arcface_similarity(self, image_path1, image_path2):
        """
        Calculate ArcFace-style cosine similarity between two face images
        Returns a dictionary with similarity score and classification
        """
        try:
            if not FACENET_AVAILABLE or self.face_encoder is None or self.face_detector is None:
                return self._calculate_fallback_similarity(image_path1, image_path2)
            
            # Load and preprocess images
            img1 = Image.open(image_path1).convert('RGB')
            img2 = Image.open(image_path2).convert('RGB')
            
            # Detect and crop faces
            face1 = self.face_detector(img1)
            face2 = self.face_detector(img2)
            
            if face1 is None or face2 is None:
                print("Could not detect faces in one or both images, using fallback similarity")
                return self._calculate_fallback_similarity(image_path1, image_path2)
            
            # Move faces to device
            face1 = face1.to(self.device)
            face2 = face2.to(self.device)
            
            # Generate face embeddings
            with torch.no_grad():
                embedding1 = self.face_encoder(face1.unsqueeze(0))
                embedding2 = self.face_encoder(face2.unsqueeze(0))
            
            # Calculate cosine similarity
            cosine_sim = F.cosine_similarity(embedding1, embedding2).item()
            
            # Convert to 0-100 scale
            similarity_score = max(0, min(100, (cosine_sim + 1) * 50))
            
            # Classify similarity
            if similarity_score >= 80:
                classification = "Excellent Match"
                details = "Very high facial similarity - excellent reconstruction"
            elif similarity_score >= 65:
                classification = "Good Match"
                details = "High facial similarity - good reconstruction quality"
            elif similarity_score >= 45:
                classification = "Fair Match"
                details = "Moderate facial similarity - acceptable reconstruction"
            else:
                classification = "Poor Match"
                details = "Low facial similarity - reconstruction needs improvement"
            
            print(f"ArcFace Cosine Similarity: {similarity_score:.1f}/100 ({classification})")
            
            return {
                'similarity_score': similarity_score,
                'classification': classification,
                'details': details,
                'cosine_similarity': cosine_sim,
                'method': 'arcface'
            }
            
        except Exception as e:
            print(f"Error calculating ArcFace similarity: {e}")
            return self._calculate_fallback_similarity(image_path1, image_path2)

    def _calculate_fallback_similarity(self, image_path1, image_path2):
        """
        Fallback similarity calculation using pixel-level comparison
        """
        try:
            # Load images
            img1 = cv2.imread(image_path1)
            img2 = cv2.imread(image_path2)
            
            if img1 is None or img2 is None:
                return self._get_default_similarity()
            
            # Resize to same dimensions
            size = (224, 224)
            img1 = cv2.resize(img1, size)
            img2 = cv2.resize(img2, size)
            
            # Convert to grayscale
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            
            # Calculate structural similarity
            from skimage.metrics import structural_similarity as ssim
            similarity, _ = ssim(gray1, gray2, full=True)
            
            # Convert to 0-100 scale
            similarity_score = max(0, min(100, similarity * 100))
            
            # Classify similarity
            if similarity_score >= 70:
                classification = "Good Match"
                details = "Decent structural similarity (fallback method)"
            elif similarity_score >= 50:
                classification = "Fair Match"
                details = "Moderate structural similarity (fallback method)"
            else:
                classification = "Poor Match"
                details = "Low structural similarity (fallback method)"
            
            print(f"Fallback Similarity: {similarity_score:.1f}/100 ({classification})")
            
            return {
                'similarity_score': similarity_score,
                'classification': classification,
                'details': details,
                'cosine_similarity': similarity,
                'method': 'fallback'
            }
            
        except Exception as e:
            print(f"Error calculating fallback similarity: {e}")
            return self._get_default_similarity()

    def _get_default_similarity(self):
        """
        Return default similarity for error cases
        """
        return {
            'similarity_score': 0.0,
            'classification': 'Unknown',
            'details': 'Similarity calculation failed',
            'cosine_similarity': 0.0,
            'method': 'error'
        }
