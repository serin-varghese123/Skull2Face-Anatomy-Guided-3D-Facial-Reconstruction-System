#!/usr/bin/env python3
"""
Test script for ControlNet Age Prediction Implementation
"""

import numpy as np
import open3d as o3d
from PIL import Image
from processing import SkullReconstructor

def test_controlnet_age_prediction():
    """Test the ControlNet-based age prediction implementation"""
    
    print("=" * 60)
    print("ControlNet Age Prediction Test")
    print("=" * 60)
    
    # Initialize reconstructor
    print("\n1. Initializing SkullReconstructor with ControlNet...")
    reconstructor = SkullReconstructor()
    
    # Check if ControlNet age model is initialized
    if hasattr(reconstructor, 'age_controlnet') and reconstructor.age_controlnet:
        print("   ✅ ControlNet age model initialized")
    else:
        print("   ⚠️  ControlNet age model not available, will use fallback")
    
    # Create sample 3D mesh for testing
    print("\n2. Creating sample 3D mesh...")
    try:
        # Create a simple face-like mesh
        vertices = np.array([
            [0, 100, 50],      # Top of head
            [-50, 50, 30],    # Left temple
            [50, 50, 30],     # Right temple
            [-60, 0, 10],     # Left cheek
            [60, 0, 10],      # Right cheek
            [-30, -50, 0],    # Left jaw
            [30, -50, 0],     # Right jaw
            [0, -80, -10],    # Chin
        ], dtype=np.float64)
        
        faces = np.array([
            [0, 1, 2],   # Top triangle
            [1, 3, 4],   # Upper face
            [2, 4, 5],   # Right face
            [1, 5, 6],   # Left face
            [4, 6, 7],   # Lower face
        ], dtype=np.int32)
        
        # Create Open3D mesh
        test_mesh = o3d.geometry.TriangleMesh()
        test_mesh.vertices = o3d.utility.Vector3dVector(vertices)
        test_mesh.triangles = o3d.utility.Vector3iVector(faces)
        test_mesh.compute_vertex_normals()
        
        # Save test mesh
        test_mesh_path = "test_age_mesh.obj"
        o3d.io.write_triangle_mesh(test_mesh_path, test_mesh)
        print(f"   ✅ Test mesh created: {test_mesh_path}")
        
    except Exception as e:
        print(f"   ❌ Mesh creation failed: {e}")
        return
    
    # Create sample 2D image for testing
    print("\n3. Creating sample 2D face image...")
    try:
        # Create a simple face-like image
        image_size = (512, 512)
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        
        # Draw basic face features
        center_x, center_y = 256, 256
        
        # Face outline
        for i in range(512):
            for j in range(512):
                dist = np.sqrt((i - center_x)**2 + (j - center_y)**2)
                if 150 < dist < 200:
                    image[j, i] = [150, 100, 50]  # Brown face outline
        
        # Eyes
        image[center_y-30, center_x-40] = [0, 0, 0]  # Left eye
        image[center_y-30, center_x+40] = [0, 0, 0]  # Right eye
        
        # Mouth
        for i in range(center_x-20, center_x+20):
            image[center_y+40, i] = [100, 50, 50]  # Mouth
        
        # Convert to PIL Image
        test_image = Image.fromarray(image)
        test_image_path = "test_age_face.png"
        test_image.save(test_image_path)
        print(f"   ✅ Test image created: {test_image_path}")
        
    except Exception as e:
        print(f"   ❌ Image creation failed: {e}")
        return
    
    # Test ControlNet age prediction
    print("\n4. Testing ControlNet age prediction...")
    try:
        # Test with 3D mesh input (ControlNet method)
        if hasattr(reconstructor, 'age_controlnet') and reconstructor.age_controlnet:
            age_controlnet = reconstructor.analyze_age(test_image_path, test_mesh_path)
            print(f"   ControlNet age prediction: {age_controlnet} years")
        else:
            print("   ⚠️  ControlNet not available, skipping ControlNet test")
            age_controlnet = None
        
        # Test fallback method (DeepFace)
        age_fallback = reconstructor.analyze_age(test_image_path)
        print(f"   Fallback age prediction: {age_fallback} years")
        
        # Compare results
        if age_controlnet:
            print(f"   Age difference: {abs(age_controlnet - age_fallback)} years")
        
        print("   ✅ Age prediction tests completed")
        
    except Exception as e:
        print(f"   ❌ Age prediction test failed: {e}")
    
    # Test 3D to 2D projection
    print("\n5. Testing 3D to 2D projection...")
    try:
        projections = reconstructor._extract_2d_projections_from_3d(test_mesh)
        print(f"   Generated {len(projections)} projections:")
        
        for view_name, projection_image in projections.items():
            print(f"   - {view_name}: {projection_image.size}")
        
        print("   ✅ 3D to 2D projection test passed")
        
    except Exception as e:
        print(f"   ❌ 3D to 2D projection test failed: {e}")
    
    # Test ControlNet conditioning
    print("\n6. Testing ControlNet conditioning...")
    try:
        sample_image = Image.new('RGB', (512, 512), color=(128, 128, 128))
        
        for view_name in ['frontal', 'profile_left', 'profile_right', 'three_quarter']:
            age_score = reconstructor._analyze_age_with_controlnet_conditioning(sample_image, view_name)
            print(f"   {view_name} view age score: {age_score}")
        
        print("   ✅ ControlNet conditioning test passed")
        
    except Exception as e:
        print(f"   ❌ ControlNet conditioning test failed: {e}")
    
    print("\n" + "=" * 60)
    print("ControlNet Age Prediction Test Completed!")
    print("=" * 60)

def test_age_feature_extraction():
    """Test the age feature extraction methods"""
    
    print("\n" + "=" * 60)
    print("Age Feature Extraction Test")
    print("=" * 60)
    
    reconstructor = SkullReconstructor()
    
    # Test contour extraction
    print("\n1. Testing contour feature extraction...")
    try:
        # Create test image with clear contours
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        # Add a circle
        center = 256, 256
        for i in range(512):
            for j in range(512):
                if abs(i - center[0]) < 100 and abs(j - center[1]) < 100:
                    image[j, i] = [200, 150, 100]
        
        contour_score = reconstructor._extract_contour_features(image)
        print(f"   Contour score: {contour_score:.4f}")
        print("   ✅ Contour extraction test passed")
        
    except Exception as e:
        print(f"   ❌ Contour extraction test failed: {e}")
    
    # Test structure extraction
    print("\n2. Testing structure feature extraction...")
    try:
        structure_score = reconstructor._extract_structure_features(image, 'frontal')
        print(f"   Structure score: {structure_score:.4f}")
        print("   ✅ Structure extraction test passed")
        
    except Exception as e:
        print(f"   ❌ Structure extraction test failed: {e}")

if __name__ == "__main__":
    # Run ControlNet age prediction tests
    test_controlnet_age_prediction()
    
    # Run feature extraction tests
    test_age_feature_extraction()
    
    print("\n🎯 All ControlNet age prediction tests completed!")
