#!/usr/bin/env python3
"""
Test script for Nonlinear ICP Implementation
"""

import numpy as np
import open3d as o3d
from processing import SkullReconstructor

def test_icp_implementation():
    """Test the ICP implementation with sample data"""
    
    print("=" * 60)
    print("Nonlinear ICP Implementation Test")
    print("=" * 60)
    
    # Initialize reconstructor
    print("\n1. Initializing SkullReconstructor...")
    reconstructor = SkullReconstructor()
    
    # Sample skull landmarks (2D coordinates)
    skull_landmarks = {
        'nasion': [256, 200],
        'left_zygion': [150, 300],
        'right_zygion': [350, 300],
        'pogonion': [256, 400]
    }
    
    # Sample tissue depths (from VAE)
    tissue_depths = {
        'nasion': 5.5,
        'left_zygion': 7.5,
        'right_zygion': 7.5,
        'pogonion': 10.0
    }
    
    print(f"   Skull Landmarks: {skull_landmarks}")
    print(f"   Tissue Depths: {tissue_depths}")
    
    # Test 1: Landmark to 3D conversion
    print("\n2. Testing landmark to 3D conversion...")
    target_points_3d = reconstructor._convert_landmarks_to_3d(skull_landmarks, tissue_depths)
    print(f"   3D Target Points: {target_points_3d}")
    
    # Verify 3D conversion
    expected_points = [
        [256.0, 200.0, 5.5],   # nasion
        [150.0, 300.0, 7.5],   # left_zygion  
        [350.0, 300.0, 7.5],   # right_zygion
        [256.0, 400.0, 10.0]   # pogonion
    ]
    
    if np.allclose(target_points_3d, expected_points, atol=0.1):
        print("   ✅ Landmark conversion: PASSED")
    else:
        print("   ❌ Landmark conversion: FAILED")
        print(f"   Expected: {expected_points}")
        print(f"   Got: {target_points_3d}")
    
    # Test 2: Create sample mesh for ICP testing
    print("\n3. Creating sample mesh for ICP testing...")
    try:
        # Create a simple test mesh
        vertices = np.array([
            [200, 150, 0],   # Top left
            [350, 150, 0],   # Top right
            [200, 450, 0],   # Bottom left
            [350, 450, 0],   # Bottom right
            [275, 300, 20],  # Center (raised)
        ], dtype=np.float64)
        
        faces = np.array([
            [0, 1, 4],  # Top triangle
            [1, 3, 4],  # Right triangle
            [3, 2, 4],  # Bottom triangle
            [2, 0, 4],  # Left triangle
        ], dtype=np.int32)
        
        # Create Open3D mesh
        test_mesh = o3d.geometry.TriangleMesh()
        test_mesh.vertices = o3d.utility.Vector3dVector(vertices)
        test_mesh.triangles = o3d.utility.Vector3iVector(faces)
        test_mesh.compute_vertex_normals()
        
        # Save test mesh
        test_mesh_path = "test_mesh.obj"
        o3d.io.write_triangle_mesh(test_mesh_path, test_mesh)
        print(f"   ✅ Test mesh created: {test_mesh_path}")
        
        # Test 3: ICP alignment
        print("\n4. Testing ICP alignment...")
        aligned_path = reconstructor.perform_icp(test_mesh_path, skull_landmarks, tissue_depths)
        
        if aligned_path != test_mesh_path and "_aligned.obj" in aligned_path:
            print(f"   ✅ ICP alignment: PASSED")
            print(f"   Aligned mesh saved: {aligned_path}")
            
            # Verify aligned mesh exists
            aligned_mesh = o3d.io.read_triangle_mesh(aligned_path)
            if aligned_mesh.has_vertices():
                print(f"   ✅ Aligned mesh loaded: {len(aligned_mesh.vertices)} vertices")
            else:
                print(f"   ❌ Aligned mesh empty")
        else:
            print(f"   ❌ ICP alignment: FAILED")
            print(f"   Expected new aligned file, got: {aligned_path}")
        
        # Test 4: Compare original vs aligned
        print("\n5. Comparing original vs aligned mesh...")
        original_mesh = o3d.io.read_triangle_mesh(test_mesh_path)
        aligned_mesh = o3d.io.read_triangle_mesh(aligned_path)
        
        original_center = original_mesh.get_center()
        aligned_center = aligned_mesh.get_center()
        
        print(f"   Original center: {original_center}")
        print(f"   Aligned center: {aligned_center}")
        
        # Check if alignment occurred (centers should be different)
        center_distance = np.linalg.norm(original_center - aligned_center)
        if center_distance > 1.0:  # Significant movement
            print(f"   ✅ Mesh alignment occurred: {center_distance:.2f} units")
        else:
            print(f"   ⚠️  Minimal alignment: {center_distance:.2f} units")
        
    except Exception as e:
        print(f"   ❌ Mesh creation/ICP test failed: {e}")
    
    print("\n" + "=" * 60)
    print("ICP Implementation Test Completed!")
    print("=" * 60)

def test_geometry_constraints():
    """Test geometry-aware constraints"""
    
    print("\n" + "=" * 60)
    print("Geometry Constraints Test")
    print("=" * 60)
    
    reconstructor = SkullReconstructor()
    
    # Create test mesh with known dimensions
    vertices = np.array([
        [0, 0, 0],      # Origin
        [100, 0, 0],    # 100 units right
        [0, 150, 0],    # 150 units up
        [100, 150, 0],  # Top right corner
    ], dtype=np.float64)
    
    faces = np.array([
        [0, 1, 2],
        [1, 3, 2],
    ], dtype=np.int32)
    
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    
    # Test geometry constraints
    skull_landmarks = {
        'left_zygion': [0, 75],    # Left side
        'right_zygion': [100, 75],  # Right side
        'nasion': [50, 150],        # Top
        'pogonion': [50, 0]         # Bottom
    }
    
    print(f"   Original vertices: {vertices}")
    
    # Apply constraints
    constrained_mesh = reconstructor._apply_geometry_constraints(mesh, skull_landmarks)
    constrained_vertices = np.asarray(constrained_mesh.vertices)
    
    print(f"   Constrained vertices: {constrained_vertices}")
    
    # Check if constraints were applied
    width_change = abs(constrained_vertices[1][0] - constrained_vertices[0][0]) - 100
    height_change = abs(constrained_vertices[2][1] - constrained_vertices[0][1]) - 150
    
    print(f"   Width change: {width_change:.2f}")
    print(f"   Height change: {height_change:.2f}")
    
    if abs(width_change) > 0.1 or abs(height_change) > 0.1:
        print("   ✅ Geometry constraints applied")
    else:
        print("   ⚠️  Minimal constraint effect")

if __name__ == "__main__":
    # Run ICP tests
    test_icp_implementation()
    
    # Run geometry constraint tests
    test_geometry_constraints()
    
    print("\n🎯 All tests completed!")
