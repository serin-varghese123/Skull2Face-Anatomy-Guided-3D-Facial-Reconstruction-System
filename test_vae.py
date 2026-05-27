#!/usr/bin/env python3
"""
Demo script to test VAE-based tissue depth modeling
"""

import torch
from processing import SkullReconstructor, TissueDepthVAE, DEPTH_RANGES

def demo_vae_vs_traditional():
    """Compare VAE-based vs traditional tissue depth sampling"""
    
    print("=" * 60)
    print("VAE-based Tissue Depth Modeling Demo")
    print("=" * 60)
    
    # Initialize reconstructor with VAE enabled
    print("\n1. Initializing SkullReconstructor with VAE...")
    reconstructor = SkullReconstructor(use_vae=True)
    
    # Sample demographics and landmarks
    demographics = {
        'age': 45,
        'sex': 0,  # Male
        'ancestry': 1  # Caucasian
    }
    
    landmarks_2d = {
        'nasion': [256, 200],
        'left_zygion': [150, 300],
        'right_zygion': [350, 300],
        'pogonion': [256, 400]
    }
    
    print(f"\n2. Test Demographics: {demographics}")
    print(f"   Landmark Positions: {landmarks_2d}")
    
    # Test VAE-based sampling
    print("\n3. VAE-based Tissue Depth Sampling:")
    if reconstructor.use_vae and reconstructor.tissue_vae:
        vae_depths = reconstructor.sample_tissue_depths(
            seed=42, 
            demographics=demographics, 
            landmarks_2d=landmarks_2d
        )
        print(f"   VAE Depths: {vae_depths}")
    else:
        print("   VAE not available, skipping...")
    
    # Test traditional sampling
    print("\n4. Traditional Random Sampling:")
    traditional_depths = reconstructor.sample_tissue_depths(seed=42)
    print(f"   Traditional Depths: {traditional_depths}")
    
    # Test with different demographics
    print("\n5. Testing Different Demographics:")
    
    test_cases = [
        {'age': 25, 'sex': 1, 'ancestry': 0},  # Young Asian Female
        {'age': 65, 'sex': 0, 'ancestry': 2},  # Older African Male
        {'age': 35, 'sex': 1, 'ancestry': 1},  # Middle-aged Caucasian Female
    ]
    
    for i, demo in enumerate(test_cases, 1):
        print(f"\n   Case {i}: Age={demo['age']}, Sex={'Female' if demo['sex']==1 else 'Male'}, Ancestry={['Asian', 'Caucasian', 'African'][demo['ancestry']]}")
        
        if reconstructor.use_vae and reconstructor.tissue_vae:
            vae_depths = reconstructor.sample_tissue_depths(
                seed=42+i,
                demographics=demo,
                landmarks_2d=landmarks_2d
            )
            print(f"   VAE Depths: {vae_depths}")
        else:
            print("   VAE not available")

def demo_vae_model_directly():
    """Test the VAE model directly"""
    
    print("\n" + "=" * 60)
    print("Direct VAE Model Testing")
    print("=" * 60)
    
    # Create VAE instance
    vae = TissueDepthVAE()
    
    # Test data
    demographics = {'age': 35, 'sex': 0, 'ancestry': 1}
    landmarks_2d = {
        'nasion': [256, 200],
        'left_zygion': [150, 300],
        'right_zygion': [350, 300],
        'pogonion': [256, 400]
    }
    
    print(f"\nInput Demographics: {demographics}")
    print(f"Input Landmarks: {landmarks_2d}")
    
    # Test VAE sampling
    depths, mu, logvar = vae.sample_tissue_depths(demographics, landmarks_2d, seed=42)
    
    print(f"\nGenerated Depths: {depths}")
    print(f"Latent Mean: {mu.tolist()}")
    print(f"Latent LogVar: {logvar.tolist()}")
    
    # Test multiple samples to see variation
    print(f"\nTesting Multiple Samples (same input, different seeds):")
    for seed in range(5):
        depths, _, _ = vae.sample_tissue_depths(demographics, landmarks_2d, seed=seed)
        print(f"Seed {seed}: {depths}")

def check_vae_training():
    """Check if VAE training is needed"""
    
    print("\n" + "=" * 60)
    print("VAE Training Status")
    print("=" * 60)
    
    import os
    
    if os.path.exists('tissue_depth_vae.pth'):
        print("✅ Trained VAE model found: 'tissue_depth_vae.pth'")
        print("   The VAE should provide demographic-aware tissue depth sampling")
    else:
        print("❌ No trained VAE model found")
        print("   Run 'python train_vae.py' to train the VAE model")
        print("   Without training, the VAE will use random weights")
    
    print("\nTo train the VAE model:")
    print("   python train_vae.py")

if __name__ == "__main__":
    # Check VAE training status
    check_vae_training()
    
    # Demo VAE functionality
    demo_vae_vs_traditional()
    
    # Direct VAE testing
    demo_vae_model_directly()
    
    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)
