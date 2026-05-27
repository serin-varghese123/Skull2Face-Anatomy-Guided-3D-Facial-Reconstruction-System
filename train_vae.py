#!/usr/bin/env python3
"""
Training script for TissueDepthVAE
This script creates training data based on anthropometric references and trains the VAE model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import os
from processing import TissueDepthVAE, DEPTH_RANGES

class TissueDepthDataset(Dataset):
    def __init__(self, num_samples=1000):
        self.num_samples = num_samples
        self.data = self._generate_training_data()
    
    def _get_anatomical_landmarks(self, demographics):
        """
        Generate anatomically accurate landmark positions based on demographics
        References: Farkas et al. (1994), Rhine & Moore (1990)
        """
        age = demographics['age']
        sex = demographics['sex']  # 0=male, 1=female
        ancestry = demographics['ancestry']  # 0=asian, 1=caucasian, 2=african
        
        # Base measurements in millimeters (adult averages)
        base_measurements = {
            'caucasian': {'bizygomatic': 140, 'facial_height': 120, 'nasal_height': 120},
            'asian': {'bizygomatic': 142, 'facial_height': 118, 'nasal_height': 118},
            'african': {'bizygomatic': 138, 'facial_height': 122, 'nasal_height': 122}
        }
        
        # Sex differences (males typically larger)
        sex_factor = 1.0 if sex == 0 else 0.95  # 5% smaller for females
        
        # Age factor (growth until ~18, then minimal change)
        if age < 18:
            age_factor = 0.7 + (age / 18) * 0.3  # 70% at birth to 100% at 18
        else:
            age_factor = 1.0 + (age - 18) * 0.001  # Minimal change after 18
        
        # Get ancestry-specific measurements
        base = base_measurements[['asian', 'caucasian', 'african'][ancestry]]
        
        # Apply demographic factors
        bizygomatic = base['bizygomatic'] * sex_factor * age_factor
        facial_height = base['facial_height'] * sex_factor * age_factor
        nasal_height = base['nasal_height'] * sex_factor * age_factor
        
        # Generate landmarks with anatomical constraints
        landmarks = {}
        
        # Nasion (bridge of nose) - midline, upper face
        landmarks['nasion'] = [
            np.random.normal(0, 2),  # Small x variation (midline)
            np.random.normal(nasal_height, 3)  # Y position with variation
        ]
        
        # Left zygion (left cheekbone) - left side
        landmarks['left_zygion'] = [
            np.random.normal(-bizygomatic/2, 4),  # Left of midline
            np.random.normal(facial_height * 0.7, 3)  # Upper-mid face
        ]
        
        # Right zygion (right cheekbone) - right side
        landmarks['right_zygion'] = [
            np.random.normal(bizygomatic/2, 4),  # Right of midline
            np.random.normal(facial_height * 0.7, 3)  # Upper-mid face
        ]
        
        # Pogonion (chin point) - midline, bottom
        landmarks['pogonion'] = [
            np.random.normal(0, 2),  # Small x variation (midline)
            0  # Reference point (chin baseline)
        ]
        
        return landmarks
    
    def _generate_training_data(self):
        """Generate training data with realistic correlations based on anthropometric references"""
        data = []
        
        for i in range(self.num_samples):
            # Generate demographics with realistic distribution
            age = np.random.normal(35, 15)  # Centered around 35 years
            age = np.clip(age, 18, 80)  # Adult range
            
            sex = np.random.choice([0, 1], p=[0.5, 0.5])  # Balanced sex distribution
            ancestry = np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2])  # Weighted ancestry
            
            demographics = {'age': age, 'sex': sex, 'ancestry': ancestry}
            
            # Generate anatomically accurate landmarks
            landmarks = self._get_anatomical_landmarks(demographics)
            
            # Generate tissue depths with demographic correlations
            depths = {}
            
            # Age-related patterns
            age_factor = age / 80.0  # Normalize to 0-1
            
            # Sex-related patterns (females generally have slightly less tissue depth)
            sex_factor = -0.5 if sex == 1 else 0
            
            # Ancestry-related patterns
            ancestry_factor = 0
            if ancestry == 0:  # Asian
                ancestry_factor = 0.3
            elif ancestry == 2:  # African
                ancestry_factor = -0.2
            
            for lm_name, (min_d, max_d) in DEPTH_RANGES.items():
                base_depth = (min_d + max_d) / 2
                variation = (max_d - min_d) * 0.3
                
                # Apply demographic influences
                depth = base_depth + variation * (age_factor + sex_factor * 0.1 + ancestry_factor * 0.1)
                depth += np.random.normal(0, 0.5)  # Add noise
                
                # Clamp to valid range
                depth = np.clip(depth, min_d, max_d)
                depths[lm_name] = depth
            
            data.append({
                'demographics': {'age': age, 'sex': sex, 'ancestry': ancestry},
                'landmarks': landmarks,
                'depths': depths
            })
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Prepare input vector
        age_norm = item['demographics']['age'] / 100.0
        sex_norm = item['demographics']['sex']
        ancestry_norm = item['demographics']['ancestry'] / 2.0
        
        # Normalize landmarks (convert mm to normalized coordinates)
        landmark_vals = []
        for lm_name in ['nasion', 'left_zygion', 'right_zygion', 'pogonion']:
            x, y = item['landmarks'][lm_name]
            # Convert anatomical coordinates (mm) to normalized [0,1]
            # Assuming typical face dimensions: width 160mm, height 140mm
            x_norm = (x + 80) / 160.0  # Center at 0, range -80 to +80
            y_norm = y / 140.0          # Range 0 to 140mm (chin to top)
            landmark_vals.extend([x_norm, y_norm])
        
        landmark_norm = torch.tensor(landmark_vals[:8], dtype=torch.float32)
        
        # Combine inputs
        x = torch.cat([
            torch.tensor([age_norm, sex_norm, ancestry_norm], dtype=torch.float32),
            landmark_norm
        ])
        
        # Prepare target (normalized depths)
        target_vals = []
        for lm_name in ['nasion', 'left_zygion', 'right_zygion', 'pogonion']:
            depth = item['depths'][lm_name]
            min_d, max_d = DEPTH_RANGES[lm_name]
            normalized_depth = (depth - min_d) / (max_d - min_d)
            target_vals.append(normalized_depth)
        
        y = torch.tensor(target_vals, dtype=torch.float32)
        
        return x, y

def vae_loss(recon_x, x, mu, logvar, beta=0.1):
    """VAE loss function with reconstruction loss and KL divergence"""
    # Reconstruction loss (MSE)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    
    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss

def train_vae():
    """Train the VAE model"""
    print("Starting VAE training...")
    
    # Create dataset and dataloader
    dataset = TissueDepthDataset(num_samples=1000)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Initialize model
    model = TissueDepthVAE()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # Training loop
    num_epochs = 800
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(dataloader):
            optimizer.zero_grad()
            
            # Forward pass
            recon_batch, mu, logvar = model(data)
            
            # Calculate loss
            loss = vae_loss(recon_batch, target, mu, logvar)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Average Loss = {avg_loss:.4f}')
    
    # Save trained model
    torch.save(model.state_dict(), 'tissue_depth_vae.pth')
    print("VAE training completed. Model saved as 'tissue_depth_vae.pth'")
    
    return model

def test_vae(model):
    """Test the trained VAE"""
    model.eval()
    
    # Test with sample demographics
    test_demographics = {'age': 35, 'sex': 0, 'ancestry': 1}
    test_landmarks = {
        'nasion': [256, 200],
        'left_zygion': [150, 300],
        'right_zygion': [350, 300],
        'pogonion': [256, 400]
    }
    
    with torch.no_grad():
        depths, mu, logvar = model.sample_tissue_depths(test_demographics, test_landmarks)
    
    print("Test Results:")
    print(f"Demographics: {test_demographics}")
    print(f"Generated Depths: {depths}")
    
    return depths

if __name__ == "__main__":
    # Check if trained model exists
    if os.path.exists('tissue_depth_vae.pth'):
        print("Loading existing trained model...")
        model = TissueDepthVAE()
        model.load_state_dict(torch.load('tissue_depth_vae.pth'))
        print("Model loaded successfully.")
    else:
        print("No existing model found. Training new model...")
        model = train_vae()
    
    # Test the model
    test_vae(model)
