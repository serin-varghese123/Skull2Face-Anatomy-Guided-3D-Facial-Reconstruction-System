
import sys
import os
import torch
from diffusers import StableDiffusionImg2ImgPipeline

def test_init():
    print("Testing Stable Diffusion Initialization...")
    device = "cpu"
    dtype = torch.float32

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        print("CUDA available.")
    else:
        print("CUDA not available, checking for DirectML/CPU...")
        try:
            import torch_directml
            device = torch_directml.device()
            dtype = torch.float16
            print("DirectML available.")
        except ImportError:
            print("DirectML not found, using CPU.")

    print(f"Device: {device}, Dtype: {dtype}")

    try:
        model_id = "SG161222/Realistic_Vision_V6.0_B1_noVAE"
        print(f"Loading model: {model_id}")
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype
        )
        pipe.to(device)
        print("Initialization SUCCESS!")
    except Exception as e:
        print(f"Initialization FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_init()
