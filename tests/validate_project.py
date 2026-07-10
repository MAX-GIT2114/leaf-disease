import os
import sys

# Ensure parent directory is in search path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

def test_imports():
    print("Checking imports...")
    try:
        from src.DataLoader import LeafDiseaseDataset
        from src.transforms import train_transform, val_transform
        from src.model_generator import LeafDiseaseCNN
        from src.inference import load_model, predict_image
        print("[-] All imports succeeded!")
    except Exception as e:
        print(f"[!] Import failed: {e}")
        sys.exit(1)

def test_model_loading():
    print("Checking model checkpoint loading...")
    from src.inference import load_model
    
    checkpoints = [
        "models/resnet18_leaf_best.pth",
        "models/mobilenetv2_leaf_best.pth",
        "models/checkpoints/leafcnn_20260628_acc_0.992.pth",
        "models/checkpoints/leaf_cnn_best.pth"
    ]
    
    for cp in checkpoints:
        if not os.path.exists(cp):
            print(f"[!] Checkpoint not found at: {cp}")
            sys.exit(1)
        try:
            model, num_classes, info = load_model(cp)
            print(f"[-] Successfully loaded model from '{cp}' (Classes: {num_classes})")
        except Exception as e:
            print(f"[!] Failed to load model from '{cp}': {e}")
            sys.exit(1)
            
    print("[-] All model checkpoints validated successfully!")

def test_reports():
    print("Checking reports existence...")
    required_reports = [
        "README.md",
        "test_result.md",
        "reports/CV_CAPSTONE_REPORT.md",
        "reports/model_comparison.md",
        "reports/sla_recommendation.md",
        "docs/transfer_learning.md"
    ]
    for r in required_reports:
        if not os.path.exists(r) or os.path.getsize(r) == 0:
            print(f"[!] Report file {r} is missing or empty!")
            sys.exit(1)
        print(f"[-] Report '{r}' exists and is non-empty.")
    print("[-] All reports validated successfully!")

if __name__ == "__main__":
    print("=== STARTING FULL PROJECT VALIDATION ===")
    test_imports()
    test_model_loading()
    test_reports()
    print("=== PROJECT VALIDATION COMPLETED SUCCESSFULLY ===")
