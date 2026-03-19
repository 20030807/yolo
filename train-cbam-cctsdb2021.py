"""
YOLO-TS with CBAM Training Script
Optimized for CCTSDB2021 (Chinese Traffic Sign Detection Benchmark 2021)
Classes: mandatory, prohibitory, warning
"""

from ultralytics import YOLO


def train():
    """Train YOLO-TS with CBAM on CCTSDB2021"""
    
    # Load model with CBAM configuration
    model = YOLO("./YOLO-TS-CBAM.yaml")
    
    # Train with optimized augmentation settings
    results = model.train(
        data="./CCTSDB2021.yaml",         # CCTSDB2021 Dataset
        epochs=100,                       # Number of epochs
        batch=4,                          # Batch size
        imgsz=640,                        # Image size
        device='0',                       # GPU device
        workers=0,                        # Single process to avoid memory issues
        
        # ==================== MODEL ====================
        name='yolo-ts-cbam-cctsdb2021',   # Experiment name
        
        # ==================== OPTIMIZED AUGMENTATION ====================
        # HSV - More color variation
        hsv_h=0.015,
        hsv_s=0.9,    # Increased from 0.7
        hsv_v=0.6,    # Increased from 0.4
        
        # Geometric
        degrees=10.0,
        translate=0.15,
        scale=0.8,
        shear=2.0,
        perspective=0.0005,
        
        # Flip
        flipud=0.0,
        fliplr=0.5,
        
        # Mosaic & MixUp
        mosaic=1.0,
        mixup=0.15,
        
        # Copy-paste
        copy_paste=0.1,
        
        # ==================== LOSS ====================
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # ==================== OPTIMIZER ====================
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        
        # ==================== WARMUP ====================
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # ==================== OTHER ====================
        close_mosaic=10,
        label_smoothing=0.0,
        val=True,
        plots=True,
        save=True,
        save_period=10,
    )
    
    # Print results
    print(f"\nTraining completed!")
    print(f"Best mAP: {results.box.map:.4f}")
    print(f"mAP50: {results.box.map50:.4f}")
    
    # Export to ONNX
    path = model.export(format="onnx")
    print(f"Model exported to: {path}")


if __name__ == '__main__':
    train()
