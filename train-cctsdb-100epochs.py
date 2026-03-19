"""
YOLO-TS CCTSDB 训练脚本 - 100轮分批训练
每10轮保存一次，支持中断后继续训练
"""
from ultralytics import YOLO
import warnings
import os
import json
import shutil

warnings.filterwarnings("ignore", category=UserWarning, module="ultralytics.utils.checks")


# ============================================
# 配置参数
# ============================================
TOTAL_EPOCHS = 100       # 总训练轮数
EPOCHS_PER_RUN = 10      # 每次训练轮数
BATCH_SIZE = 8           # 批次大小（增大提速）
IMG_SIZE = 512           # 图像尺寸（减小提速）
DEVICE = '0'             # GPU设备
WORKERS = 4              # 数据加载线程数

MODEL_CONFIG = "./YOLO-TS_CCTSDB2021.yaml"
DATA_CONFIG = "./CCTSDB2021.yaml"
OUTPUT_DIR = "./output_cctsdb_100epochs"  # 训练输出目录

# 进度文件
PROGRESS_FILE = os.path.join(OUTPUT_DIR, "progress.json")


def load_progress():
    """加载训练进度"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"completed_epochs": 0, "best_weights": None}


def save_progress(progress):
    """保存训练进度"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)


def get_current_project_name(progress):
    """获取当前训练项目名称"""
    round_num = progress["completed_epochs"] // EPOCHS_PER_RUN
    return f"train_round{round_num + 1}"


def find_best_weights(progress):
    """查找最佳权重文件"""
    # 优先返回记录的 best.pt
    if progress.get("best_weights") and os.path.exists(progress["best_weights"]):
        return progress["best_weights"]
    
    # 查找最新一轮的权重
    round_num = progress["completed_epochs"] // EPOCHS_PER_RUN
    for r in range(round_num, 0, -1):
        weight_path = os.path.join(OUTPUT_DIR, f"train_round{r}", "weights", "best.pt")
        if os.path.exists(weight_path):
            return weight_path
    
    return None


def main():
    print("=" * 60)
    print("YOLO-TS CCTSDB 训练 - 100轮分批训练")
    print("=" * 60)
    
    # 加载进度
    progress = load_progress()
    completed = progress["completed_epochs"]
    
    print(f"已完成: {completed}/{TOTAL_EPOCHS} 轮")
    
    # 计算剩余训练轮数
    remaining = TOTAL_EPOCHS - completed
    if remaining <= 0:
        print("✅ 训练已完成!")
        show_final_results()
        return
    
    # 计算当前批次
    current_round = completed // EPOCHS_PER_RUN + 1
    project_name = f"train_round{current_round}"
    
    # 加载模型
    if completed > 0:
        last_weights = find_best_weights(progress)
        if last_weights:
            print(f"📦 加载权重继续训练: {last_weights}")
            # 先加载模型配置，再加载权重
            model = YOLO(MODEL_CONFIG)
            model.load(last_weights)
        else:
            print("⚠️ 未找到权重，从头开始")
            model = YOLO(MODEL_CONFIG)
    else:
        print(f"📦 创建新模型: {MODEL_CONFIG}")
        model = YOLO(MODEL_CONFIG)
    
    # 本次训练轮数
    epochs_this_run = min(EPOCHS_PER_RUN, remaining)
    
    print(f"\n🚀 开始第 {current_round} 批训练")
    print(f"   目标: 第 {completed + 1} - {completed + epochs_this_run} 轮")
    print(f"   Batch: {BATCH_SIZE}, ImgSize: {IMG_SIZE}, Device: {DEVICE}")
    print("-" * 60)
    
    try:
        # 训练
        results = model.train(
            data=DATA_CONFIG,
            epochs=epochs_this_run,  # 本次训练轮数
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
            device=DEVICE,
            workers=WORKERS,
            project=OUTPUT_DIR,
            name=project_name,
            save=True,
            save_period=5,  # 每5轮保存
            plots=True,
            patience=0,
            amp=True,
            cache=False,
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
        )
        
        # 更新进度
        progress["completed_epochs"] = completed + epochs_this_run
        progress["best_weights"] = os.path.join(OUTPUT_DIR, project_name, "weights", "best.pt")
        save_progress(progress)
        
        print(f"\n✅ 第 {current_round} 批训练完成!")
        print(f"   总进度: {progress['completed_epochs']}/{TOTAL_EPOCHS}")
        print(f"   权重保存: {progress['best_weights']}")
        
        # 检查是否完成
        if progress["completed_epochs"] >= TOTAL_EPOCHS:
            print("\n" + "=" * 60)
            print("🎉 全部 100 轮训练完成!")
            print("=" * 60)
            show_final_results()
        else:
            remaining_next = TOTAL_EPOCHS - progress["completed_epochs"]
            print(f"\n⏳ 还有 {remaining_next} 轮待训练")
            print("   再次运行此脚本继续训练")
            
    except KeyboardInterrupt:
        print("\n\n⚠️ 训练被中断!")
        print("   再次运行此脚本继续训练")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()


def show_final_results():
    """显示最终结果"""
    progress = load_progress()
    best_weights = find_best_weights(progress)
    
    if best_weights:
        print(f"\n🏆 最佳模型: {best_weights}")
        
        # 加载模型评估
        model = YOLO(best_weights)
        print("\n📊 评估模型...")
        try:
            metrics = model.val(data=DATA_CONFIG, imgsz=IMG_SIZE, batch=1, device=DEVICE)
            print(f"\n📈 最终结果:")
            print(f"   mAP@50:    {metrics.box.map50:.4f}")
            print(f"   mAP@50-95: {metrics.box.map:.4f}")
            print(f"   Precision: {metrics.box.mp:.4f}")
            print(f"   Recall:    {metrics.box.mr:.4f}")
        except Exception as e:
            print(f"⚠️ 评估失败: {e}")
        
        # 导出模型
        print("\n📦 导出模型...")
        try:
            export_path = model.export(format="onnx", device=DEVICE, simplify=True)
            print(f"✅ ONNX模型: {export_path}")
        except Exception as e:
            print(f"⚠️ 导出失败: {e}")


if __name__ == '__main__':
    main()
