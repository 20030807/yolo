from ultralytics import YOLO
import warnings
import torch

# 屏蔽无关警告（和原始代码保持一致）
warnings.filterwarnings("ignore", category=UserWarning, module="ultralytics.utils.checks")

if __name__ == '__main__':
    # 步骤1：和原始训练一致，通过yaml配置文件初始化模型（核心修正点）
    model = YOLO("./YOLO-TS_CCTSDB2021.yaml")

    # 步骤2：加载train8的last.pt权重（续训关键）
    ckpt_path = "tests/train8/weights/last.pt"
    ckpt = torch.load(ckpt_path, map_location="cuda:0")  # 加载权重文件
    model.model.load_state_dict(ckpt["model"], strict=True)  # 把权重加载到模型

    # 步骤3：续训（参数和原始一致，仅调整epochs为100）
    model.train(
        data="./CCTSDB2021.yaml",
        epochs=100,    # 原始是5，续训到100
        batch=4,       # 和原始一致
        imgsz=640,     # 和原始一致
        device='0',    # 和原始一致
        project="tests",
        name="train10",
        exist_ok=True,
        pretrained=False,
        resume=False   # 关闭自动续训，避免触发原错误
    )

    # 步骤4：验证（和原始代码一致）
    metrics = model.val(data="./CCTSDB2021.yaml", imgsz=640, batch=1, device='0')

    # 步骤5：导出模型（和原始代码一致）
    path = model.export(format="engine", device='0', half=True, opset=12)