from ultralytics import YOLO
import os

# 1. 强制缓解显存碎片化（这一行非常重要！）
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

if __name__ == '__main__':
    # 2. 改用 .pt 权重加载，不要加载 .yaml
    # yolo11n.pt 已经由官方练过，参数更平滑，不容易引起显存暴涨
    # 修改后的代码（接力专用）：
    model = YOLO(
        r"D:\AAanconda\yolo11\ultralytics-8.3.39\ultralytics-8.3.39\ultralytics\cfg\models\11\ayolo_msfe+CA.yaml")

    model.train(
        data=r"D:\AAanconda\yolo11\ultralytics-8.3.39\ultralytics-8.3.39\visdrone.yaml",
        resume=True,  # <--- 必须加这一行，它会自动找回你之前的 batch=2, imgsz=640 等设置
        epochs=100,
        imgsz=640,
        batch=2,               # <--- 必须改成 2，这是 3060 跑 VisDrone 的安全线
        device=0,
        workers=0,             # <--- 必须改成 0，Windows 下多线程最占显存
        amp=True,              # 开启混合精度，能省将近一半显存
        project="runs/train",
        name="visdrone_test_run_msfe+CA",
        overlap_mask=False,    # 关闭重叠掩码，节省显存
    )