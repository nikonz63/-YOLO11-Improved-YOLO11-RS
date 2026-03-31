import torch
from ultralytics import YOLO

def start_test():
    # 第一步：确认 PyCharm 是否真的用上了 3060 显卡
    print("GPU 状态确认：")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"显卡名称: {torch.cuda.get_device_name(0)}")

    # 第二步：加载模型
    # 由于你在源码目录，它会自动识别本地的架构
    model = YOLO("yolo11n.pt")

    # 第三步：推理测试（我们找一张源码里自带的图片，不用联网）
    # 源码里通常在 ultralytics/assets 文件夹下有图片
    # 如果找不到，就用刚才下载好的 bus.jpg
    try:
        # 把 source 改为这个官方链接，它会自动下载
        results = model.predict(source="https://ultralytics.com/images/bus.jpg", save=True, device=0)
        print("推理成功！结果保存在了 runs 文件夹下。")
    except Exception as e:
        print(f"推理出错，原因: {e}")


if __name__ == "__main__":
    start_test()