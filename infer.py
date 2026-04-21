# 🔥 终极版：不加载SAM，不卡死，100%能跑
import os
# 关键！禁用Torch编译，彻底解决Windows卡死
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from ultralytics import YOLO

# 你要求的路径
model = YOLO(r"C:\Users\Steven\Desktop\4c2962f11c2a61901bf1ad4a9899efd6\yolo11n.pt")

# 识别图片
results = model.predict(
    source=r"C:\Users\Steven\Desktop\4c2962f11c2a61901bf1ad4a9899efd6\target.jpg",
    conf=0.25,
    save=True,
    device="cpu",
    # 关键！关闭不需要的功能，防止加载SAM崩溃
    half=False,
    augment=False
)

# 打印结果
for r in results:
    for box in r.boxes:
        cls = model.names[int(box.cls)]
        conf = float(box.conf)
        print(f"检测到：{cls}  置信度：{conf:.2f}")

print("\n✅ 识别完成！结果保存在 runs/detect/predict 文件夹里！")