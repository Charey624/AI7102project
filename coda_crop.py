# 批量裁剪图片， 输出在CODA/out_sample/编号/crops里
# 以CODA/sample为例
import argparse #Python 自带的命令行参数解析库。
from pathlib import Path #把字符串路径（比如 "/path/to/images"）变成“可操作的路径对象“
from ultralytics import YOLO
import cv2
# run之前下载yolov8x.pt权重到此目录
def main(source_dir: str, out_dir: str):
    source = Path(source_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True) #exist_ok=True如果这个目录已经存在，不报错
    exts = {".jpg", ".jpeg", ".png", ".bmp"} #定义一个允许的图片扩展名集合。
    images = [p for p in source.rglob("*") if p.suffix.lower() in exts] #source.rglob(*)是 Path 对象（也就是 source）的一个方法，在这个文件夹下，递归地（包括子文件夹）搜索所有文件或文件夹
    print(f"[INFO] 找到图片数量：{len(images)}") #p 是一个 Path 对象（代表某个文件路径），.suffix 表示“这个路径的文件扩展名”有些文件扩展名是大写的，比如 .JPG。但我们在 exts 里写的是 .jpg（小写，为了防止错过这些文件，我们用 .lower() 把扩展名统一转成小写比较。
    if images[:5]:
        print("[INFO] 示例前5张：")
        for p in images[:5]:
            print("  -", p)
    print("\nLoading YOLOV8")
    model= YOLO("yolov8x.pt")
    print("Loading done")
    # img_path = images[0]
    for img_path in images:
        print(f"test {img_path}")
        im = cv2.imread(str(img_path)) #cv2.imread：OpenCV 的读图函数，把磁盘上的图片读进来
        H, W = im.shape[:2] #返回值 im：一个 NumPy 数组，形状一般是 (H, W, 3)，颜色顺序是 BGR，取高和宽度，通道数不需要
        results = model.predict(source=str(img_path), imgsz=1024, iou=0.7, device="", verbose=False) 
        drawn = im.copy() #不想在原图 im 上直接画框（后面还可能用到原图做裁剪），所以先复制一份到 drawn，在副本上画。
        boxes = results[0].boxes #里面存放了每个检测框（坐标、类别、置信度等）的容器（Boxes）。
        img_dir = Path(out) / img_path.stem
        crops_dir = img_dir/"crops"
        img_dir.mkdir(parents=True,exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True) #  为什么要True
        if boxes and len(boxes)>0: 
            for i, b in enumerate(boxes): #
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist()) #map是干嘛的？.xyxy是啥？为什么要 .xyxy[0].tolist()这样做？
                cv2.rectangle(drawn, (x1,y1), (x2,y2), (0,255, 0),2) #rectangle：在图上画一个矩形。要画到的图像（drawn）左上角右下角坐标？  (0,255,0)（BGR，下同，绿色）, 线宽 2 像素
                crop = im[y1:y2, x1:x2] #NumPy 图像切片：取出这个矩形区域（行从 y1:y2，列从 x1:x2）
                if crop.size==0: #防止越界或空数组（例如坐标错误导致切不出图）。
                    continue
                crop_path=crops_dir / f"{img_path.stem}_{i:03d}.jpg" #03d，把整数i显示成3位，不足前面补0， 0 → 000，7 → 007，25 → 025。
                cv2.imwrite(str(crop_path), crop)

        out_img = (img_dir / f"{img_path.stem}_bbox.jpg") #Path(out) / "文件名"：更优雅的路径拼接写法。img_path.stem：原图文件名不带扩展名的部分
        cv2.imwrite(str(out_img),drawn) #字符串路径更稳妥
if __name__ == "__main__":
    ap = argparse.ArgumentParser() #希望用户从命令行传入哪些参数
    ap.add_argument("--source", required=True, help="图片根目录（递归搜索）") 
    ap.add_argument("--out", required=True, help="输出目录") 
    args = ap.parse_args() #让argparse工作，读取命令行输入执行完这行后，程序就能拿到一个args对象，像这样：args.source == "./data" args.out == "./runs"
    main(args.source, args.out) #调用我们上面写的main()函数，把参数传进去执行。在命令行输入什么路径，程序就能跟着用那组路径工作。