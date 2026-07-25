网上的OCR项目太复杂了，懒得学，家里电脑又差（只有cpu），跑不动大模型，自己vibe coding了一个工具，它可以

- 拆分PDF
- 合并PDF
- 给PDF打标注
- 对标注的地方做OCR

执行环境python 3.11
pip install --upgrade pip
pip install -r requirements.txt

用的是PP-OCRv6模型，我下载的是small，另外两个应该下载了也能用
https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv6_small_det_infer.tar
https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv6_small_rec_infer.tar

解压到项目下，目录必须是(手动创建文件夹)：
.\models\
├─ PP-OCRv6_small_det_infer\
└─ PP-OCRv6_small_rec_infer\

运行app.py
python app.py