## Installation
  - Download program
```
git clone https://github.com/brian2lee/PHA_YOLO.git
```
  - Create by Docker
```
cd PHA_YOLO/docker
docker build -t pha .
docker run -it -d \
  -p 8000:8888 --expose=8888 \
  --gpus all \
  --name [YourContainerName] \
  -v /path/to/workspace:/workspace/PHA_YOLO \
  --shm-size=64g \
  -w /workspace/PHA_YOLO \
  pha \
  python3 -m jupyterlab --allow-root --ip 0.0.0.0
docker exec -it [YourContainerName] /bin/bash
```
  - install env from souce.
```
pip install -e .
```
## Train
  - Datasets prepare

Download [MVTec](https://www.mvtec.com/company/research/datasets/mvtec-screws), [HRSC2016](https://www.kaggle.com/datasets/guofeng/hrsc2016) and put them under <PHA-YOLO_HOME>/datasets.
change folder name to HRSC2016, MVTec_screws
  - Convert datasets
change dataset location in convert_mvtec_screws.py, convert_hrsc2016.py
```
python3 convert_dataset/convert_mvtec_screws.py
python3 convert_dataset/convert_hrsc2016.py
```
  - Start Training
```
# gelan + phapafpn
python3 tools/train/pha/train_mvtec.py
python3 tools/train/pha/train_HRSC2016.py
# mobilenetv3 + phapafpn
python3 tools/train/pha/train_mvtec_pha_mobilev3.py
python3 tools/train/pha/train_HRSC2016_pha_mobilev3.py
python3 tools/train/pha/train_mvtec_pha_mobilev3l.py
python3 tools/train/pha/train_HRSC2016_pha_mobilev3l.py
# gelan + ssdlite
python3 tools/train/mobilenetv3/train_mvtec_yolov9c_mobilenetv3.py
python3 tools/train/mobilenetv3/train_HRSC2016_yolov9c_mobilenetv3.py
# mobilenetv3 + ssdlite
python3 tools/train/mobilenetv3/train_mvtec_mobilenetv3.py
python3 tools/train/mobilenetv3/train_HRSC2016_mobilenetv3.py
python3 tools/train/mobilenetv3/train_mvtec_mobilenetv3_large.py
python3 tools/train/mobilenetv3/train_HRSC2016_mobilenetv3_large.py
# gelan + phalite
python3 tools/train/phalite/train_mvtec_phalite.py
python3 tools/train/phalite/train_HRSC2016_phalite.py
# mobilenetv3 + phalite
python3 tools/train/phalite/train_mvtec_mobilev3_phalite.py
python3 tools/train/phalite/train_HRSC2016_mobilev3_phalite.py
python3 tools/train/phalite/train_mvtec_mobilev3_phalite_large.py
python3 tools/train/phalite/train_HRSC2016_mobilev3_phalite_large.py
# gelan + mphapafpn
python3 tools/train/mpha/train_mvtec_mpha.py
python3 tools/train/mpha/train_HRSC2016_mpha.py
# mobilenetv3 + mphapafpn
python3 tools/train/mpha/train_mvtec_mpha_mobilev3.py
python3 tools/train/mpha/train_HRSC2016_mpha_mobilev3.py
python3 tools/train/mpha/train_mvtec_mpha_mobilev3_large.py
python3 tools/train/mpha/train_HRSC2016_mpha_mobilev3_large.py
# gelan + mphalite
python3 tools/train/mphalite/train_mvtec_mphalite.py
python3 tools/train/mphalite/train_HRSC2016_mphalite.py
# mobilenetv3 + mphalite
python3 tools/train/mphalite/train_mvtec_mobilev3_mphalite.py
python3 tools/train/mphalite/train_HRSC2016_mobilev3_mphalite.py
python3 tools/train/mphalite/train_mvtec_mobilev3_mphalite_large.py
python3 tools/train/mphalite/train_HRSC2016_mobilev3_mphalite_large.py
```
  - Resume Training
  
Change checkpoint in <PHA-YOLO_HOME>/tools/train/resume_train.py
```
python3 tools/train/resume_train.py
```
## Test
```
# gelan + phapafpn
python3 tools/test/pha/test_mvtec.py
python3 tools/test/pha/test_hrsc.py
# mobilenetv3 + phapafpn
python3 tools/test/pha/test_mvtec_pha_mobilev3.py
python3 tools/test/pha/test_hrsc_pha_mobilev3.py
python3 tools/test/pha/test_mvtec_pha_mobilev3l.py
python3 tools/test/pha/test_hrsc_pha_mobilev3l.py
# gelan + ssdlite
python3 tools/test/mobilenetv3/test_mvtec_yolov9c_mobilenetv3.py
python3 tools/test/mobilenetv3/test_hrsc_yolov9c_mobilenetv3.py
# mobilenetv3 + ssdlite
python3 tools/test/mobilenetv3/test_mvtec_mobilenetv3.py
python3 tools/test/mobilenetv3/test_hrsc_mobilenetv3.py
python3 tools/test/mobilenetv3/test_mvtec_mobilenetv3_large.py
python3 tools/test/mobilenetv3/test_hrsc_mobilenetv3_large.py
# gelan + phalite
python3 tools/test/phalite/test_mvtec_phalite.py
python3 tools/test/phalite/test_hrsc_phalite.py
# mobilenetv3 + phalite
python3 tools/test/phalite/test_mvtec_phalite_mobilev3.py
python3 tools/test/phalite/test_hrsc_phalite_mobilev3.py
python3 tools/test/phalite/test_mvtec_phalite_mobilev3_large.py
python3 tools/test/phalite/test_hrsc_phalite_mobilev3_large.py
# gelan + mphapafpn
python3 tools/test/mpha/test_mvtec_mpha.py
python3 tools/test/mpha/test_hrsc_mpha.py
# mobilenetv3 + mphapafpn
python3 tools/test/mpha/test_mvtec_mpha_mobilev3.py
python3 tools/test/mpha/test_hrsc_mpha_mobilev3.py
python3 tools/test/mpha/test_mvtec_mpha_mobilev3_large.py
python3 tools/test/mpha/test_hrsc_mpha_mobilev3_large.py
# gelan + mphalite
python3 tools/test/mphalite/test_mvtec_mphalite.py
python3 tools/test/mphalite/test_hrsc_mphalite.py
# mobilenetv3 + mphalite
python3 tools/test/mphalite/test_mvtec_mphalite_mobilev3.py
python3 tools/test/mphalite/test_hrsc_mphalite_mobilev3.py
python3 tools/test/mphalite/test_mvtec_mphalite_mobilev3_large.py
python3 tools/test/mphalite/test_hrsc_mphalite_mobilev3_large.py
```