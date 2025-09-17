# PPE Safety Kit Object Detection using YOLO


## Overview
This project aims to detect PPE safety kits (Personal Protective Equipment) using YOLO (You Only Look Once) object detection algorithm. The model can detect various types of  equipment including 'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone','Safety Vest', 'machinery', 'vehicle' .The target audience for this project includes individuals or organizations who want to ensure the safety of their employees or people working in hazardous environments.


## Dataset
We used the PPE detection dataset available on Roboflow for training our model. The dataset contains images of people wearing PPE equipment in different environments.Dataset is annotated and have classes = `['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone','Safety Vest', 'machinery','vehicle']` . Training set contains 2.6k images , validation set contains 114 images and Testing set contains 82 images. Input dimensions of single image is 640x640. 

## Tech-Stack  : 

- OpenCV 
- Ultralytics 
- torch 
- tochvision 
- Python 3.10
- flask


## Installation : 

- clone the repository : `$ git clone https://github.com/Vinayakmane47/PPE_detection_YOLO.git`
- create a conda environment : `$ conda create -n myyolo python=3.10 -y`
- Intall requirements : `$ pip install -r requirements.txt`
- Run main.py : `python app.py`
- Upload Image/Video to detect object or Start Live videocam 

## Snapshot demo (added)

- Open the snapshot UI: `http://127.0.0.1:5000/snapshot`
- The page will open your webcam. There is a "Carregar modelo (safe, CPU)" button that
	preloads the YOLO model in CPU mode (recommended if your machine has no GPU or
	you experienced crashes). Click it first and wait for the status to change to
	"modelo: carregado (CPU)". Then click "Tirar foto & Analisar".

## Safe model loading notes

- The code includes `YOLO_Video.load_model(device='cpu')` and an endpoint `/load_model`
	to preload the weights in CPU-only mode. This helps avoid driver-related crashes on
	machines where GPU drivers or CUDA may be unstable.

## Recommended workflows

- If you want to avoid running heavy native binaries on Windows hosts, consider:
	- Using a Conda environment and installing the CPU-only PyTorch.
	- Running the app inside Docker (Linux container) to isolate native dependencies.
	- Converting the model to ONNX and running inference in the browser with
		`onnxruntime-web`.


## Results : 

![1](https://user-images.githubusercontent.com/103372852/233774695-ad3b800b-5d8e-4583-a395-e70ac86f2dda.PNG)

![3](https://user-images.githubusercontent.com/103372852/233774758-180186a2-8267-495b-8c04-0d43778299d2.PNG)




