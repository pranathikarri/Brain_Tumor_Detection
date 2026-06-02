# Brain Tumor Detection Using Federated Learning

## Overview

This project implements a **Brain Tumor Detection System** using **Federated Learning**, enabling multiple healthcare institutions to collaboratively train a deep learning model without sharing sensitive patient MRI data. The approach enhances data privacy while achieving effective tumor classification performance.

## Key Features

* Privacy-preserving federated learning architecture.
* Brain tumor detection from MRI images.
* Distributed client-server training framework.
* Secure model parameter aggregation.
* Scalable design for multiple healthcare institutions.

## Technologies Used

* Python
* TensorFlow / Keras
* Flower (Federated Learning Framework)
* NumPy
* Pandas
* Scikit-learn
* OpenCV

## Project Structure

```text
Brain_Tumor_Detection/
│
├── clients/
│   ├── client1.py
│   ├── client2.py   
│   ├── client3.py
│   ├── client4.py
│   ├── client5.py
│
├── server/
│   ├── server1.py
│   ├── server2.py
│   ├── server3.py
│   ├── server4.py
│   ├── server5.py
│
├── input_images_to_test/
│   └── Sample MRI Images
│
├── Brain_Tumor.py
├── requirements.txt
└── README.md
```

### Directory Description

* **clients/** – Contains client-side training logic representing hospitals or medical institutions.
* **server/** – Contains the federated server responsible for aggregating model updates.
* **input_images_to_test/** – Stores MRI images used for model testing and prediction.
* **Brain_Tumor.py** – Main file for model training, evaluation, and prediction.

## Project Visual ![Screenshot of project structure](Screenshot%202024-09-22%20155106.png)

## Dataset

This project uses the **Brain Tumor MRI Dataset** available on Kaggle.

## System Architecture

1. MRI data remains on local client devices.
2. Each client trains the model on its local dataset.
3. Only model parameters are sent to the central server.
4. The server aggregates updates using Federated Averaging (FedAvg).
5. The updated global model is distributed back to clients.
6. The process repeats for multiple communication rounds.

## Installation

### Clone Repository

```bash
git clone https://github.com/pranathikarri/Brain-Tumor-Detection-Federated-Learning.git
cd Brain-Tumor-Detection-Federated-Learning
```

### Create Virtual Environment

```bash
python -m venv fl_env
```

### Activate Environment

Windows:

```bash
fl_env\Scripts\activate
```

Linux/Mac:

```bash
source fl_env/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Start Federated Server

```bash
python server/server.py
```

### Start Client 1

```bash
python clients/client.py --cid 0
```

### Start Client 2

```bash
python clients/client.py --cid 1
```

Similarly, start additional clients by changing the client ID.

## Model Workflow

* Data Preprocessing
* CNN Model Training
* Federated Learning Communication
* Global Model Aggregation
* Tumor Classification
* Performance Evaluation

## Results

The federated learning approach successfully trains a brain tumor classification model while maintaining patient data privacy. The system demonstrates the feasibility of collaborative medical AI without centralized data storage.

## Future Enhancements

* Secure aggregation techniques.
* Differential privacy integration.
* Real-time MRI prediction dashboard.
* Multi-hospital large-scale federated training.
