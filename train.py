from ultralytics import YOLO

def main():
    # Load a model
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

    # Train the model
    results = model.train(
        data="data.yaml",  # path to dataset YAML
        epochs=100,        # number of training epochs
        imgsz=640,         # training image size
        batch=16,          # batch size
        project="helmet_detection", # project name
        name="train_results"        # experiment name
    )

if __name__ == "__main__":
    main()
