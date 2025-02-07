# Team03
- Sampathkumar Dhulappa Itagi (st190241)
- Sowmya Krishna (st189939)


# Table of Contents
- [1. Diabetic Retinopathy Detection](#1-diabetic-retinopathy-detection)
  - [How to run the code](#how-to-run-the-code)
  - [Model Evaluation](#model-evaluation)
- [2. Human Activity Recognition](#2-human-activity-recognition)
  - [How to run the code](#how-to-run-the-code)
  - [Model Evaluation](#model-evaluation)


# 1 Diabetic Retinopathy Detection
This project classifies diabetic retinopathy images as referable (1) or non-referable (0) using the IDRID dataset. We implemented a custom CNN model and explored VGG16 transfer learning for better performance.

## How to run the code
First, change the directory to `diabetic_retinopathy`:

```
cd diabetic_retinopathy
```
### 1. Model Training

   1. **Custom model:**  
      - By default, the program selects the `custom` model and starts `training` automatically.  
        Simply running the command below is sufficient:
      
        ```
        sbatch batch.sh    # Running as a Batch Job
        ```

        ```
        python main.py     # Running in Interactive Mode
        ```

      - You can also explicitly specify the arguments in the command line as shown below:

        ``` 
        sbatch batch.sh --model_type=custom --train=True --wandb_key=<Your wandb API Key>   # Batch Job
        ```

        ``` 
        python main.py --model_type=custom --train=True --wandb_key=<Your wandb API Key>    # Interactive Mode
        ```

   2. **VGG16 model:**  
      - If you want to use the `VGG16` transfer learning model, run the following command:

        ```
        sbatch batch.sh --model_type=vgg16
        ```

   3. **To resume training:**  
      - In case of an interruption, run the following command to continue from the last checkpoint:

        ```
        sbatch batch.sh --model_id=< Path of the experiment folder which got interrupted>
        ```

After training is completed, the checkpoints are saved for future evaluation or resuming training.

### 2. Model Evaluation  
- To evaluate the model's performance, set the `train` argument to `False` and provide the path to the `checkpoint` directory as shown below:

  ```
  sbatch batch.sh --train=False --checkpoint=< Provide checkpoint directory path here>
  ```


# Results
- After running the Model evaluation code above,the evaluation results are stored in a `results` folder.

- **Classification Report** 
![Classification Report ](diabetic_retinopathy/results/classification_report.png| width=200)

- **Confusion Matrix**  
  ![Confusion Matrix](diabetic_retinopathy/results/confusion_matrix.png| width=200)

- **Grad-CAM Image**  
  ![Grad-CAM](diabetic_retinopathy/results/grad_cam_image.jpg| width=200)

- **ROC Curve**  
  ![ROC Curve](diabetic_retinopathy/results/roc_curve.png| width=200)



# 2 Human Activity Recognition 
The task in this project is to predict human activities from inertial sensor data using HAPT dataset. We have implemented a Custom LSTM model for better performance.

## How to run the code
First, change the directory to `human_activity_recognition`:
```
cd human_activity_recognition
```
### 1. Model Training


   **LSTM model:**
   - By default, the program selects the `lstm` model and starts `training` automatically. Simply running the command below is sufficient:

    ```
    sbatch batch.sh    # Running as a Batch Job
    ```

    ```
    python main.py     # Running in Interactive Mode
    ```

  - You can also explicitly specify the arguments in the command line as shown below:

    ``` 
    sbatch batch.sh  --train=True --wandb_key=<Your wandb API Key>   # Batch Job
    ```

    ``` 
    python main.py --train=True --wandb_key=<Your wandb API Key>    # Interactive Mode
    ```

After training is completed, the checkpoints are saved for future evaluation or resuming training.

### 2. Model Evaluation 
- To evaluate the model's performance, set the `train` argument to `False` and provide the path to the `checkpoint` directory as shown below:

  ```
  sbatch batch.sh --train=False --checkpoint_dir=< Provide checkpoint directory path here>
  ```


# Results
to do