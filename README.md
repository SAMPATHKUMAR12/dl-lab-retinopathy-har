# Team03
- Sowmya Krishna (st189939)
- Sampathkumar Dhulappa Itagi (st190241)


# 1 Diabetic Retinopathy Detection
### Project Overview
In this project, we aim to classify diabetic retinopathy images as either referable (1) or non-referable (0). We have implemented a binary classification approach using the IDRID dataset, where classes 0 and 1 are grouped as non-referable (0), and classes 2, 3, and 4 are grouped as referable (1). For image classification, we have built a custom CNN model and also experimented with transfer learning using VGG16.

## How to run the code

### 1. Train the model
#### a) **Custom model (Default model)**
By default, the model is set to `custom` model and `training`. If you just run the below code, it is sufficient.
```
python main.py 
```

You can also explicitly provide arguments through command line as below.

``` 
python main.py --model_type=custom --train=True --wandb_key=<Your wandb API Key>
```

#### b) **VGG16 model** 
If you want to use `VGG16` Transfer Learning model use the below code:

```
python main.py --model_type=vgg16
```

#### To continue the interrupted training
To resume the training incase of interruption, execute the below code to complete the training:

```
python main.py --path_model_id=< Path of the experiment folder which got interrupted>
```



After the training is completed the checkpoints are saved. 

### 2. Evaluate the model 
To evaluate the model performance ,set `train` argument to `False` and provide the `checkpoints` directory path as below:

```
python main.py --train=False --checkpoint_dir=< Provide checkpoint directory path here>
```


# Results
to do




# 2 Human Activity Recognition 

## How to run the code



# Results
to do