from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


#Same CNN for baseline + augmentation, each call starts fresh
def build_small_cnn():
    return nn.Sequential(
        #First layer: read image's 3 RGB channels
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Second layer: learn image patterns
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Third layer: combine!
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        #Summary
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 2), #Output 2 class scores
    )


def build_resnet18():
    #Load the ImageNet weights
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    #Swap the last layer for our 2 coral classes
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
