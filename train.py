from torchvision import transforms


def build_transforms(model_name, split):
    steps = [transforms.Resize((224, 224))]

    #Flip + rotate only the augmented CNN's training images
    if model_name == "cnn_aug" and split == "train":
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
        ]

    #Turn images into numbers + use ImageNet normalization
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
    return transforms.Compose(steps)
