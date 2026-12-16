from torchvision.datasets import FashionMNIST

dataset = FashionMNIST(
    root="./data",
    train=False,
    download=True
)

for i in range(len(dataset)):
    image, label = dataset[i]

    if label == 0:
        print("Found dress at index:", i)
        print("Label:", label)

        image.save("task3/test_images/tshirt.png")
        break