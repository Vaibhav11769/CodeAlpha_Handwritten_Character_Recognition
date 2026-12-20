# Reading handwritten digits

The CNN read **352 of 360** test images correctly (97.78%). Twice it read an 8 as a 1. Every other pair of mistaken digits occurred only once.

## Run on CPU

```sh
python -m pip install -r requirements.txt
python digits.py
```

The default run uses the [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). It contains 1,797 images at 8 × 8 pixels. The split keeps the digit proportions roughly constant and reserves 20% of images for testing. It does not separate writers.

Two convolution and pooling stages reduce each image to 32 maps of size 2 × 2. A fully connected layer combines those features into ten class scores. Training takes 25 epochs. The script saves the weights in `digits.pt` and prints the confusion matrix with actual digits down the rows.

## MNIST option

`python digits.py --mnist` downloads [MNIST](https://www.openml.org/d/554) through OpenML. It uses 28 × 28 images, the standard 60,000/10,000 split and five epochs. The weights go into `mnist.pt`. The accuracy above applies only to the smaller offline dataset.
