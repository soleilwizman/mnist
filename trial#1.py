import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset, DataLoader

""" Loading Data """
image_size = 28 # width and length
no_of_different_labels = 10 #  i.e. 0, 1, 2, 3, ..., 9
image_pixels = image_size * image_size
data_path = "/Users/soleliwizman/Downloads/"
train_data = np.loadtxt(data_path + "mnist_train.csv", 
                        delimiter=",")
test_data = np.loadtxt(data_path + "mnist_test.csv", 
                       delimiter=",") 

""" Preprocessing Data """
#values are from 0 to 255  need to normalize them to 0.01 to 0.99
train_imgs = train_data[:, 1:] * 0.99 / 255 + 0.01 #takes out the label column on axis 2 (note axis 1 = rows, 2 = columns, remember that)
test_imgs  = test_data[:, 1:] * 0.99 / 255 + 0.01

train_labels = train_data[:, 0]
test_labels  = test_data[:, 0]


"PyTorch processes images in a specific structural format: (Batch Size (images at once), Channels (1 for grayscale), Height, Width)"

##NETWORK TRAIN TIME!

#sigmoid good if we were training for if a digit is a "7 or not a 7" (a 1 or 0 binary choice),
#but since not, we shall do swiglu. this is a massive computational waste and feels like cheating on HW. but why not
#PyTorch's nn.SiLU: The Swish activation function (x ⋅ sigmoid(x)) is natively implemented in PyTorch under the name SiLU (Sigmoid Linear Unit).

class SwiGLU(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()  
        self.W = nn.Linear(in_dim, out_dim) # Path 1
        self.V = nn.Linear(in_dim, out_dim) # Path 2 using out_dim * 2, we combine W and V into a single, large matrix
        self.swish = nn.SiLU()

    def forward(self, x):
        return self.swish(self.W(x)) * self.V(x)
#Input x was multiplied by matrix W -> SiLU/Swish -> result was multiplied by V(x)


#Every time your data moves forward through a layer, PyTorch dynamically builds a 
# behind-the-scenes mathematical map called a Directed Acyclic Graph (DAG).
""" Prep workflow for training """
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.hidden_layer = SwiGLU(in_dim=784, out_dim=512) #we have 28x28 pixels per image, so 784 input features, and we want __ output features for the hidden layer
        self.output_layer = nn.Linear(512, 10) # 10 classes for digits 0-9
#LEVER 1: can play ith outdim

    def forward(self, x):
        x = self.flatten(x)
        x = self.hidden_layer(x)
        x = self.output_layer(x)
        return x


#NumPy reads CSV files as 64-bit floats (float64). 
# PyTorch layers expect 32-bit floats (float32).

""" Training time """

#Things one must do:
'1. turn numpy arrays into torch tensors, and then into a dataset and dataloader.'
new_training_images = torch.tensor(train_imgs, dtype=torch.float32)
new_training_labels = torch.tensor(train_labels, dtype=torch.long)
new_test_images = torch.tensor(test_imgs, dtype=torch.float32)
new_test_labels = torch.tensor(test_labels, dtype=torch.long)

train_loader = DataLoader(
    dataset=TensorDataset(new_training_images, new_training_labels),
    batch_size=32,
    shuffle=True
)
test_loader = DataLoader(
    dataset=TensorDataset(new_test_images, new_test_labels),
    batch_size=32,
    shuffle=False  
)
#can change batch size later. Shuffling ensures that every batch of 32 images contains a completely random mix of digits
#but Shuffling takes extra computational processing
MNISTModeler = MNISTModel() 
'2 Define a loss function (criterion) and an optimizer.'
loss_function = nn.CrossEntropyLoss() #for multi-class classification problems
optimizer = torch.optim.Adam(MNISTModeler.parameters(), lr=0.0001)
'3. Loop over the dataset multiple times and implement backpropagation.'
#running list of hyperparameters i can change later: lr, batch size, number of epochs, and the number of hidden units
for epoch in range(16):  # loop over the dataset multiple times CAN CHANGE EPOCHS LATER
    for images, labels in train_loader:
        optimizer.zero_grad()  
        outputs = MNISTModeler(images)  
        loss_function(outputs, labels).backward() 
        optimizer.step() 

print(" Evaluating Classifications On Test Batch Data")
MNISTModeler.eval()
correct = 0
total = 0
batch_accuracies = []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = MNISTModeler(images)
        value, digit = torch.max(outputs, 1)
        predicted = digit
        hits = (predicted == labels).float()

        correct += hits.sum().item()
        total += labels.size(0)
        batch_accuracies.append((correct / total))  # correct / total gives a list of 0s and 1s, np.average gives the average of that list, which is the accuracy = correct / total


accuracy = np.average(batch_accuracies)  # correct / total gives a list of 0s and 1s, np.average gives the average of that list, which is the accuracy = correct / total
print(f"Accuracy on test data: ", accuracy * 100, "%")

#MNIST has 10,000 test images, so batch = 32 gives 313 runs altogether

