import math
import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import v2
from torch.utils.data import TensorDataset, DataLoader

""" Notes to Self 
mnist was an mlp. to upgrade accuracy, we are adding convolutional layers.
An MLP starts by flattening the 28x28 image into a 784-vector; Adjacency has to be relearned from data
A conv layer replaces that with a small filter that slides over the image, learning local patterns.
for tabular data, we can use an MLP. for image data (or data where nearby inputs are spatially related), we have to use a convnet. 
for sequential data, we can use an RNN or transformer.
"""

""" Loading Data """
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


"PyTorch processes images as: (Batch Size (images at once), Channels (1 for grayscale), Height, Width)"


#sigmoid good if we were training for if a digit is a "7 or not a 7" (a 1 or 0 binary choice),
#but since not, we shall do swiglu. this is a massive computational waste and feels like cheating on HW. but why not

class SwiGLU(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()  
        self.W = nn.Linear(in_dim, out_dim) # Path 1
        self.V = nn.Linear(in_dim, out_dim) 
        self.swish = nn.SiLU()

    def forward(self, x):
        return self.swish(self.W(x)) * self.V(x)
#Input x was multiplied by matrix W -> SiLU/Swish -> result was multiplied by V(x)


#Every time your data moves forward through a layer, PyTorch dynamically builds a 
# behind-the-scenes mathematical map called a Directed Acyclic Graph (DAG).
""" Prep workflow for training """
#expects input shaped (N, C_in, H, W) and returns (N, C_out, H_out, W_out).
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.swish = nn.SiLU()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool  = nn.MaxPool2d(2) #MaxPool2d(2) halves each spatial dimension. (N, 32, 28, 28)-> (N, 32, 14, 14)s
        self.flatten = nn.Flatten()
        self.hidden_layer = SwiGLU(in_dim=128 * 3 * 3, out_dim=256) #3x3 standard
        self.output_layer = nn.Linear(256, 10) # 10 classes for digits 0-9
#LEVER 1: can play with outdim
#LEVER 2: channel counts (32, 64, 128), kernel size, how many conv blocks
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.swish(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.swish(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.swish(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.hidden_layer(x)
        x = self.output_layer(x)
        return x

 
""" Training time """

#Things one must do:
'1. turn numpy arrays into torch tensors, and then into a dataset and dataloader.'
#.view reshapes each flat row of 784 back into (1 channel, 28 rows, 28 cols) -- the
# format Conv2d needs. -1 means "figure out the batch dimension from the total size."

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

new_training_images = torch.tensor(train_imgs, dtype=torch.float32).view(-1, 1, 28, 28).to(device)
new_training_labels = torch.tensor(train_labels, dtype=torch.long).to(device)
new_test_images = torch.tensor(test_imgs, dtype=torch.float32).view(-1, 1, 28, 28).to(device)
new_test_labels = torch.tensor(test_labels, dtype=torch.long).to(device)

train_loader = DataLoader(
    dataset=TensorDataset(new_training_images, new_training_labels),
    batch_size=128,
    shuffle=True
)
test_loader = DataLoader(
    dataset=TensorDataset(new_test_images, new_test_labels),
    batch_size=128,
    shuffle=False  
)
#can change batch size later. Shuffling ensures that every batch of 128 images contains a completely random mix of digits
#but Shuffling takes extra computational processing
MNISTModeler = MNISTModel().to(device)  # weights must live on the same device as the data
'2 Define a loss function (criterion) and an optimizer.'

augment = v2.RandomAffine(degrees=10, translate=(0.1, 0.1))
loss_function = nn.CrossEntropyLoss(label_smoothing=0.05) #for multi-class classification problems
optimizer = torch.optim.AdamW(MNISTModeler.parameters(), lr=0.001, weight_decay=1e-3)
'3. Loop over the dataset multiple times and implement backpropagation.'
#running list of hyperparameters i can change later: lr, batch size, number of epochs, and the number of hidden units
for epoch in range(30):  # loop over the dataset multiple times CAN CHANGE EPOCHS LATER
    lr = 0.0015 * (0.5 ** (epoch // 12))  
    for learning in optimizer.param_groups:
        learning["lr"] = lr
    print("epoch:", epoch, lr)

    for images, labels in train_loader:
        images = augment(images)
        optimizer.zero_grad()  
        outputs = MNISTModeler(images)  
        loss_function(outputs, labels).backward() 
        optimizer.step() 
    
     
print(" Evaluating Classifications On Test Batch Data")
MNISTModeler.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = MNISTModeler(images)
        value, digit = torch.max(outputs, 1)
        predicted = digit
        correct += (predicted == labels).sum().item()
        total += labels.size(0)


accuracy = correct / total
print(f"Accuracy on test data: ", accuracy * 100, "%")
