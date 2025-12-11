import torch.nn as nn

class CNN(nn.Module):
    def __init__(self,num_classes):
        super(CNN,self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=4,stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4,stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4,stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=4,stride=1, padding=0)
        self.bn4 = nn.BatchNorm2d(128)
        self.elu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3,stride = 3)
        self.maxpool2= nn.MaxPool2d(kernel_size=3, stride=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(6*6*128,512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
    def forward(self,x):
        # x [batch_size, 3, 224, 224]
        x = self.elu(self.bn1(self.conv1(x)))

        # x [batch_size, 32, 221, 221]
        x = self.maxpool(x)
        # x [batch_size, 32, 74, 74]
        x = self.elu(self.bn2(self.conv2(x)))
        # x [batch_size, 64, 71, 71]
        x = self.maxpool(x)
        # x [batch_size, 64, 23, 23]
        x = self.elu(self.bn3(self.conv3(x)))
        # x [batch_size, 128, 20, 20]
        x = self.maxpool2(x)
        # x [batch_size, 128, 9, 9]
        x = self.elu(self.bn4(self.conv4(x)))
        # x [batch_size, 128, 6, 6]
        x = self.flatten(x)
        # x [batch_size, 126*6*6]
        x = self.elu(self.fc1(x))
        # x [batch_size, 512]
        x = self.dropout(x)
        x = self.fc2(x)
         # x [batch_size, num_classes]
        return x