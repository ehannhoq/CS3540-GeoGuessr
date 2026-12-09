import torch
import torch.nn as nn

#model will have Conv, Relu, Max Pooling, then conv, relu, 
#max pooling, then conv, relu, max pooling, flatten, a fully 
# connected layer and then 3 output neurons for Brazil, Japan, USA

class ScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            #first convolution layer
            nn.Conv2d(3,32,kernel_size = 3, padding = 1 ), #filter
            nn.ReLU(),
            nn.MaxPool2d(2),

            #second layer of convolution
            nn.Conv2d(32,64,kernel_size = 3, padding = 1), #filter
            nn.ReLU(),
            nn.MaxPool2d(2),

            #third convolution layer
            nn.Conv2d(64,128,kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), #averages values into single spatial value
            nn.Flatten(),
            nn.Linear(128,256),
            nn.ReLU(),
            nn.Dropout(.5),
            nn.Linear(256,3),
        )

    def forward(self,x):
        x = self.features(x)
        return self.classifier(x)

def get_scratch_model():
    return ScratchCNN()

    #has 29585475 parameters