from torchvision.datasets import CIFAR100
from torchvision.transforms import ToTensor, Compose, RandomHorizontalFlip, RandomCrop, Normalize, RandomRotation
from torch.utils.data import DataLoader
from torch import nn
import torch
import tqdm
import matplotlib.pyplot as plt

#trainData = CIFAR100(root="data", train=True, download=True, transform=ToTensor())
#testData = CIFAR100(root="data", train=False, download=True, transform=ToTensor())

#trainDataLoader = DataLoader(trainData, batch_size=64, shuffle=True)
#testDataLoader = DataLoader(testData, batch_size=64)

trainDataAugmentation = Compose([
  RandomCrop(size=32, padding=3),
  RandomHorizontalFlip(),
  RandomRotation(5),
  ToTensor(),
  Normalize(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)),
])
testDataAugmentation = Compose([
  ToTensor(),
  Normalize(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)),
])

augmentedTrainData = CIFAR100(root="data", train=True, download=True, transform=trainDataAugmentation)
augmentedTestData = CIFAR100(root="data", train=False, download=True, transform=testDataAugmentation)

augmentedTrainDataLoader = DataLoader(augmentedTrainData, batch_size=128, shuffle=True)
augmentedTestDataLoader = DataLoader(augmentedTestData, batch_size=128)

class MultilayerPerceptron(nn.Module):
  def __init__(self):
    super(MultilayerPerceptron, self).__init__()
    self.flatten = nn.Flatten()
    self.layers = nn.Sequential(
      nn.Linear(3 * 32 * 32, 2048),
      nn.BatchNorm1d(2048),
      nn.ReLU(),
      nn.Dropout(0.2),

      nn.Linear(2048, 1024),
      nn.BatchNorm1d(1024),
      nn.ReLU(),
      nn.Dropout(0.2),

      nn.Linear(1024, 100)
    )
  def forward(self, x):
    return self.layers(self.flatten(x))

def train(dataLoader, model, lossFunction, optimizer, device):
  totalLoss = 0.0
  correct = 0
  samples = 0

  model.to(device)
  model.train()

  for data in dataLoader:
    x, y = data
    x = x.to(device)
    y = y.to(device)

    optimizer.zero_grad()
    predictions = model(x)
    loss = lossFunction(predictions, y)
    loss.backward()
    optimizer.step()

    totalLoss += loss.item()
    correct += (predictions.argmax(1) == y).sum().item()
    samples += y.size(0)

  return model, totalLoss / len(dataLoader), correct / samples

def test(dataLoader, model, lossFunction, device):
  totalLoss = 0.0
  correct = 0
  samples = 0

  model.to(device)
  model.eval()

  with torch.no_grad():
    for data in dataLoader:
      x, y = data
      x = x.to(device)
      y = y.to(device)

      predictions = model(x)
      loss = lossFunction(predictions, y)

      totalLoss += loss.item()
      correct += (predictions.argmax(1) == y).sum().item()
      samples += y.size(0)

  return totalLoss / len(dataLoader), correct / samples

epochs = 70
learningRate = 0.001
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device", device)

lossFunction = nn.CrossEntropyLoss()
model = MultilayerPerceptron().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

history = {"trainLoss": [], "testLoss": [], "trainAccuracy": [], "testAccuracy": []}
for epoch in tqdm.tqdm(range(epochs)):
  model, trainLoss, trainAccuracy = train(augmentedTrainDataLoader, model, lossFunction, optimizer, device)
  testLoss, testAccuracy = test(augmentedTestDataLoader, model, lossFunction, device)
  history["trainLoss"].append(trainLoss)
  history["testLoss"].append(testLoss)
  history["trainAccuracy"].append(trainAccuracy)
  history["testAccuracy"].append(testAccuracy)

  scheduler.step()

  if (epoch + 1) % 10 == 0:
    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Train Loss {trainLoss:.4f}, Train Accuracy {trainAccuracy:.4f}, "
        f"Test Loss {testLoss:.4f}, Test Accuracy {testAccuracy:.4f}"
    )

plt.figure(figsize=(12, 6))
plt.subplot(1,2,1)
plt.plot(history["trainLoss"], label="train")
plt.plot(history["testLoss"], label="test")
plt.title("Multilayer Perceptron Loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history["trainAccuracy"], label="train")
plt.plot(history["testAccuracy"], label="test")
plt.title("Multilayer Perceptron Accuracy")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()

plt.tight_layout()
plt.show()