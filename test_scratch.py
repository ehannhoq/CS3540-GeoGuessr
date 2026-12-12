import torch
from torch.utils.data import DataLoader
from dataset import CountryDataset
from model_from_scratch import get_scratch_model
from model import DEVICE, TRANSFORM
import matplotlib.pyplot as plt

DATA_PATH = "data/test"
BATCH_SIZE = 32

COUNTRIES = ["Brazil","Japan","United States"]

def main():
    #get the dataset
    test_dataset = CountryDataset(path = DATA_PATH, transform = TRANSFORM)
    test_loader = DataLoader(test_dataset, batch_size = BATCH_SIZE,
    shuffle=False, num_workers = 0)

    model = get_scratch_model().to(DEVICE)

    checkpoint = torch.load("scratch_weights.pt", map_location = DEVICE )
    model.load_state_dict(checkpoint["model"])
    model.eval()


    correct = 0
    total = 0
    confusion_matrix = torch.zeros(3,3)
    with torch.no_grad():
        for labels, images in test_loader:
            images = images.to(DEVICE)
            labels = labels.argmax(dim=1).to(DEVICE)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            for actual, predicted in zip(labels, predictions):
                confusion_matrix[actual.item()][predicted.item()] += 1
    accuracy = 100 * correct / total

    print("\nRESULTS: ")
    print(f"Correct predictions: {correct}/{total}")
    print(f"Test accuracy: {accuracy}")

    print("\nAccuracy Per Country")
    for i, country in enumerate(COUNTRIES):
        country_total = confusion_matrix[i].sum().item()
        country_correct = confusion_matrix[i][i].item()
        country_accuracy = 100 * country_correct / country_total
        print(
            f"{country}: {country_correct}/{country_total} "
            f"({country_accuracy:.2f}%)"
        )



    print("\Getting the confusion matrix...")
    matrix = confusion_matrix.numpy()
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")

    plt.title("Scratch CNN - Confusion Matrix")
    plt.colorbar()

    plt.xticks(range(3), COUNTRIES)
    plt.yticks(range(3), COUNTRIES)

    plt.xlabel("Predicted Country")
    plt.ylabel("Actual Country")

    # Display numbers inside each cell
    for i in range(3):
        for j in range(3):
            plt.text(
                j, i, matrix[i, j],
                ha="center",
                va="center",
                fontsize=14
            )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
