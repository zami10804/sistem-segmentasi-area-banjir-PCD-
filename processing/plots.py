import matplotlib.pyplot as plt

def save_histogram(values, save_path):
    plt.figure()
    plt.hist(values, bins=20)
    plt.title("Pixel Accuracy Distribution")
    plt.savefig(save_path)
    plt.close()

def save_line_plot(values, save_path):
    plt.figure()
    plt.plot(values)
    plt.title("Accuracy per Image")
    plt.savefig(save_path)
    plt.close()
