**Overview**

The Garbage Recognition Model is a supervised learning project built using TensorFlow CNNs to classify garbage images into 4 categories.
This model is designed to assist in waste management and recycling automation.

**Categories**

The model currently supports 4 categories:

🟢 Plastic

🟡 Metal

🟤 Organic

⚪ Paper

Earlier versions categorized garbage into 8 categories, but to avoid overlaps and improve model accuracy, the categories were reduced to 4.
Users can expand the model to include more categories if desired.

**Dataset**

The dataset for training can be downloaded from Kaggle
.

Images should be labeled according to the 4 categories and split into training, validation, and test sets.

**Model Architecture**

Built using Convolutional Neural Networks (CNNs) with TensorFlow/Keras.

This is a supervised learning model, trained with labeled data.

Layers include:

Conv2D

MaxPooling2D

Flatten

Dense

Output layer uses softmax activation for multi-class classification.

**Installation**

Clone the repository:

git clone https://github.com/SagitQuark/Garbage-Recognition-Model.git


Install dependencies:

pip install -r requirements.txt


requirements.txt should include TensorFlow, NumPy, Matplotlib, and other required packages.

**Usage**

Organize your dataset in the required folder structure.

Train the model:

python train_model.py


Test/predict with new images:

python predict.py --image path_to_image.jpg

**Results**

Achieved [accuracy]% on the test set.

Example predictions:
