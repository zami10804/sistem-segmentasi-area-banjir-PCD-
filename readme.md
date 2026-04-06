🏃‍♂️ Running the Flood Area Segmentation Tool
1. Run via Web (Flask)
This is the main method to interact with the tool via a browser.
Make sure Python 3.8+ is installed.
Install dependencies:
pip install -r requirements.txt
Run the Flask app:
python app.py
Open your browser and go to:
http://127.0.0.1:5000
From the web interface:
Upload a dataset of images.
Click on a dataset card → press Run to generate predicted masks and simulated ground truth.
View results in the Overview page.

⚠️ Disclaimer – Fake Ground Truth
Overview
This Flood Area Segmentation tool uses classical image processing techniques (e.g., grayscale thresholding) to generate predicted flood masks.
To allow evaluation of segmentation metrics (IoU, Dice Coefficient, Pixel Accuracy) without actual annotated masks, the system generates simulated ground truth masks using random noise applied to the predicted mask.
Important Notes
The ground truth masks are not real annotations. They are automatically generated for demonstration and testing purposes only.
Metrics calculated (IoU, Dice, Pixel Accuracy) do not reflect real-world accuracy of the segmentation model. They only provide a relative comparison based on the simulated ground truth.
This tool cannot be used for real flood detection or quantitative analysis in production or decision-making scenarios.
The predicted mask itself is derived from basic thresholding and should not be considered a reliable flood segmentation model.
Recommendation
For real evaluation:
Replace the simulated ground truth with actual annotated masks for your dataset.
Re-run the pipeline to calculate valid segmentation metrics.