# Project Run Documentation

This document provides detailed instructions on how to run the Streamlit dashboard for this project.

## Prerequisites

- Python 3.8 or higher installed on your system
- pip (Python package installer)

## Installation Steps

1. **Clone or download the project files** to your local machine.

2. **Navigate to the project root directory**:
   ```
   cd "c:\Users\Admin\Downloads\project source file"
   ```

3. **Install the required dependencies**:
   Run the following command to install all necessary packages:
   ```
   pip install -r dashboard/requirements.txt
   ```

   This will install the following packages:
   - streamlit>=1.30.0
   - plotly>=5.18.0
   - torch>=2.0.0
   - numpy>=1.24.0
   - pandas>=2.0.0
   - scikit-learn>=1.3.0
   - scipy>=1.11.0
   - Pillow>=10.0.0

## Running the Dashboard

1. **Navigate to the dashboard folder**:
   ```
   cd dashboard
   ```

2. **Run the Streamlit application**:
   ```
   streamlit run app.py
   ```

3. **Access the dashboard**:
   - After running the command, Streamlit will start a local server.
   - Open your web browser and go to the URL displayed in the terminal (usually `http://localhost:8501`).
   - The dashboard should now be accessible and interactive.

## Project Structure

- `dashboard/`: Contains the Streamlit application files
  - `app.py`: Main application file
  - `model_loader.py`: Model loading utilities
  - `pages/`: Individual dashboard pages
  - `assets/`: Static assets like CSS
- `data/`: Data files (e.g., N-CMAPSS dataset)
- `model_weights/`: Pre-trained model weights and configurations
- `publication_results/`: Results and analysis from publications

## Troubleshooting

- If you encounter any import errors, ensure all dependencies are installed correctly.
- Make sure you're using a compatible Python version.
- If the dashboard doesn't load, check that the Streamlit server started successfully and note any error messages in the terminal.

## Notes

- The dashboard includes features for engine monitoring, SHAP explanations, manual input, and model overview.
- Ensure that all model weights and data files are present in their respective directories before running the application.