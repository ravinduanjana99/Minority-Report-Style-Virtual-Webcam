# How to run :
# Clone the repository
    git clone https://github.com/ravinduanjana99/Minority-Report-Style-Virtual-Webcam.git
    cd Minority-Report-Style-Virtual-Webcam

# Create a Virtual Environment
    python -m venv .venv

# Activate the Virtual Environment
    Linux / macOS: source .venv/bin/activate
    Windows: .venv\Scripts\activate

# Install Dependencies
    pip install opencv-python mediapipe numpy

# Run the App
    python app.py

# Additional (Make sure images are stored in your project root folder)
    If you want more images and change images replace the code 
    "IMAGE_PATHS = [
    "img1.png",
    "img2.jpg",    
    ]"