from setuptools import find_packages, setup

setup(
    name="deepfake-detection",
    version="0.1.0",
    description="Modular deepfake detection toolkit for images and videos",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "torchvision",
        "opencv-python",
        "pyyaml",
        "tqdm",
        "matplotlib",
        "seaborn",
    ],
    python_requires=">=3.9",
)
