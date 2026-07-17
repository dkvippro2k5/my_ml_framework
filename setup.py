"""
setup.py
=========
Packaging script for my_ml_framework, a from-scratch Machine Learning /
Deep Learning framework built purely on top of numpy.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="my_ml_framework",
    version="0.1.0",
    author="DuongVanKien",
    description="A from-scratch Machine Learning / Deep Learning framework built purely on numpy.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests", "tests.*", "examples", "examples.*"]),
    install_requires=[
        "numpy>=1.24",
    ],
    python_requires=">=3.9",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
