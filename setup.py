"""Setup configuration for DataSentinel AI."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="datasentinel",
    version="1.0.0",
    author="Shubham Sunder Kadam",
    author_email="shubhamsunderkadam99@gmail.com",
    description="Intelligent Multi-Modal Data Quality Assessment Framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/shubhamkadam/DataSentinelAI",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dashboard": ["streamlit>=1.28", "plotly>=5.17"],
        "dev": ["pytest>=7.0", "pytest-cov", "black", "flake8", "mypy"],
    },
    entry_points={
        "console_scripts": [
            "datasentinel=datasentinel.cli:cli",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
