"""
Setup script for the Red Zone Monitoring System.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="rzms",
    version="1.0.0",
    author="RZMS Development Team",
    author_email="dev@rzms.com",
    description="Enterprise-grade computer vision solution for industrial safety monitoring",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rzms/red-zone-monitoring",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Manufacturing",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "black>=23.0.0",
            "flake8>=6.0.0", 
            "mypy>=1.5.0",
            "pytest-xdist>=3.3.0",
        ],
        "viz": [
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "rzms=rzms.main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)