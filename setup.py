from setuptools import setup, find_packages

setup(
    name="phasemetrics",
    version="0.1.0",
    description="Evaluation Metrics for Surgical Phase Recognition",
    long_description=open("README.md").read(),
    author="Isabel Funke",
    author_email="isabel.funke@nct-dresden.de",
    url="https://gitlab.com/nct_tso_public/phasemetrics",
    packages=find_packages(exclude=["resources"]),
    install_requires=[
        "numpy>=1.19.0,<2.2.0",
        "pyyaml>=5.3,<6.0",
        "scikit-learn>=0.22,<1.0"
    ],
    python_requires=">=3.8",
    entry_points={
        "console_scripts": [
            "phasemetrics_eval=phasemetrics.eval:main",
        ],
    },
)
