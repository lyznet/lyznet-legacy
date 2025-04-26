from setuptools import setup, find_packages

version = {}
with open("src/lyznet/_version.py") as f:
    exec(f.read(), version)

setup(
    name='lyznet',
    version=version['__version__'],
    description='Learning-based analysis, control, and verification toolbox', 
    author='Jun Liu', 
    author_email='j.liu@uwaterloo.ca', 
    license='Apache-2.0', 
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
)
