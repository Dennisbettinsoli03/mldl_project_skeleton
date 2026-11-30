import os
import shutil
from zipfile import ZipFile
from io import BytesIO
import requests

# Define the path to the dataset
dataset_path = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'  # Replace with the path to your dataset

# Send a GET request to the URL
response = requests.get(dataset_path)
# Check if the request was successful
if response.status_code == 200:
    # Open the downloaded bytes and extract them
    with ZipFile(BytesIO(response.content)) as zip_file:
        zip_file.extractall('data')
    print('Download and extraction complete!')

# Riordino di val/: ImageFolder vuole una sottocartella per classe, ma le immagini
# di validation sono tutte in val/images. La classe di ognuna è in val_annotations.txt
# (una riga per immagine: "nome_file<TAB>classe<TAB>bbox...")
val_dir = os.path.join('data', 'tiny-imagenet-200', 'val')
with open(os.path.join(val_dir, 'val_annotations.txt')) as f:
    for line in f:
        filename, class_id = line.split('\t')[:2]
        os.makedirs(os.path.join(val_dir, class_id), exist_ok=True)
        shutil.move(os.path.join(val_dir, 'images', filename), os.path.join(val_dir, class_id, filename))
os.rmdir(os.path.join(val_dir, 'images'))  # ormai vuota
print('Validation set reorganized!')

